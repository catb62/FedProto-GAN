"""fedproto: A Flower / PyTorch app for Federated Prototype Learning."""

import os
import pickle
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fedproto.data_manager import load_data
from fedproto.models import Discriminator, Generator, create_model
from fedproto.task import (
    _compute_prototype_logits,
    test as test_fn,
    train as train_fn,
    train_cgan as train_cgan_fn,
)
from fedproto.utils import auto_device

# Flower ClientApp
app = ClientApp()


def load_local_model(model_name: str, dataset_name: str, context: Context):
    """Load local cached model or initialize and save if missing.

    Returns (model, save_path).
    """
    partition_id = context.node_config["partition-id"]
    model_dir = context.run_config.get("client-model-dir", "checkpoints")
    model_prefix = context.run_config.get("client-model-prefix", "client_model")
    prototype_dim = int(context.run_config.get("prototype-dim", 256))
    os.makedirs(model_dir, exist_ok=True)
    save_path = os.path.join(model_dir, f"{model_prefix}_{partition_id}.pt")

    model = create_model(model_name, dataset_name, prototype_dim=prototype_dim)
    if os.path.exists(save_path):
        try:
            model.load_state_dict(torch.load(save_path, map_location="cpu"))
        except Exception:
            # Ignore load errors; keep initialized weights
            pass
    else:
        # Persist the freshly initialized model so future loads are consistent
        try:
            torch.save(model.state_dict(), save_path)
        except Exception:
            pass

    return model, save_path


def load_local_cgan_models(
    context: Context,
    num_classes: int,
    noise_dim: int,
) -> tuple[Generator, Discriminator, str, str]:
    """Load or initialize CGAN generator/discriminator for the current client."""

    partition_id = context.node_config["partition-id"]
    model_dir = context.run_config.get("client-model-dir", "checkpoints")
    cgan_dir = os.path.join(model_dir, "cgan")
    os.makedirs(cgan_dir, exist_ok=True)

    gen_path = os.path.join(cgan_dir, f"cgan_generator_{partition_id}.pt")
    disc_path = os.path.join(cgan_dir, f"cgan_discriminator_{partition_id}.pt")

    generator = Generator(noise_dim=noise_dim, num_classes=num_classes, output_activation=None)
    discriminator = Discriminator(num_classes=num_classes)

    if os.path.exists(gen_path):
        try:
            generator.load_state_dict(torch.load(gen_path, map_location="cpu"))
        except Exception:
            pass
    if os.path.exists(disc_path):
        try:
            discriminator.load_state_dict(torch.load(disc_path, map_location="cpu"))
        except Exception:
            pass

    return generator, discriminator, gen_path, disc_path


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    # Get dataset name for model creation
    dataset_name = context.run_config.get("dataset-name", "cifar10")
    model_name = context.run_config.get("model-name", "simple_cnn")
    prototype_dim = int(context.run_config.get("prototype-dim", 256))
    
    # Always load the main model from local cache; if not exists, init and save
    model, save_path = load_local_model(model_name, dataset_name, context)

    # Load prototype model (arrays in msg are prototype model weights)
    prototype_model = create_model("prototype_net", dataset_name, prototype_dim=prototype_dim)
    prototype_model.load_state_dict(msg.content["arrays"].to_torch_state_dict())

    config_record = msg.content["config"]
    global_feature_images = pickle.loads(config_record["global_feature_images"])
    global_feature_counts = pickle.loads(config_record["global_feature_counts"])
    print(
        "Received global_feature_images:",
        type(global_feature_images),
        len(global_feature_images) if isinstance(global_feature_images, (list, tuple)) else "n/a",
    )
    print(
        "Received global_feature_counts:",
        type(global_feature_counts),
        getattr(global_feature_counts, "shape", None),
    )


    # Load the data (read hyperparameters from run_config)
    trainloader, _, _ = load_data(
        context.node_config["partition-id"],
        num_partitions = context.node_config["num-partitions"],
        dataset_name=dataset_name,
        partitioner_type=context.run_config.get("partitioner-type", "dirichlet"),
        seed=context.run_config.get("seed", 42),
        partition_by=context.run_config.get("partition-by", "label"),
        alpha=float(context.run_config.get("alpha", 10.0)),
        min_partition_size=int(context.run_config.get("min-partition-size", 10)),
        self_balancing=bool(context.run_config.get("self-balancing", True)),
        shuffle=bool(context.run_config.get("shuffle", True)),
    )

    device = auto_device()
    model.to(device)
    prototype_model.to(device)
    local_epochs = int(context.run_config["local-epochs"])
    lr = config_record["lr"]
    global_distill_weight = float(context.run_config.get("global-distill-weight", 0.0))

    cgan_epochs = int(context.run_config.get("cgan-epochs", 1))
    cgan_noise_dim = int(context.run_config.get("cgan-noise-dim", 100))
    cgan_lr = float(context.run_config.get("cgan-lr", 2e-4))
    cgan_beta1 = float(context.run_config.get("cgan-beta1", 0.5))

    generator, discriminator, gen_path, disc_path = load_local_cgan_models(
        context,
        num_classes=prototype_model.num_classes,
        noise_dim=cgan_noise_dim,
    )

    cgan_metrics = train_cgan_fn(
        trainloader,
        device,
        generator,
        discriminator,
        epochs=cgan_epochs,
        lr=cgan_lr,
        beta1=cgan_beta1,
    )

    # Call the training function
    train_metrics = train_fn(
        model,
        prototype_model,
        trainloader,
        local_epochs,
        lr,
        device,
        global_feature_images,
        global_feature_counts,
        global_distill_weight,
    )


    generator.eval()
    model_was_training = model.training
    proto_was_training = prototype_model.training
    model.eval()
    prototype_model.eval()
    with torch.no_grad():
        num_classes = generator.condition.num_classes
        labels = torch.arange(num_classes, device=device)
        noise = torch.randn(num_classes, generator.noise_dim, device=device)
        feature_images = generator(labels, noise=noise)

        proto_ids = torch.arange(num_classes, device=device, dtype=torch.long)
        prototypes = prototype_model(proto_ids)
        embeddings_generated = model(feature_images)
        logits_generated = _compute_prototype_logits(embeddings_generated, prototypes)
        preds_generated = logits_generated.argmax(dim=1)
        feature_valid_mask = [bool(val) for val in (preds_generated == labels).cpu().tolist()]
    generator.train()
    if model_was_training:
        model.train()
    if proto_was_training:
        prototype_model.train()

    feature_images_np = feature_images.detach().cpu().numpy()


    # Persist updated CGAN models for continued training in future rounds
    try:
        torch.save(generator.to("cpu").state_dict(), gen_path)
        torch.save(discriminator.to("cpu").state_dict(), disc_path)
    except Exception:
        pass

    # Save updated local model
    try:
        torch.save(model.state_dict(), save_path)
    except Exception:
        pass

    # Compute local class prototypes from all local samples and update prototype_model
    prototype_model.eval()
    num_classes = prototype_model.num_classes
    with torch.no_grad():
        sums = torch.zeros((num_classes, prototype_model.prototype_dim), device=device)
        counts = torch.zeros((num_classes,), dtype=torch.long, device=device)
        for batch in trainloader:
            images = batch["x"].to(device)
            labels = batch["y"].to(device)
            embeds = model(images)  # (B, D)
            for cls in labels.unique().tolist():
                mask = labels == cls
                if mask.any():
                    sums[cls] += embeds[mask].sum(dim=0)
                    counts[cls] += int(mask.sum().item())

        # Prepare new embedding weights: keep old where no samples
        new_weights = prototype_model.embedding.weight.data.clone()
        for cls in range(num_classes):
            if counts[cls] > 0:
                new_weights[cls] = sums[cls] / counts[cls].float()
        prototype_model.embedding.weight.data.copy_(new_weights)


    # Construct and return reply Message with updated prototype model
    model_record = ArrayRecord(prototype_model.state_dict())
    # Build per-class sample counts and serialize as train metadata (array form)
    num_classes_arr = [int(counts[cls].item()) for cls in range(num_classes)]
    config_payload: dict[str, object] = {
        "num_per_classes": pickle.dumps(num_classes_arr),
        "feature_images": pickle.dumps(feature_images_np),
        "feature_images_mask": pickle.dumps(feature_valid_mask),
    }
    config_record = ConfigRecord(config_payload)

    metrics = {}
    metrics.update(cgan_metrics)
    metrics.update(train_metrics)
    metrics.update({"num-examples": len(trainloader.dataset)})
    metric_record = MetricRecord(metrics)
    content = RecordDict({"arrays": model_record, "metrics": metric_record, "config": config_record})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""

    # Get dataset name for model creation
    dataset_name = context.run_config.get("dataset-name", "cifar10")
    model_name = context.run_config.get("model-name", "simple_cnn")
    prototype_dim = int(context.run_config.get("prototype-dim", 256))
    
    # Always load the main model from local cache; if not exists, init and save
    model, save_path = load_local_model(model_name, dataset_name, context)

    # Load prototype model (arrays in msg are prototype model weights)
    prototype_model = create_model("prototype_net", dataset_name, prototype_dim=prototype_dim)
    prototype_model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    
    device = auto_device()

    # Load the data (read hyperparameters from run_config)
    _, valloader, share_loader = load_data(
        context.node_config["partition-id"],
        num_partitions = context.node_config["num-partitions"],
        dataset_name=dataset_name,
        partitioner_type=context.run_config.get("partitioner-type", "dirichlet"),
        seed=context.run_config.get("seed", 42),
        partition_by=context.run_config.get("partition-by", "label"),
        alpha=float(context.run_config.get("alpha", 10.0)),
        min_partition_size=int(context.run_config.get("min-partition-size", 10)),
        self_balancing=bool(context.run_config.get("self-balancing", True)),
        shuffle=bool(context.run_config.get("shuffle", True)),
    )

    # Call the evaluation function for valloader and share_loader
    local_loss, local_acc = test_fn(
        model,
        prototype_model,
        valloader,
        device,
    )
    share_loss, share_acc = test_fn(
        model,
        prototype_model,
        share_loader,
        device,
    )

    # Construct and return reply Message
    metrics = {
        "local_loss": local_loss,
        "local_acc": local_acc,
        "num-examples": len(valloader.dataset),
        "share_loss": share_loss,
        "share_acc": share_acc,
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
