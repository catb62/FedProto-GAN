"""fedproto: A Flower / PyTorch app for Federated Prototype Learning."""

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp
from fedproto.fedproto import FedProto

from fedproto.models import create_model

# Create ServerApp
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    # Read run config
    fraction_train: float = context.run_config["fraction-train"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["lr"]
    dataset_name = context.run_config.get("dataset-name", "cifar10")
    model_name = "prototype_net"
    prototype_dim = context.run_config.get("prototype-dim", 256)

    # Load global model based on configuration
    global_prototype_model = create_model(model_name, dataset_name, prototype_dim)
    arrays = ArrayRecord(global_prototype_model.state_dict())

    # Initialize custom FedProto strategy
    strategy = FedProto(fraction_train=fraction_train)

    # Start strategy, run FedProto for `num_rounds`
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
    )

    # Save final model to disk
    print("\nSaving final model to disk...")
    state_dict = result.arrays.to_torch_state_dict()
    torch.save(state_dict, "final_model.pt")
