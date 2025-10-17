"""Train a Conditional GAN on MNIST data fetched via `fedproto.data_manager`."""

from __future__ import annotations

import argparse

import torch

from fedproto.data_manager import load_data
from fedproto.models import Discriminator, Generator
from fedproto.task import train_cgan


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test CGAN training on MNIST via FedProto data loaders.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--noise-dim", type=int, default=100, help="Latent noise dimension.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for both optimizers.")
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="mnist",
        help="Dataset identifier passed to `fedproto.data_manager.load_data`.",
    )
    parser.add_argument("--partitioner", type=str, default="iid", choices=["iid", "dirichlet"], help="Partitioner type.")
    parser.add_argument("--num-partitions", type=int, default=1, help="Total number of federated partitions.")
    parser.add_argument("--partition-id", type=int, default=0, help="Partition id to use for local training.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for dataset split and PyTorch.")
    parser.add_argument("--log-interval", type=int, default=100, help="Steps between loss log messages.")
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "mps"
    train_loader, _, _ = load_data(
        args.partition_id,
        args.num_partitions,
        dataset_name=args.dataset_name,
        partitioner_type=args.partitioner,
        seed=args.seed,
        batch_size=args.batch_size,
        test_size=0.1,
    )

    print(f"Loaded MNIST partition with {len(train_loader.dataset):,} samples on device {device}.")
    generator = Generator(noise_dim=args.noise_dim, output_activation=None)
    discriminator = Discriminator()
    metrics = train_cgan(
        train_loader,
        device,
        generator,
        discriminator,
        epochs=args.epochs,
        lr=args.lr,
    )
    print(
        f"Average losses — D: {metrics['avg_d_loss']:.4f}, G: {metrics['avg_g_loss']:.4f} "
        f"over {metrics['total_steps']} steps."
    )
    if "sample_path_denorm" in metrics:
        print(f"Saved denormalized samples to {metrics['sample_path_denorm']}")
    if "sample_path_norm" in metrics:
        print(f"Saved normalized samples to {metrics['sample_path_norm']}")


if __name__ == "__main__":
    main()
