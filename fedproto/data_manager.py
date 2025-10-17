"""Data loading and preprocessing utilities for the FedProto application."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from datasets import Dataset, concatenate_datasets
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import DirichletPartitioner, IidPartitioner
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

# Cache for FederatedDataset instances (keyed by dataset configuration)
_fds_registry: dict[str, FederatedDataset] = {}
# Cache for per-partition (train, test) splits
_partition_split_cache: dict[str, dict[int, Tuple[Dataset, Dataset]]] = {}
# Cache for shared test dataloaders
_shared_loader_cache: dict[str, DataLoader] = {}


@dataclass(frozen=True)
class PartitionConfig:
    """Configuration used to build a FederatedDataset partitioner."""

    dataset_name: str
    num_partitions: int
    partitioner_type: str
    partition_by: str
    alpha: float
    min_partition_size: int
    self_balancing: bool
    shuffle: bool
    seed: Optional[int]


def _config_cache_key(config: PartitionConfig) -> str:
    """Return a stable cache key for the given configuration."""

    return "::".join(
        [
            config.dataset_name,
            config.partitioner_type.lower(),
            str(config.num_partitions),
            config.partition_by,
            f"{config.alpha}",
            str(config.min_partition_size),
            str(int(config.self_balancing)),
            str(int(config.shuffle)),
            str(config.seed),
        ]
    )


def _build_partitioner(
    config: PartitionConfig,
) -> IidPartitioner | DirichletPartitioner:
    """Construct the partitioner matching the provided config."""

    if config.partitioner_type.lower() == "iid":
        return IidPartitioner(num_partitions=config.num_partitions)
    return DirichletPartitioner(
        num_partitions=config.num_partitions,
        partition_by=config.partition_by,
        alpha=config.alpha,
        min_partition_size=config.min_partition_size,
        self_balancing=config.self_balancing,
        shuffle=config.shuffle,
        seed=config.seed,
    )


def _get_federated_dataset(config: PartitionConfig) -> FederatedDataset:
    """Create or reuse a FederatedDataset matching the given configuration."""

    cache_key = _config_cache_key(config)
    if cache_key not in _fds_registry:
        partitioner = _build_partitioner(config)
        _fds_registry[cache_key] = FederatedDataset(
            dataset=config.dataset_name,
            partitioners={"train": partitioner},
        )
    return _fds_registry[cache_key]


def _ensure_local_split(
    cache_key: str,
    fds: FederatedDataset,
    partition_id: int,
    test_size: float,
    split_seed: int,
) -> Tuple[Dataset, Dataset]:
    """Return cached (train, test) datasets for a given partition."""

    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be between 0 and 1 (exclusive).")

    partition_cache = _partition_split_cache.setdefault(cache_key, {})
    if partition_id in partition_cache:
        return partition_cache[partition_id]

    partition = fds.load_partition(partition_id, split="train")
    partition_train_test = partition.train_test_split(test_size=test_size, seed=split_seed)
    train_dataset = partition_train_test["train"]
    test_dataset = partition_train_test["test"]
    partition_cache[partition_id] = (train_dataset, test_dataset)
    return train_dataset, test_dataset


def _build_transform(dataset_name: str):
    """Return the dataset-specific transform callable."""

    name = dataset_name.lower()
    if "cifar10" in name:
        transform = Compose(
            [
                ToTensor(),
                Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )

        def apply(batch: dict) -> dict:
            x = [transform(img) for img in batch["img"]]
            y = batch["label"]
            return {"x": x, "y": y}

        return apply

    if "mnist" in name:
        transform = Compose(
            [
                ToTensor(),
                Normalize((0.1307,), (0.3081,)),
            ]
        )

        def apply(batch: dict) -> dict:
            x = [transform(img) for img in batch["image"]]
            y = batch["label"]
            return {"x": x, "y": y}

        return apply

    raise ValueError(f"Unsupported dataset: {dataset_name}")


def _get_shared_loader(
    cache_key: str,
    config: PartitionConfig,
    fds: FederatedDataset,
    transform_fn,
    batch_size: int,
    test_size: float,
    split_seed: int,
) -> DataLoader:
    """Return a cached DataLoader combining all client test subsets."""

    share_cache_key = f"{cache_key}::share::{test_size}::{split_seed}::{batch_size}"
    if share_cache_key in _shared_loader_cache:
        return _shared_loader_cache[share_cache_key]

    test_datasets: list[Dataset] = []
    for pid in range(config.num_partitions):
        _, test_dataset = _ensure_local_split(cache_key, fds, pid, test_size, split_seed)
        test_datasets.append(test_dataset)

    if not test_datasets:
        raise RuntimeError("Unable to build shared test loader: no partitions available.")

    combined = (
        concatenate_datasets(test_datasets)
        if len(test_datasets) > 1
        else test_datasets[0]
    )
    combined = combined.with_transform(transform_fn)
    share_loader = DataLoader(combined, batch_size=batch_size)
    _shared_loader_cache[share_cache_key] = share_loader
    return share_loader


def load_data(
    partition_id: int,
    num_partitions: int,
    *,
    dataset_name: str = "uoft-cs/cifar10",
    partitioner_type: str = "dirichlet",
    seed: Optional[int] = 42,
    partition_by: str = "label",
    alpha: float = 10.0,
    min_partition_size: int = 10,
    self_balancing: bool = True,
    shuffle: bool = True,
    batch_size: int = 32,
    test_size: float = 0.2,
    share_batch_size: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Load dataloaders for a federated partition and the shared test set.

    Returns
    -------
    tuple
        The tuple `(train_loader, test_loader, share_loader)` where:
        - train_loader: DataLoader for the client's training subset.
        - test_loader: DataLoader for the client's holdout subset (same distribution as train).
        - share_loader: DataLoader containing the union of all clients' holdout subsets.
    """

    config = PartitionConfig(
        dataset_name=dataset_name,
        num_partitions=num_partitions,
        partitioner_type=partitioner_type,
        partition_by=partition_by,
        alpha=alpha,
        min_partition_size=min_partition_size,
        self_balancing=self_balancing,
        shuffle=shuffle,
        seed=seed,
    )
    fds = _get_federated_dataset(config)
    cache_key = _config_cache_key(config)
    split_seed = seed if seed is not None else 0

    raw_train, raw_test = _ensure_local_split(
        cache_key=cache_key,
        fds=fds,
        partition_id=partition_id,
        test_size=test_size,
        split_seed=split_seed,
    )

    transform_fn = _build_transform(dataset_name)
    train_dataset = raw_train.with_transform(transform_fn)
    test_dataset = raw_test.with_transform(transform_fn)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    share_loader = _get_shared_loader(
        cache_key=cache_key,
        config=config,
        fds=fds,
        transform_fn=transform_fn,
        batch_size=share_batch_size or batch_size,
        test_size=test_size,
        split_seed=split_seed,
    )

    return train_loader, test_loader, share_loader


__all__ = [
    "load_data",
]
