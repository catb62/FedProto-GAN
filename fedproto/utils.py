"""Utility helpers for the FedProto application (Federated Prototype Learning)."""

import torch


def auto_device() -> torch.device:
    """Return the preferred compute device available on the current host."""

    if torch.cuda.is_available():
        return torch.device("cuda")

    mps_available = getattr(torch.backends, "mps", None)
    if mps_available is not None and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


__all__ = ["auto_device"]
