"""Model package for the FedProto application (Federated Prototype Learning)."""

from .net import Net, ResNetCIFAR10, ResNetMNIST, PrototypeNet, create_model
from .cgan import Discriminator, Generator, LabelCondition

__all__ = [
    "Net",
    "ResNetCIFAR10",
    "ResNetMNIST",
    "PrototypeNet",
    "create_model",
    "Generator",
    "Discriminator",
    "LabelCondition",
]
