"""Model definitions for the FedProto application (Federated Prototype Learning)."""

import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class Net(nn.Module):
    """Simple CNN adapted from 'PyTorch: A 60 Minute Blitz'."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        # Unified final classifier name
        self.head = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.head(x)


class BasicBlock(nn.Module):
    """Basic ResNet block for smaller networks."""
    
    expansion = 1
    
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNetCIFAR10(nn.Module):
    """ResNet model for CIFAR10 dataset."""
    
    def __init__(self, block=BasicBlock, num_blocks=[2, 2, 2, 2], num_classes=10):
        super(ResNetCIFAR10, self).__init__()
        self.in_planes = 64
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        # Unified final classifier name
        self.head = nn.Linear(512 * block.expansion, num_classes)
    
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.head(out)
        return out


class ResNetMNIST(nn.Module):
    """ResNet model for MNIST dataset (adapted for 28x28 grayscale images)."""
    
    def __init__(self, block=BasicBlock, num_blocks=[2, 2, 2], num_classes=10):
        super(ResNetMNIST, self).__init__()
        self.in_planes = 64
        
        # For MNIST, we start with 1 channel and use smaller initial conv
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        # For MNIST 28x28, calculate correct feature dimension
        # After pooling: 2x2, so 256 * 2 * 2 = 1024
        # Unified final classifier name
        self.head = nn.Linear(256 * block.expansion * 2 * 2, num_classes)
    
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        # For MNIST 28x28, use smaller pooling
        out = F.avg_pool2d(out, 3)  # 28x28 -> 14x14 -> 7x7 -> 2x2
        out = out.view(out.size(0), -1)
        out = self.head(out)
        return out


def create_model(
    model_name: str,
    dataset_name: Optional[str] = None,
    prototype_dim: Optional[int] = None,
) -> nn.Module:
    """Factory function to create models based on configuration.

    If `prototype_dim` is provided, replace the final classification layer
    with a linear projection to `prototype_dim` to output prototype embeddings.
    """
    
    if model_name.lower() == "simple_cnn":
        model = Net()
    elif model_name.lower() == "resnet_cifar10":
        model = ResNetCIFAR10()
    elif model_name.lower() == "resnet_mnist":
        model = ResNetMNIST()
    elif model_name.lower() == "resnet":
        # Auto-detect based on dataset
        if dataset_name and dataset_name.lower() == "mnist":
            model = ResNetMNIST()
        else:
            model = ResNetCIFAR10()
    elif model_name.lower() == "prototype_net":
        if dataset_name and dataset_name.lower() == "mnist":
            return PrototypeNet(num_classes=10, prototype_dim=prototype_dim)
        elif dataset_name and dataset_name.lower() == "cifar10":
            return PrototypeNet(num_classes=10, prototype_dim=prototype_dim)
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    # If prototype_dim is specified, replace the unified 'head' classifier
    if prototype_dim is not None:
        if hasattr(model, "head") and isinstance(model.head, nn.Linear):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, prototype_dim)
        else:
            raise RuntimeError("Model does not define a unified 'head' classifier")

    return model


class PrototypeNet(nn.Module):
    """Embedding network mapping label IDs to prototype embeddings.

    Parameters
    ----------
    num_classes : int
        Number of distinct label IDs (embedding dictionary size).
    prototype_dim : int
        Output embedding dimension for each label (prototype vector size).
    """

    def __init__(self, num_classes: int, prototype_dim: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.prototype_dim = prototype_dim
        self.embedding = nn.Embedding(num_embeddings=num_classes, embedding_dim=prototype_dim)

    def forward(self, x):
        """Forward pass.

        Expect input `x` to be a LongTensor of shape (batch_size,) with label IDs.
        Returns a FloatTensor of shape (batch_size, prototype_dim).
        """
        return self.embedding(x)
