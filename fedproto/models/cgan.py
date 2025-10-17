"""Conditional GAN components for MNIST image generation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class LabelCondition(nn.Module):
    """Embed discrete labels into a latent space that matches flattened images."""

    def __init__(self, num_classes: int, feature_size: int = 28 * 28, alpha: float = 0.2):
        super().__init__()
        self.num_classes = num_classes
        self.proj = nn.Sequential(
            nn.Linear(num_classes, feature_size),
            nn.BatchNorm1d(feature_size),
            nn.LeakyReLU(alpha, inplace=True),
        )

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        """Return dense embeddings with shape `(batch, feature_size)`."""

        one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        return self.proj(one_hot)


class Generator(nn.Module):
    """Conditional generator that maps (noise, label) pairs to MNIST-like images."""

    def __init__(
        self,
        noise_dim: int = 100,
        num_classes: int = 10,
        alpha: float = 0.2,
        output_activation: str | None = "sigmoid",
    ) -> None:
        super().__init__()
        self.noise_dim = noise_dim
        self.condition = LabelCondition(num_classes=num_classes, alpha=alpha)
        self.output_activation = output_activation

        self.fc = nn.Sequential(
            nn.Linear(noise_dim, 28 * 28),
            nn.BatchNorm1d(28 * 28),
            nn.LeakyReLU(alpha, inplace=True),
        )

        self.reshape = nn.Unflatten(dim=1, unflattened_size=(16, 7, 7))

        self.up_block1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=16,
                out_channels=32,
                kernel_size=5,
                stride=2,
                padding=2,
                output_padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(alpha, inplace=True),
        )
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(
                in_channels=32,
                out_channels=1,
                kernel_size=5,
                stride=2,
                padding=2,
                output_padding=1,
                bias=False,
            )
        ]
        if output_activation is None or output_activation == "identity":
            pass
        elif output_activation == "sigmoid":
            layers.append(nn.Sigmoid())
        elif output_activation == "tanh":
            layers.append(nn.Tanh())
        else:
            raise ValueError(f"Unsupported output activation: {output_activation}")
        self.up_block2 = nn.Sequential(*layers)

    def forward(self, labels: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        """Generate conditional samples for the provided labels."""

        batch_size = labels.size(0)
        if noise is None:
            noise = torch.randn(batch_size, self.noise_dim, device=labels.device)

        cond = self.condition(labels)
        latent = self.fc(noise) + cond
        features = self.reshape(latent)
        features = self.up_block1(features)
        return self.up_block2(features)


class Discriminator(nn.Module):
    """Discriminator that scores image realism conditioned on class labels."""

    def __init__(self, num_classes: int = 10, alpha: float = 0.2) -> None:
        super().__init__()
        self.condition = nn.Sequential(
            LabelCondition(num_classes=num_classes, alpha=alpha),
            nn.Unflatten(dim=1, unflattened_size=(16, 7, 7)),
        )

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.LeakyReLU(alpha, inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(alpha, inplace=True),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, 28 * 28),
            nn.BatchNorm1d(28 * 28),
            nn.LeakyReLU(alpha, inplace=True),
            nn.Linear(28 * 28, 1),
        )

    def forward(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Return discriminator logits for `(images, labels)`."""

        visual = self.conv1(images)
        visual = self.conv2(visual)
        conditioned = visual + self.condition(labels)
        return self.head(conditioned)


__all__ = ["Generator", "Discriminator", "LabelCondition"]
