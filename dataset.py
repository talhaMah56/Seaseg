"""Patch dataset extracted from multispectral GeoTIFF scenes."""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from constants import BACKGROUND_CLASS, NUM_CLASSES
from patching import patch_positions


class BenthicPatchDataset(Dataset):
    """Load or extract overlapping image and mask patches.

    The annotation CSV must contain image filenames in its first column and
    corresponding mask filenames in its second column.
    """

    def __init__(
        self,
        annotations_file: str | Path,
        data_dir: str | Path,
        cache_file: str | Path,
        patch_size: int = 256,
        stride: int = 64,
        oversample: bool = False,
        augment: bool = False,
        num_classes: int = NUM_CLASSES,
        background_class: int = BACKGROUND_CLASS,
        tolerance: float = 0.25,
        max_oversample_iters: int = 10,
        minimum_class_fraction: float = 0.10,
        spectral_augmentation_threshold: float = 0.80,
    ) -> None:
        self.annotations = pd.read_csv(annotations_file)
        self.data_dir = Path(data_dir)
        self.cache_file = Path(cache_file)
        self.patch_size = patch_size
        self.stride = stride
        self.augment = augment
        self.num_classes = num_classes
        self.background_class = background_class
        self.tolerance = tolerance
        self.max_oversample_iters = max_oversample_iters
        self.minimum_class_fraction = minimum_class_fraction
        self.spectral_augmentation_threshold = spectral_augmentation_threshold

        if self.cache_file.exists():
            print(f"[INFO] Loading cached patches from {self.cache_file}")
            self.patches = torch.load(self.cache_file, weights_only=False)
        else:
            print(f"[INFO] Extracting patches into {self.cache_file}")
            self.patches = self.extract_patches()
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.patches, self.cache_file)

        if oversample:
            self.patches = self.oversample_patches(self.patches)
        if not self.patches:
            raise ValueError("No patches were extracted. Check the CSV and image paths.")
        self.spectral_augmentation_indices = self._find_spectral_augmentation_indices()

    def __len__(self) -> int:
        if not self.augment:
            return len(self.patches)
        return len(self.patches) + 3 * len(self.spectral_augmentation_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < len(self.patches):
            image, mask = self.patches[index]
        else:
            augmented_index = index - len(self.patches)
            variant = augmented_index // len(self.spectral_augmentation_indices) + 1
            patch_index = self.spectral_augmentation_indices[
                augmented_index % len(self.spectral_augmentation_indices)
            ]
            image, mask = self.patches[patch_index]
            image = self.apply_spectral_augmentation(image, variant)
        return image.float(), mask.long()

    def extract_patches(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        patches = []
        for row in self.annotations.itertuples(index=False, name=None):
            image_path = self.data_dir / "images" / str(row[0])
            mask_path = self.data_dir / "annotations" / str(row[1])
            with rasterio.open(image_path) as src:
                image = torch.from_numpy(src.read()).float()
            with rasterio.open(mask_path) as src:
                mask = torch.from_numpy(src.read(1)).long()

            _, height, width = image.shape
            positions = patch_positions(height, width, self.patch_size, self.stride)
            for top, left in tqdm(positions, desc=image_path.name):
                patch = image[:, top : top + self.patch_size, left : left + self.patch_size]
                labels = mask[top : top + self.patch_size, left : left + self.patch_size]
                if len(torch.unique(labels)) <= 4 and not torch.any(labels == 0):
                    continue
                if (labels == self.background_class).float().mean() >= 0.98:
                    continue
                patches.append((patch, labels))
        return patches

    def oversample_patches(
        self, patches: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        balanced = list(patches)
        for iteration in range(self.max_oversample_iters):
            counts = np.zeros(self.num_classes - 1, dtype=np.float64)
            for _, labels in balanced:
                counts += np.bincount(
                    labels.numpy()[labels.numpy() != self.background_class],
                    minlength=self.num_classes - 1,
                )[: self.num_classes - 1]
            if counts.sum() == 0:
                return balanced
            frequencies = counts / counts.sum()
            target = frequencies.mean()
            if np.max(np.abs(frequencies - target) / target) <= self.tolerance:
                break
            class_id = int(np.argmin(frequencies))
            candidates = [
                patch
                for patch in patches
                if (patch[1].numpy() == class_id).mean() >= self.minimum_class_fraction
            ]
            if not candidates:
                break
            needed_pixels = max(0.0, target * counts.sum() - counts[class_id])
            average_pixels = np.mean([(labels.numpy() == class_id).sum() for _, labels in candidates])
            amount = min(len(candidates), max(1, int(needed_pixels / average_pixels)))
            balanced.extend(random.sample(candidates, amount))
            print(f"[INFO] Oversampling iteration {iteration + 1}: added {amount} patches")
        print(f"[INFO] Oversampling: {len(patches)} -> {len(balanced)} patches")
        return balanced

    def _find_spectral_augmentation_indices(self) -> list[int]:
        """Select patches with more than 80% benthic habitat coverage."""
        if not self.augment:
            return []
        habitat_classes = torch.tensor([0, 1, 2, 3])
        indices = []
        for index, (_, labels) in enumerate(self.patches):
            coverage = torch.isin(labels, habitat_classes).float().mean().item()
            if coverage > self.spectral_augmentation_threshold:
                indices.append(index)
        print(
            f"[INFO] Spectral augmentation selected {len(indices)} of "
            f"{len(self.patches)} patches"
        )
        return indices

    @staticmethod
    def apply_spectral_augmentation(image: torch.Tensor, variant: int) -> torch.Tensor:
        """Create one of the paper's three cumulative spectral variants."""
        augmented = image.clone()
        band_min = image.amin(dim=(-2, -1), keepdim=True)
        band_max = image.amax(dim=(-2, -1), keepdim=True)
        band_range = (band_max - band_min).clamp_min(1e-6)

        brightness = random.uniform(-0.12, 0.12)
        contrast = random.uniform(0.88, 1.12)
        band_mean = augmented.mean(dim=(-2, -1), keepdim=True)
        augmented = (augmented - band_mean) * contrast + band_mean
        augmented = augmented + brightness * band_range

        if variant >= 2:
            noise_strength = torch.tensor(
                [1.00, 0.85, 0.60, 0.50, 0.40, 0.35, 0.15, 0.12],
                dtype=augmented.dtype,
            ).view(-1, 1, 1)
            noise = torch.randn_like(augmented) * (0.008 * noise_strength * band_range)
            augmented = augmented + noise

        if variant >= 3:
            augmented[5] *= random.uniform(0.97, 0.99)
            augmented[6] *= random.uniform(0.95, 0.98)
            augmented[7] *= random.uniform(0.95, 0.98)

        return torch.maximum(torch.minimum(augmented, band_max), band_min)
