"""Align multispectral GeoTIFF scenes to a balanced multi-AOI spectral reference."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio

from constants import NUM_CHANNELS


@dataclass
class SceneStats:
    path: Path
    means: np.ndarray
    stds: np.ndarray


def list_tiffs(directory: Path) -> list[Path]:
    return sorted([*directory.glob("*.tif"), *directory.glob("*.tiff")])


def read_stats(path: Path) -> SceneStats:
    with rasterio.open(path) as src:
        image = src.read()
    if image.shape[0] != NUM_CHANNELS:
        raise ValueError(f"{path} has {image.shape[0]} bands; expected {NUM_CHANNELS}")
    valid = ~np.all(image == 0, axis=0)
    if not np.any(valid):
        raise ValueError(f"{path} contains no non-black pixels")
    pixels = image[:, valid].astype(np.float64)
    return SceneStats(path=path, means=pixels.mean(axis=1), stds=pixels.std(axis=1))


def select_anchor(directory: Path) -> SceneStats:
    """Select the AOI scene closest to the local median per-band signature."""
    stats = [read_stats(path) for path in list_tiffs(directory)]
    if not stats:
        raise ValueError(f"No TIFF scenes found in anchor directory: {directory}")
    means = np.stack([scene.means for scene in stats])
    median = np.median(means, axis=0)
    distances = np.linalg.norm(means - median, axis=1)
    return stats[int(np.argmin(distances))]


def build_reference(anchor_dirs: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Average representative statistics across geographically distinct AOIs."""
    anchors = [select_anchor(directory) for directory in anchor_dirs]
    for anchor in anchors:
        print(f"[INFO] Selected AOI anchor: {anchor.path}")
    means = np.mean(np.stack([anchor.means for anchor in anchors]), axis=0)
    stds = np.mean(np.stack([anchor.stds for anchor in anchors]), axis=0)
    return means, stds


def normalize_scene(
    input_path: Path,
    output_path: Path,
    reference_means: np.ndarray,
    reference_stds: np.ndarray,
) -> None:
    """Match each non-black band distribution to the shared reference."""
    with rasterio.open(input_path) as src:
        image = src.read()
        profile = src.profile.copy()
    if image.shape[0] != NUM_CHANNELS:
        raise ValueError(f"{input_path} has {image.shape[0]} bands; expected {NUM_CHANNELS}")

    valid = ~np.all(image == 0, axis=0)
    normalized = image.astype(np.float32)
    if np.any(valid):
        for band in range(NUM_CHANNELS):
            pixels = image[band][valid].astype(np.float64)
            scene_std = pixels.std()
            if scene_std == 0:
                print(f"[WARN] Skipping constant band {band + 1} in {input_path.name}")
                continue
            scale = reference_stds[band] / scene_std
            offset = reference_means[band] - scale * pixels.mean()
            normalized[band][valid] = image[band][valid] * scale + offset

    if np.issubdtype(np.dtype(profile["dtype"]), np.integer):
        limits = np.iinfo(profile["dtype"])
        normalized = np.clip(normalized, limits.min, limits.max)
    normalized[:, ~valid] = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(normalized.astype(profile["dtype"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, help="Directory of scenes to normalize")
    parser.add_argument("--output-dir", required=True, help="Directory for normalized GeoTIFF scenes")
    parser.add_argument(
        "--anchor-dir",
        action="append",
        required=True,
        help="AOI directory used to derive the balanced reference. Repeat for each AOI.",
    )
    parser.add_argument(
        "--reference-dir",
        help="Directory for reference_means.npy and reference_stds.npy. Defaults to output-dir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    reference_dir = Path(args.reference_dir) if args.reference_dir else output_dir
    reference_dir.mkdir(parents=True, exist_ok=True)

    reference_means, reference_stds = build_reference([Path(path) for path in args.anchor_dir])
    np.save(reference_dir / "reference_means.npy", reference_means)
    np.save(reference_dir / "reference_stds.npy", reference_stds)

    scenes = list_tiffs(input_dir)
    if not scenes:
        raise ValueError(f"No TIFF scenes found in input directory: {input_dir}")
    for scene in scenes:
        output_path = output_dir / scene.name
        normalize_scene(scene, output_path, reference_means, reference_stds)
        print(f"[INFO] Saved {output_path}")


if __name__ == "__main__":
    main()
