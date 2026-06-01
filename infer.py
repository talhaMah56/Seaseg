"""Run sliding-window BH-UNet inference on multispectral GeoTIFF images."""

import argparse
from pathlib import Path

import numpy as np
import rasterio
import torch
from tqdm import tqdm

from constants import BACKGROUND_CLASS, NUM_CLASSES, NUM_CHANNELS
from model import BHUNet
from patching import patch_positions
from utils import save_colored_outputs


def sliding_window_predict(
    model: BHUNet,
    image: np.ndarray,
    device: torch.device,
    patch_size: int = 256,
    stride: int = 256,
    batch_size: int = 16,
) -> np.ndarray:
    """Predict an image using a patch grid and majority voting when patches overlap."""
    _, height, width = image.shape
    pad_height = (patch_size - height % patch_size) % patch_size
    pad_width = (patch_size - width % patch_size) % patch_size
    image = np.pad(image, ((0, 0), (0, pad_height), (0, pad_width)))
    image_tensor = torch.from_numpy(image).float()
    padded_height, padded_width = image.shape[1:]
    votes = np.zeros((NUM_CLASSES, padded_height, padded_width), dtype=np.uint16)
    positions = patch_positions(padded_height, padded_width, patch_size, stride)

    model.eval()
    with torch.no_grad():
        for offset in tqdm(range(0, len(positions), batch_size), desc="Inference"):
            batch_positions = positions[offset : offset + batch_size]
            patches = torch.stack(
                [
                    image_tensor[:, top : top + patch_size, left : left + patch_size]
                    for top, left in batch_positions
                ]
            ).to(device)
            predictions = model(patches).argmax(dim=1).cpu().numpy()
            for prediction, (top, left) in zip(predictions, batch_positions):
                for class_id in range(NUM_CLASSES):
                    votes[class_id, top : top + patch_size, left : left + patch_size] += (
                        prediction == class_id
                    )

    return votes.argmax(axis=0)[:height, :width].astype(np.uint8)


def predict_file(
    model: BHUNet,
    input_path: Path,
    output_dir: Path,
    device: torch.device,
    background_path: Path | None,
    patch_size: int,
    stride: int,
    batch_size: int,
) -> None:
    with rasterio.open(input_path) as src:
        image = src.read()
        profile = src.profile.copy()
    prediction = sliding_window_predict(model, image, device, patch_size, stride, batch_size)

    if background_path is not None:
        with rasterio.open(background_path) as src:
            reference = src.read()
        if reference.shape[1:] != prediction.shape:
            raise ValueError(f"Dimension mismatch: {input_path} and {background_path}")
        prediction[np.all(reference == 0, axis=0)] = BACKGROUND_CLASS

    tiff_dir = output_dir / "results_tiff"
    png_dir = output_dir / "results_png"
    pdf_dir = output_dir / "results_pdf"
    for directory in (tiff_dir, png_dir, pdf_dir):
        directory.mkdir(parents=True, exist_ok=True)

    profile.update(driver="GTiff", dtype="uint8", count=1, compress="lzw")
    with rasterio.open(tiff_dir / input_path.name, "w", **profile) as dst:
        dst.write(prediction, 1)
    save_colored_outputs(
        prediction,
        png_dir / f"{input_path.stem}.png",
        pdf_dir / f"{input_path.stem}.pdf",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", default="outputs/inference")
    parser.add_argument("--background-dir", help="Optional original images used to restore black background pixels")
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument(
        "--stride",
        type=int,
        default=256,
        help="Patch stride. Use 256 for paper-aligned BH-UNet inference or 64 for overlap voting.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BHUNet(in_channels=NUM_CHANNELS, num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    input_dir = Path(args.input_dir)
    background_dir = Path(args.background_dir) if args.background_dir else None
    files = sorted([*input_dir.glob("*.tif"), *input_dir.glob("*.tiff")])
    for input_path in files:
        print(f"[INFO] Processing {input_path.name}")
        predict_file(
            model,
            input_path,
            Path(args.output_dir),
            device,
            background_dir / input_path.name if background_dir else None,
            args.patch_size,
            args.stride,
            args.batch_size,
        )


if __name__ == "__main__":
    main()
