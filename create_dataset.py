"""Pre-extract and cache BH-UNet training patches."""

import argparse

from dataset import BenthicPatchDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Annotation CSV path")
    parser.add_argument("--data-dir", required=True, help="Split folder with images/ and annotations/")
    parser.add_argument("--cache", required=True, help="Output .pt cache file")
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = BenthicPatchDataset(
        annotations_file=args.csv,
        data_dir=args.data_dir,
        cache_file=args.cache,
        patch_size=args.patch_size,
        stride=args.stride,
    )
    print(f"[INFO] Cached {len(dataset)} patches")


if __name__ == "__main__":
    main()
