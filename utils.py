"""Shared reproducibility and visualization helpers."""

import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from constants import COLOR_MAP


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id, color in COLOR_MAP.items():
        colored[mask == class_id] = color
    return colored


def save_colored_outputs(mask: np.ndarray, png_path: Path, pdf_path: Path) -> None:
    colored = colorize_mask(mask)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(colored).save(png_path)
    fig = plt.figure(figsize=(12, 12), dpi=300)
    plt.imshow(colored)
    plt.axis("off")
    plt.tight_layout(pad=0)
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
