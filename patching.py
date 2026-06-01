"""Patch-grid helpers shared by dataset extraction and inference."""


def axis_starts(length: int, patch_size: int, stride: int) -> list[int]:
    """Return patch starts that always include the final valid border position."""
    if length < patch_size:
        return []
    starts = list(range(0, length - patch_size + 1, stride))
    final_start = length - patch_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def patch_positions(
    height: int, width: int, patch_size: int, stride: int
) -> list[tuple[int, int]]:
    """Return a complete-coverage grid of top-left patch coordinates."""
    return [
        (top, left)
        for top in axis_starts(height, patch_size, stride)
        for left in axis_starts(width, patch_size, stride)
    ]
