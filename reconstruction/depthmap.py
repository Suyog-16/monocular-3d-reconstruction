
from pathlib import Path

import numpy as np


def validate_depth_map(depth):
    """
    Validate a predicted depth map.

    Expected:
    
    2D NumPy array containing  finite numerical values.
    """

    if not isinstance(depth, np.ndarray):
        raise TypeError("Depth map must be a NumPy array.")

    if depth.ndim != 2:
        raise ValueError("Depth map must be a 2D array.")

    if depth.size == 0:
        raise ValueError("Depth map is empty.")

    if not np.isfinite(depth).all():
        raise ValueError("Depth map contains NaN or infinite values.")

    return True


def get_depth_statistics(depth):
    """
    Calculate basic statistical properties of a depth map.
    """

    validate_depth_map(depth)

    return {
        "shape": depth.shape,
        "dtype": str(depth.dtype),
        "min": float(np.min(depth)),
        "max": float(np.max(depth)),
        "mean": float(np.mean(depth)),
        "median": float(np.median(depth)),
        "std": float(np.std(depth))
    }


def save_depth_map(depth, output_path):
    """
    Save the original depth predictions as a NumPy file.

    No normalization or scaling is performed.
    """

    validate_depth_map(depth)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(output_path, depth)

    print(f"Depth map saved: {output_path}")


def load_depth_map(input_path):
    """
    Load a previously saved raw depth map.
    """

    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"File not found: {input_path}")

    depth = np.load(input_path, allow_pickle=False)

    validate_depth_map(depth)

    return depth
