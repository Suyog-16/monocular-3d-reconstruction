
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from reconstruction.depthmap import validate_depth_map


def save_depth_visualization(
    depth,
    output_path,
    percentile_clip=True
):
    """
    Generate and save a colorized depth map.

    This is only for visualization.
    The original depth values remain unchanged.
    """

    validate_depth_map(depth)

    if percentile_clip:
        lower = np.percentile(depth, 2)
        upper = np.percentile(depth, 98)
    else:
        lower = np.min(depth)
        upper = np.max(depth)

    if upper <= lower:
        raise ValueError("Depth map has insufficient value variation.")

    # Scale values to 0-255 for visualization
    normalized = np.clip(
        (depth - lower) / (upper - lower),
        0,
        1
    )

    normalized = (normalized * 255).astype(np.uint8)

    # Apply an inferno color map
    colorized = cv2.applyColorMap(
        normalized,
        cv2.COLORMAP_INFERNO
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_path), colorized)

    print(f"Depth visualization saved: {output_path}")

    return colorized


def show_reconstruction_inputs(image, depth):
    """
    Display the original RGB image and predicted depth map.
    """

    validate_depth_map(depth)

    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a valid three-channel BGR image.")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].imshow(image_rgb)
    axes[0].set_title("Original RGB Image")
    axes[0].axis("off")

    depth_plot = axes[1].imshow(depth, cmap="inferno")
    axes[1].set_title("Predicted Relative Depth")
    axes[1].axis("off")

    fig.colorbar(
        depth_plot,
        ax=axes[1],
        fraction=0.046,
        pad=0.04,
        label="Relative depth prediction"
    )

    plt.tight_layout()
    plt.show()
