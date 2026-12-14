
import argparse
from pathlib import Path

import cv2

from models.depth_estimator import DepthEstimator

from reconstruction.depthmap import (
    save_depth_map,
    get_depth_statistics
)

from utils.visualization import (
    save_depth_visualization,
    show_reconstruction_inputs
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=str,
        required=True
    )

    args = parser.parse_args()

    # Load input image
    image = cv2.imread(args.image)

    if image is None:
        raise FileNotFoundError(
            f"Cannot load image: {args.image}"
        )

    print("Input image:", image.shape)

    # Initialize depth estimator
    estimator = DepthEstimator()

    # Generate depth prediction
    depth = estimator.predict(image)

    # Display depth statistics
    stats = get_depth_statistics(depth)

    print("\nDepth statistics:")

    for key, value in stats.items():
        print(f"{key}: {value}")

    # Save raw depth map
    save_depth_map(
        depth,
        "outputs/depth/depth.npy"
    )

    # Save colorized depth visualization
    save_depth_visualization(
        depth,
        "outputs/depth/depth_visualization.png"
    )

    # Display original image and depth map
    show_reconstruction_inputs(image, depth)


if __name__ == "__main__":
    main()
