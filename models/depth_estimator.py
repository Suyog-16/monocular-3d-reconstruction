
import sys
from pathlib import Path

import torch
import numpy as np

# Locating the model file in the project root 
PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPOSITORY_PATH = PROJECT_ROOT / "third_party" / "Depth-Anything-V2"

sys.path.insert(0, str(REPOSITORY_PATH))

from depth_anything_v2.dpt import DepthAnythingV2


class DepthEstimator:

    def __init__(self, checkpoint_path=None, device=None):

       
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        # Small model configuration
        self.model_config = {
            "encoder": "vits",#vision transformer small
            "features": 64,
            "out_channels": [48, 96, 192, 384]
        }

        # Locate pretrained checkpoint
        if checkpoint_path is None:
            checkpoint_path = (
                PROJECT_ROOT /
                "checkpoints" /
                "depth_anything_v2_vits.pth"
            )

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        self.model = DepthAnythingV2(**self.model_config)

        
        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",# we will first load checkpoint tensors in CPU and then the model to GPU
            weights_only=True
        )

        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device)
        self.model.eval()

        print(f"Depth Anything V2 loaded on {self.device}")

    def predict(self, image, input_size=518):

        """
        Predict relative depth from an input image.

        Args:
            image: OpenCV image in "BGR" format.
            input_size: Model inference resolution.

        Returns:
            depth: 2D NumPy array containing predicted depth.
        """

        if not isinstance(image, np.ndarray):
            raise TypeError("Input image must be a NumPy array.")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image.")# OpenCV expects BGR not RGB

        if image.size == 0:
            raise ValueError("Input image is empty.")

        if input_size <= 0:
            raise ValueError("input_size must be positive.")

        # model itself handles the preprocessing
        with torch.inference_mode():
            depth = self.model.infer_image(
                image,
                input_size
            )

        return depth
