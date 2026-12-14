
import torch
import cv2
import numpy as np
import open3d as o3d

print("PyTorch:", torch.__version__)
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("Open3D:", o3d.__version__)

print("\nCUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)

    x = torch.randn(1000, 1000, device="cuda")
    print("GPU tensor test:", x.device)
