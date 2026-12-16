# Monocular 3D Reconstruction

Simple pipeline to estimate a depth map from a single RGB image using [Depth Anything V2](third_party/Depth-Anything-V2) (ViT-Small) and back-project it into a colored 3D point cloud with Open3D.

## Structure

- `models/depth_estimator.py` — Wrapper around `DepthAnythingV2` (`vits` encoder, loads `checkpoints/depth_anything_v2_vits.pth`).
- `reconstruction/depthmap.py` — Depth validation, stats, saving/loading `.npy` maps, and converting relative depth to pseudo-depth (`relative_to_pseudo_depth`).
- `reconstruction/point_cloud.py` — `CameraIntrinsics`, pixel back-projection, and colored point cloud generation.
- `utils/visualization.py` — Inferno colormap depth visualization (`save_depth_visualization`) and side-by-side RGB/depth plotting (`show_reconstruction_inputs`).
- `test_depth.py` — End-to-end script that runs depth estimation on `test_image.png`, saves outputs, and opens the Open3D point cloud viewer.
- `test_env.py` — Prints PyTorch, OpenCV, NumPy, Open3D versions and checks CUDA availability.
- `test_relative.py` — Quick sanity check for `relative_to_pseudo_depth`.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Ensure the Depth Anything V2 ViT-Small checkpoint is present at:
   ```
   checkpoints/depth_anything_v2_vits.pth
   ```
3. (Optional) Verify the environment and GPU:
   ```bash
   python test_env.py
   ```

## Usage

Run the reconstruction pipeline on `test_image.png`:

```bash
python test_depth.py
```

This will:
1. Predict relative depth from `test_image.png` and save it to `outputs/depth/depth.npy`.
2. Map relative depth into pseudo-depth (`2.5` to `6.0` range).
3. Back-project pixels into 3D using `CameraIntrinsics` (`fx=width, fy=width, cx=width/2, cy=height/2`) and filter sharp depth-edge discontinuities.
4. Save the colored point cloud to `outputs/point_cloud.ply` and open an Open3D visualization window.

## Sample Results

Running on `test_image.png` (`750 x 500`):

- **Depth map (`outputs/depth/depth.npy`)**: `(500, 750)` `float32` array (values from `0.0` to `8.93`).
- **Point cloud (`outputs/point_cloud.ply`)**: `361,867` colored 3D points (`stride=1`, `edge_threshold=0.03`).

| Input Image | Depth Visualization | 3D Point Cloud |
| --- | --- | --- |
| ![Input Image](test_image.png) | ![Depth Visualization](outputs/depth/depth_visualization.png) | ![3D Point Cloud](outputs/point_cloud_visualization.png) |
