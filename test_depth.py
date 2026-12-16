
import cv2
import open3d as o3d

from models.depth_estimator import DepthEstimator

from reconstruction.depthmap import (
    relative_to_pseudo_depth,
    save_depth_map
)

from reconstruction.point_cloud import (
    CameraIntrinsics,
    create_point_cloud,
    create_camera_intrinsics
)


def main():

    # 1. Load image
    image = cv2.imread("test_image.png")

    if image is None:
        raise FileNotFoundError("Input image not found.")

    height, width = image.shape[:2]

    print("Image dimensions:", width, height)

    # 2. Predict relative depth
    estimator = DepthEstimator()
    relative_depth = estimator.predict(image)

    # Save original relative predictions
    save_depth_map(
        relative_depth,
        "outputs/depth/depth.npy"
    )

    # 3. Convert relative depth to pseudo-depth
    pseudo_depth = relative_to_pseudo_depth(
        relative_depth,
        min_distance=2.5,
        max_distance=6.0
    )

    # 4. Define approximate camera intrinsics
    focal_length = width

    camera = create_camera_intrinsics(
        width=width,
        height=height,
        fx=focal_length,
        fy=focal_length
    )

    print("\nCamera intrinsic matrix:")
    print(camera.matrix)

    # 5. Generate point cloud
    points, colors = create_point_cloud(
        image,
        pseudo_depth,
        camera,
        stride=1,
        edge_threshold=0.03
    )

    print("\nPoint cloud:")
    print("Number of points:", len(points))
    print("Points shape:", points.shape)
    print("Colors shape:", colors.shape)

    # 6. Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()

    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # 7. Save point cloud
    o3d.io.write_point_cloud(
        "outputs/point_cloud.ply",
        pcd
    )

    print("\nPoint cloud saved.")

    # 8. Visualize
    o3d.visualization.draw_geometries(
        [pcd],
        window_name="Monocular 3D Reconstruction"
    )


if __name__ == "__main__":
    main()
