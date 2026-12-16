import numpy as np

class CameraIntrinsics:

    def __init__(self,fx,fy,cx,cy):

        if fx <=0 or fy<=0:
            raise ValueError("Focal Length must be positive")

        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy


    @property
    def matrix(self):

        return np.array([
            [self.fx,0,self.cx],
            [0,self.fy,self.cy],
            [0,0,1]
        ],dtype = np.float32)

def back_project(depth,camera):

    height,width = depth.shape  ## depth image is a 2D grid

    u,v = np.meshgrid( # holds the position of pixels, mesh grid converts these arrays into 2d grid
        np.arange(width),
        np.arange(height)
    )

    #back project pixels into 3D

    x = (u - camera.cx) * depth /camera.fx
    y = (v - camera.cy) * depth/camera.fx
    z = depth

    #combine coordinates into (N,3) where N = height x width
    points = np.stack(
        (x,y,z),
        axis = -1
    )
    #every pixel has (x1,y1,z1) ,shape (height,width,3)

    return points.reshape(-1,3)

# for  640 x 480 depth map 
#the func returns (307200,3) array shape


def create_point_cloud(
        image,
        depth,
        camera,
        stride = 2,
        edge_threshold = None
):
    """
    Generate a coloured point cloud from an image and depth map.

    Args:
     image: Original OpenCV BGR image
     depth : Camera-axis pseudo depth map
     camera: Object of CameraIntrinsic.
     stride : sample every nth pixel
     edge_threshold: Optional relative depth gradient threshold to drop
         flying pixels at sharp depth discontinuities (e.g., 0.03).
    
    Returns:
        points: (N, 3) XYZ coordinates.
        colors: (N, 3) RGB colors in [0, 1].
    """

    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a valid three-channel image.")

    if depth.shape != image.shape[:2]:
        raise ValueError("Image and depth dimensions must match.")

    if stride < 1:
        raise ValueError("Stride must be at least 1.")

    # Sample pixels to reduce point count
    sampled_depth = depth[::stride, ::stride]#With stride=2, you keep 1 out of every 4 pixels, so the cloud is 4 times smaller.
    sampled_image = image[::stride, ::stride]

    # Back-project sampled depth values
    points = back_project(sampled_depth, camera)

    # OpenCV uses BGR so we convert sampled colors to RGB
    colors = sampled_image[:, :, ::-1].astype(np.float32) / 255.0 

    colors = colors.reshape(-1, 3) #turns (h, w, 3) into (N, 3)

    if edge_threshold is not None:
        dy = np.abs(np.diff(sampled_depth, axis=0, prepend=sampled_depth[:1, :]))
        dx = np.abs(np.diff(sampled_depth, axis=1, prepend=sampled_depth[:, :1]))
        grad = np.maximum(dx, dy)
        valid = (grad < edge_threshold * sampled_depth).reshape(-1)
        points = points[valid]
        colors = colors[valid]

    return points, colors


def create_camera_intrinsics(
    width,
    height,
    fx=None,
    fy=None
):
    """
    Create camera intrinsics.

    Defaults to an approximate focal length equal
    to the image width.
    """

    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions.")

    if fx is None:
        fx = width

    if fy is None:
        fy = width

    return CameraIntrinsics(
        fx=fx,
        fy=fy,
        cx=width / 2,
        cy=height / 2
    )
