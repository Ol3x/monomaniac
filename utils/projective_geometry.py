import numpy as np
from   numpy.typing import NDArray

def get_z_depth_from_disp(
        disp : NDArray,
        B    : float, 
        fx   : float,
):
    """
    Inputs:
        disp  : (H,W) in pixel units
        B     : baseline in meters
        fx    : in pixel units
    Returns:
        depth : (H,W) in meters
    """
    disp  = disp.astype(np.float64)
    eps = 1e-4
    disp = np.clip(disp, eps, None)
    depth = (fx * B) / disp
    return depth

def get_point_map_from_z_depth_and_intrinsics(
        depth : NDArray[np.float32],
        fx    : float, 
        fy    : float,
        cx    : float,
        cy    : float,
):
    Z   = depth
    H,W = Z.shape

    u = np.arange(W)
    v = np.arange(H)
    uu, vv = np.meshgrid(u, v)

    X = (uu - cx) * Z / fx
    Y = (vv - cy) * Z / fy

    point_map = np.stack([X, Y, Z], axis=-1)

    return point_map

def get_point_map_from_e_depth_and_rays(
        e_depth    : NDArray[np.float32],
        ray_dir : NDArray[np.float32],
):
    """
    Inputs :
            e_depth    : (H,W) e_depthance along the ray
            ray_dir : (H,W,3) rays directions in the camera coordinate system
            with convention (right,down,forward) such that each cell contains r in R³ with ||r|| = 1
    Returns :
            point_map     : (H,W,3) in the camera coordinate system with convention (right,down,forward)
    """
    return e_depth[:,:,None] * ray_dir

def get_ray_dir_from_pinhole_intrinsics(
        fx        : float, 
        fy        : float,
        cx        : float,
        cy        : float,
        H         : int,
        W         : int,
):
        """
        Inputs : 
                fx, fy, cx, cy : pinhole intrinsic parameters
                H,W : height and width in pixels
        Returns :
                ray_dir : (H,W,3) rays directions in the camera coordinate system
                with convention (right,down,forward) such that each cell contains r in R³ with ||r|| = 1
        """
        u = np.arange(W, dtype=np.float32)
        v = np.arange(H, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)

        Z = np.full((H,W), 1, dtype=np.float32)

        X = (uu - cx) / fx
        Y = (vv - cy) / fy

        image_plane_rays = np.stack([X, Y, Z], axis=-1)                 # (H,W,3)
        norm = np.linalg.norm(image_plane_rays, axis=-1, keepdims=True) # (H,W,1)
        return(image_plane_rays / norm).astype(np.float32)              # (H,W,3)

def get_e_depth_from_point_map(
        point_map : NDArray[np.float32],
):
        """
        Inputs : 
                point_map : (H,W,3) in meters with convention (right,down,forward)
        Returns :
                e_depth      : (H,W) euclidean distance along rays in meters
        """
        return np.linalg.norm(point_map, axis=-1).astype(np.float32) # (H,W)

def get_e_depth_and_ray_dir_from_point_map(
        point_map : NDArray[np.float32],
):
        """
        Inputs : 
                point_map : (H,W,3) in meters with convention (right,down,forward)
        Returns :
                e_depth      : (H,W) euclidean distance along rays in meters
                ray_dir : (H,W,3) rays directions in the camera coordinate system
                with convention (right,down,forward) such that each cell contains r in R³ with ||r|| = 1
        """
        e_depth = np.linalg.norm(point_map, axis=-1).astype(np.float32) # (H,W)
        ray_dir = point_map / e_depth[...,None]
        return e_depth, ray_dir
