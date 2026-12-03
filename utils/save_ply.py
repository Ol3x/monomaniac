import numpy as np

def save_ply_binary(points, colors=None, filename="output.ply"):
    """
    Save (N, 3) points and optional (N, 3) or (N, 4) colors to a binary PLY file.

    Args:
        points: (N, 3) numpy array of float32 coordinates
        colors: (N, 3) or (N, 4) numpy array of colors.
                Float values in [0, 1] are automatically converted to uint8 [0, 255].
        filename: Output file path
    """
    points = np.asarray(points, dtype=np.float32)
    n_points = len(points)

    # Process colors
    has_color = colors is not None
    color_props = b""

    if has_color:
        colors = np.asarray(colors)
        if colors.dtype.kind == 'f':  # float type
            colors = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
        elif colors.dtype != np.uint8:
            colors = colors.astype(np.uint8)

        if colors.shape[1] == 3:
            color_props = b"property uchar red\nproperty uchar green\nproperty uchar blue\n"
            dtype = np.dtype([('pos', 'f4', 3), ('col', 'u1', 3)])
        elif colors.shape[1] == 4:
            color_props = b"property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
            dtype = np.dtype([('pos', 'f4', 3), ('col', 'u1', 4)])
        else:
            raise ValueError("Colors must be (N, 3) for RGB or (N, 4) for RGBA")

    with open(filename, "wb") as f:
        # Header
        f.write(b"ply\n")
        f.write(b"format binary_little_endian 1.0\n")
        f.write(f"element vertex {n_points}\n".encode("ascii"))
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        f.write(color_props)
        f.write(b"end_header\n")

        # Write data
        if has_color:
            data = np.zeros(n_points, dtype=dtype)
            data['pos'] = points
            data['col'] = colors
            f.write(data.tobytes())
        else:
            f.write(points.tobytes())

# pmap = e_depth[:,:,None]*ray
# save_ply_binary(pmap.reshape(-1,3), img.reshape(-1,3), "out/saloon.ply")