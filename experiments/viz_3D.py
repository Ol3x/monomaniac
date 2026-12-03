# viz_3D.py

from pathlib import Path
import json

import numpy as np
import cv2
import polyscope as ps
import trimesh

import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "-d", "--sample_viz_data_dir",
    type=Path,
    default=Path("out/viz/WMGStereo-Indoor/00"),
)
args = parser.parse_args()

sample_viz_data_dir = args.sample_viz_data_dir

img = cv2.imread(
    sample_viz_data_dir / "rgb.png", 
    cv2.IMREAD_UNCHANGED,
)[:,:,:3][:,:,::-1]

rays    = np.load(sample_viz_data_dir /    "rays.npz")["data"]
valid   = np.load(sample_viz_data_dir /   "valid.npz")["data"]
pmap_gt = np.load(sample_viz_data_dir / "pmap_gt.npz")["data"]

pred_geometry_prefix = "pmap_pred_geometry_"
best_possible_prefix = "pmap_best_possible_given_rel_depth_"

names = sorted(
    p.stem[len(pred_geometry_prefix):]
    for p in sample_viz_data_dir.iterdir()
    if p.stem.startswith(pred_geometry_prefix)
)

pmap_pred_geometries = {
    name: np.load(
        sample_viz_data_dir /
        f"{pred_geometry_prefix}{name}.npz"
    )["data"]
    for name in names
}

pmap_best_possible_given_rel_depths = {
    name: np.load(
        sample_viz_data_dir /
        f"{best_possible_prefix}{name}.npz"
    )["data"]
    for name in names
}

graph_nodes = {}
graph_edges = {}
mesh_verts = {}
mesh_faces = {}

for name in names:
    graph_nodes_path = (
        sample_viz_data_dir /
        f"graph_nodes_{name}.npz"
    )

    if graph_nodes_path.exists():
        graph_nodes[name] = np.load(
            graph_nodes_path
        )["data"]

        graph_edges[name] = np.load(
            sample_viz_data_dir /
            f"graph_edges_{name}.npz"
        )["data"]

        mesh_verts[name] = np.load(
            sample_viz_data_dir /
            f"mesh_verts_{name}.npz"
        )["data"]

        mesh_faces[name] = np.load(
            sample_viz_data_dir /
            f"mesh_faces_{name}.npz"
        )["data"]

# TEMPORARY PLY MESH LOADING START -----------------------------

ply_mesh_names = [
    "MDA",
    "MoGe2",
    "PPD",
]

ply_meshes = {}

for name in ply_mesh_names:
    ply_path = (
        sample_viz_data_dir /
        f"pmap_best_possible_given_rel_depth_{name}_Mesh.ply"
    )

    if ply_path.exists():
        ply_meshes[name] = trimesh.load(
            ply_path,
            process=False,
        )

# TEMPORARY PLY MESH LOADING END -------------------------------

# get canny boundaries
z = pmap_gt[..., 2]
z_clamp = np.clip(z, 0.1, 65)
z_min, z_max = z_clamp[valid].min(), z_clamp[valid].max()
z_v = np.where(valid, z, 0.0)
depth_uint8 = np.clip(
    (z_v - z_min) / (z_max - z_min + 1e-5) * 255,
    0, 255
).astype(np.uint8) 

boundary = cv2.Canny(depth_uint8, 100, 200) > 0
canny_color = np.ones(img.shape)
canny_color[boundary] = (1.,0.,0.)


metrics = {}

for name in names:
    metrics_path = (
        sample_viz_data_dir /
        f"metrics_{name}.txt"
    )

    metrics[name] = {}

    with open(metrics_path) as f:
        for line in f:
            key, value = line.strip().split(": ")
            metrics[name][key] = float(value)

for name in names:
    if "boundary_masked_chamfer_best_possible_geometry_l2_t0" in metrics[name]:
        print(
            f"{name} : "
            f"chamfer : "
            f"{metrics[name]['boundary_masked_chamfer_best_possible_geometry_l2_t0']}, "
            f"p2t : "
            f"{metrics[name]['boundary_masked_p2t_best_possible_geometry_l2_t0']}, "
            f"t2p : "
            f"{metrics[name]['boundary_masked_t2p_best_possible_geometry_l2_t0']}"
        )

axis_nodes = np.array(
    [
        [0,0,0],
        [1,0,0],
        [0,1,0],
        [0,0,1],
    ]
)

axis_edges = np.array(
    [
        [0,1],
        [0,2],
        [0,3],
    ]
)

frame_z = 0.3 # meters
rays_planar = rays / rays[:,:,2][:,:,None] * frame_z

frame_pts = np.stack(
    [
        rays_planar[ 0, 0], # top left
        rays_planar[ 0,-1], # top right
        rays_planar[-1,-1], # bot right
        rays_planar[-1, 0], # bot left
    ],
    axis=0
)

cam_verts = np.concatenate(
    [
        np.array([[0,0,0]]),
        frame_pts,
    ], axis=0
) # origin, top left, top right, bot right, bot left

cam_faces = np.array(
    [
        [0,1,2],
        [0,2,3],
        [0,3,4],
        [0,4,1],
    ]
)

ps.set_verbosity(0)
ps.set_navigation_style("first_person")
ps.set_up_dir("neg_y_up")
ps.set_front_dir("z_front")
ps.init()
ps.set_ground_plane_mode("none")

ps.register_point_cloud(
    name = "cam point",
    points = np.array([[0,0,0]]),
    enabled = False,
    radius = 0.0001,
    point_render_mode = "sphere",
    transparency = 1.0,
)

ps.register_surface_mesh(
    name = "cam frame",
    vertices = cam_verts,
    faces = cam_faces,
    enabled = True,
    color = np.array([229,174,21]) / 255.0,
    edge_width = 1.0,
    transparency=0.75,
)

ps.register_curve_network(
    name = "axis",
    nodes = axis_nodes,
    edges = axis_edges,
    enabled = False,
    radius = 0.00007,
)
radius = 0.0004
aligned_radius = 0.0005

ps_pmap_gt = ps.register_point_cloud(
    name="gt",
    points=pmap_gt[valid],
    enabled=True,
    radius=aligned_radius,
    point_render_mode="sphere",
    transparency=1.0,
)

ps_pmap_gt.add_color_quantity(
    name="rgb",
    values=img[valid].astype(np.float32) / 255.0,
    enabled=True,
)

ps_pmap_gt.add_color_quantity(
    name="canny",
    values=canny_color[valid],
    enabled=False,
)
for name in names:
    pmap_pred_geometry = pmap_pred_geometries[name]
    pmap_best_possible = (
        pmap_best_possible_given_rel_depths[name]
    )

    ps_pmap_pred_geometry = ps.register_point_cloud(
        name=f"{name}_pred_geometry",
        points=pmap_pred_geometry.reshape(-1,3),
        enabled=False,
        radius=radius,
        point_render_mode="sphere",
        transparency=1.0,
    )

    ps_pmap_pred_geometry.add_color_quantity(
        name="rgb",
        values=img.reshape(-1,3).astype(np.float32) / 255.0,
        enabled=True,
    )

    ps_pmap_pred_geometry.add_color_quantity(
        name="canny",
        values=canny_color.reshape(-1,3),
        enabled=False,
    )

    ps_pmap_best_possible = ps.register_point_cloud(
        name=f"{name}_best_possible_given_rel_depth",
        points=pmap_best_possible.reshape(-1,3),
        enabled=False,
        radius=aligned_radius,
        point_render_mode="sphere",
        transparency=1.0,
    )

    ps_pmap_best_possible.add_color_quantity(
        name="rgb",
        values=img.reshape(-1,3).astype(np.float32) / 255.0,
        enabled=True,
    )

    ps_pmap_best_possible.add_color_quantity(
        name="canny",
        values=canny_color.reshape(-1,3),
        enabled=False,
    )

    if name in graph_nodes:
        ps.register_point_cloud(
            name=f"{name}_graph_nodes",
            points=graph_nodes[name],
            enabled=False,
            radius=0.0003,
            point_render_mode="sphere",
            color=np.array([14,27,237]) / 255.0,
            transparency=1.0,
        )

        ps.register_curve_network(
            name=f"{name}_graph_edges",
            nodes=graph_nodes[name],
            edges=graph_edges[name],
            enabled=False,
            radius=0.0001,
            color=np.array([255,255,0]) / 255.0,
        )

        ps.register_surface_mesh(
            name=f"{name}_mesh",
            vertices=mesh_verts[name],
            faces=mesh_faces[name],
            enabled=False,
            color=np.array([32,176,243]) / 255.0,
            edge_width=0.5,
            transparency=1.0,
        )

# TEMPORARY PLY MESH REGISTRATION START ------------------------

for name, mesh in ply_meshes.items():
    ps.register_surface_mesh(
        name=f"{name}_reconstructed_mesh",
        vertices=np.asarray(mesh.vertices),
        faces=np.asarray(mesh.faces),
        enabled=False,
        color=np.array([32,176,243]) / 255.0,
        edge_width=0.5,
        transparency=1.0,
    )

# TEMPORARY PLY MESH REGISTRATION END --------------------------

points = pmap_gt[valid]

target = points.mean(axis=0)

distance = max(
    float(points[:, 2].max() - points[:, 2].min()),
    1.0,
) * 1.5

camera = (
    target[0],
    target[1],
    target[2] - distance,
)

ps.look_at_dir(
    camera,
    target,
    (0.0, -1.0, 0.0),
)

view = json.loads(ps.get_view_as_json())
view["nearClip"] = 0.00001
view["farClip"] = 10000.0
ps.set_view_from_json(json.dumps(view))

ps.show()