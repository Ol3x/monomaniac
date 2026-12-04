# ours_standalone_infer.py

from pathlib import Path
import argparse
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import polyscope as ps
import torch

from utils.depth_to_viz import depth_to_viz

import method.ours_standalone.ours_standalone_config as cfg

from method.ours_standalone.ours_bmk_pipeline import (
    OursStandaloneBenchmarkPipeline,
)


@torch.no_grad()
def infer_ours_standalone(
    sample_path : Path,
):
    pipeline = OursStandaloneBenchmarkPipeline(
        ds_path           = None,
        tree_depth        = cfg.tree_depth,
        tree_width        = cfg.tree_width,
        Hn                = cfg.Hn,
        Wn                = cfg.Wn,
        backbone          = cfg.backbone,
        dino_repo_dir     = cfg.dino_repo_dir,
        dino_ckpt_path    = cfg.dino_ckpt_path,
        dav3_repo_dir     = cfg.dav3_repo_dir,
        dav3_model_dir    = cfg.dav3_model_dir,
        ours_ckpt_path    = cfg.inference_ckpt_path,
        P                 = cfg.P,
        D                 = cfg.D,
        K                 = cfg.K,
        min_e_depth       = cfg.min_e_depth,
        max_e_depth       = cfg.max_e_depth,
        use_torch_compile = False,
        channels_last     = cfg.channels_last,
        batch_size        = 1,
        num_workers       = cfg.num_workers,
        boundary_metrics  = False,
    )

    with np.load(sample_path) as data:
        img_orig = data["img"]
        targ_e_depth = data["e_depth"]
        rays_orig = data["rays"]
        valid = data["valid"]

    img_resized = cv2.resize(
        img_orig,
        (cfg.Wn, cfg.Hn),
        interpolation=cv2.INTER_NEAREST,
    )

    rays_resized = cv2.resize(
        rays_orig,
        (cfg.Wn, cfg.Hn),
        interpolation=cv2.INTER_LINEAR,
    )
    rays_resized /= np.linalg.norm(
        rays_resized,
        axis=-1,
        keepdims=True,
    )

    sample = (
        img_orig,
        targ_e_depth,
        rays_orig,
        valid,
        img_resized.transpose(2,0,1),
        rays_resized.transpose(2,0,1),
    )

    batch = tuple(
        torch.as_tensor(array)[None]
        for array in sample
    )

    (
        img_orig,
        targ_e_depth,
        rays_orig,
        valid,
        img_resized,
        rays_resized,
    ) = batch

    if pipeline.channels_last:
        img_resized = img_resized.contiguous(
            memory_format=torch.channels_last,
        )

        rays_resized = rays_resized.contiguous(
            memory_format=torch.channels_last,
        )

    img_resized = img_resized.to(
        pipeline.device,
        non_blocking=True,
    )

    rays_resized = rays_resized.to(
        pipeline.device,
        non_blocking=True,
    )

    features = pipeline.backbone(
        img_resized,
        rays_resized,
    )

    (
        point_map_resized,
        verts,
        faces,
        e_depth_resized,
        _,
        _,
        horiz,
        verti,
        pixel_inst,
        horiz_pix,
        verti_pix,
    ) = pipeline.head.infer_point_map_and_mesh(
        features,
        rays_resized,
        return_preds=True,
    )

    graph_nodes, graph_edges = pipeline.head.infer_graph(
        horiz,
        verti,
        pixel_inst,
        point_map_resized,
    )

    e_depth = torch.linalg.norm(
        point_map_resized,
        dim=-1,
    )

    Hd, Wd = img_orig.shape[1:3]

    e_depth = pipeline.head.resize_to_data_resolution(
        e_depth=e_depth,
        Hd=Hd,
        Wd=Wd,
    )

    rays_orig = rays_orig.to(
        pipeline.device,
        non_blocking=True,
    )

    point_map = (
        e_depth[:,:,:,None] * rays_orig
    )

    z_depth = point_map[...,2]

    return (
        point_map[0],
        verts[0],
        faces[0],
        rays_orig[0],
        img_orig[0],
        z_depth[0],
        pixel_inst[0],
        horiz_pix[0],
        verti_pix[0],
        graph_nodes[0],
        graph_edges[0],
    )

def visualize(
    point_map,
    verts,
    faces,
    rays,
    img,
    z_depth,
    pixel_inst,
    horiz_pix,
    verti_pix,
    graph_nodes,
    graph_edges,
):
    depth_viz = depth_to_viz(
        z_depth[None],
        torch.ones_like(
            z_depth[None],
            dtype=torch.bool,
        ),
    )[0]

    point_map = point_map.cpu().numpy()
    verts = verts.cpu().numpy()
    faces = faces.cpu().numpy()
    rays = rays.cpu().numpy()
    img = img.cpu().numpy()

    pixel_inst = pixel_inst.cpu().numpy()
    horiz_pix = horiz_pix.cpu().numpy()
    verti_pix = verti_pix.cpu().numpy()
    graph_nodes = graph_nodes.cpu().numpy()
    graph_edges = graph_edges.cpu().numpy()

    Hd, Wd = img.shape[:2]

    pixel_inst = cv2.resize(
        pixel_inst.astype(np.int32),
        (Wd, Hd),
        interpolation=cv2.INTER_NEAREST,
    )

    colors = np.array(
        [
            [ 31, 119, 180],
            [255, 127,  14],
            [ 44, 160,  44],
        ],
        dtype=np.float32,
    ) / 255.0

    pixel_inst_viz = colors[pixel_inst]

    horiz_pix = np.pad(
        horiz_pix,
        ((0,0), (0,1)),
        constant_values=True,
    )

    horiz_pix_viz = cv2.resize(
        horiz_pix.astype(np.float32),
        (Wd, Hd),
        interpolation=cv2.INTER_NEAREST,
    )
    horiz_pix_viz = 1.0 - horiz_pix_viz

    verti_pix = np.pad(
        verti_pix,
        ((0,1), (0,0)),
        constant_values=True,
    )

    verti_pix_viz = cv2.resize(
        verti_pix.astype(np.float32),
        (Wd, Hd),
        interpolation=cv2.INTER_NEAREST,
    )
    verti_pix_viz = 1.0 - verti_pix_viz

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

    frame_z = 0.3

    rays_planar = (
        rays
        / rays[:,:,2][:,:,None]
        * frame_z
    )

    frame_pts = np.stack(
        [
            rays_planar[ 0, 0],
            rays_planar[ 0,-1],
            rays_planar[-1,-1],
            rays_planar[-1, 0],
        ],
        axis=0,
    )

    cam_verts = np.concatenate(
        [
            np.array([[0,0,0]]),
            frame_pts,
        ],
        axis=0,
    )

    cam_faces = np.array(
        [
            [0,1,2],
            [0,2,3],
            [0,3,4],
            [0,4,1],
        ]
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 10),
    )

    fig.canvas.manager.set_window_title(
        "MonoManiac predictions"
    )

    panels = [
        ("RGB", img, None),
        ("Depth", depth_viz, None),
        ("Pixel instances", pixel_inst_viz, None),
        ("Horizontal connectivity", horiz_pix_viz, "gray"),
        ("Vertical connectivity", verti_pix_viz, "gray"),
    ]

    for ax, (title, array, cmap) in zip(
        axes.flat,
        panels,
    ):
        ax.imshow(
            array,
            cmap=cmap,
            vmin=0.0 if cmap == "gray" else None,
            vmax=1.0 if cmap == "gray" else None,
        )
        ax.set_title(title)
        ax.axis("off")

    axes.flat[-1].axis("off")

    fig.tight_layout()

    plt.show()

    ps.set_verbosity(0)
    ps.set_navigation_style("first_person")
    ps.set_up_dir("neg_y_up")
    ps.set_front_dir("z_front")
    ps.init()



    ps.set_ground_plane_mode("none")

    ps.register_point_cloud(
        name="cam point",
        points=np.array([[0,0,0]]),
        enabled=False,
        radius=0.0001,
        point_render_mode="sphere",
        transparency=1.0,
    )

    ps.register_surface_mesh(
        name="cam frame",
        vertices=cam_verts,
        faces=cam_faces,
        enabled=True,
        color=np.array([229,174,21]) / 255.0,
        edge_width=1.0,
        transparency=0.75,
    )

    ps.register_curve_network(
        name="axis",
        nodes=axis_nodes,
        edges=axis_edges,
        enabled=False,
        radius=0.00007,
    )

    ps_pmap = ps.register_point_cloud(
        name="point map",
        points=point_map.reshape(-1,3),
        enabled=True,
        radius=0.0005,
        point_render_mode="sphere",
        transparency=1.0,
    )

    ps_pmap.add_color_quantity(
        name="rgb",
        values=img.reshape(-1,3),
        enabled=True,
    )

    ps.register_surface_mesh(
        name="mesh",
        vertices=verts,
        faces=faces,
        enabled=False,
        edge_width=0.4,
        transparency=1.0,
    )

    ps.register_point_cloud(
        name="graph nodes",
        points=graph_nodes,
        enabled=False,
        radius=0.0003,
        point_render_mode="sphere",
        color=np.array([14,27,237]) / 255.0,
        transparency=1.0,
    )

    ps.register_curve_network(
        name="graph edges",
        nodes=graph_nodes,
        edges=graph_edges,
        enabled=False,
        radius=0.0001,
        color=np.array([255,255,0]) / 255.0,
    )

    points = point_map.reshape(-1,3)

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


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-s",
        type=Path,
        required=True,
        dest="sample_path",
    )

    args = parser.parse_args()

    (
        point_map,
        verts,
        faces,
        rays,
        img,
        z_depth,
        pixel_inst,
        horiz_pix,
        verti_pix,
        graph_nodes,
        graph_edges,
    ) = infer_ours_standalone(
        sample_path=args.sample_path,
    )

    assert point_map.shape == (
        img.shape[0],
        img.shape[1],
        3,
    )

    assert verts.ndim == 2
    assert verts.shape[1] == 3

    assert faces.ndim == 2
    assert faces.shape[1] == 3

    assert torch.isfinite(
        point_map
    ).all()

    assert torch.isfinite(
        verts
    ).all()

    if faces.numel() > 0:
        assert faces.min() >= 0
        assert faces.max() < verts.shape[0]

    visualize(
        point_map,
        verts,
        faces,
        rays,
        img,
        z_depth,
        pixel_inst,
        horiz_pix,
        verti_pix,
        graph_nodes,
        graph_edges,
    )