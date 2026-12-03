# ours_standalone_infer.py

from pathlib import Path
import argparse
import json

import numpy as np
import polyscope as ps
import torch

import method.ours_standalone.ours_standalone_config as cfg

from method.ours_standalone.ours_bmk_pipeline import (
    OursStandaloneBenchmarkPipeline,
)


@torch.no_grad()
def infer_ours_standalone(
    sample_path : Path,
):
    files_dir = next(
        parent
        for parent in sample_path.parents
        if parent.name == "files"
    )

    ds_path = files_dir.parent

    pipeline = OursStandaloneBenchmarkPipeline(
        ds_path           = ds_path,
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

    sample_path = sample_path.resolve()

    sample_idx = [
        Path(path).resolve()
        for path in pipeline.dataset.files
    ].index(sample_path)

    sample = pipeline.dataset[
        sample_idx
    ]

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

    point_map_resized, verts, faces = (
        pipeline.head.infer_point_map_and_mesh(
            features,
            rays_resized,
        )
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

    return (
        point_map[0],
        verts[0],
        faces[0],
        rays_orig[0],
        img_orig[0],
    )

def visualize(
    point_map,
    verts,
    faces,
    rays,
    img,
):
    point_map = point_map.cpu().numpy()
    verts = verts.cpu().numpy()
    faces = faces.cpu().numpy()
    rays = rays.cpu().numpy()
    img = img.cpu().numpy()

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
        enabled=False,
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

    point_map, verts, faces, rays, img = infer_ours_standalone(
        sample_path=args.sample_path,
    )
 
    print(f"point_map : {tuple(point_map.shape)}")
    print(f"img       : {tuple(img.shape)}")
    print(f"rays      : {tuple(rays.shape)}")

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

    print(f"point_map : {tuple(point_map.shape)}")
    print(f"verts     : {tuple(verts.shape)}")
    print(f"faces     : {tuple(faces.shape)}")

    visualize(
        point_map,
        verts,
        faces,
        rays,
        img,
    )