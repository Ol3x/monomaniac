import numpy as np
from numpy.typing import NDArray
import trimesh

def get_patch_inst_labels(
        ray_dir      : NDArray[np.float32], 
        e_depth         : NDArray[np.float32], 
        K            : int,
):
    """    
    Args :
            ray_dir  : (H,W,3) unit norm light rays 
            e_depth  : (H,W) euclidean distance along rays
            K        : maximum number of components to annotate per patch
    Returns:
            topk_anchors        : (H/P,W/P,K,2) int64 pixel coords, [-1,-1] 
                                 for inactive
            topk_anchor_e_depth : (H/P,W/P,K)   float32 strictly positive, 
                                 except -1 for inactive
            num_inst            : (H/P,W/P)     int8 in [0,K-1] 
                                 (0 means 1 and so on, samples where 
                                 a patch has no inst are excluded, we only keep
                                 K instances (annotated K-1) when there are more)
            pixel_inst         : (H,W) int8 in [-1,K-1], -1 for removed component
            pixel_shift        : (H,W) float32, euclidean depth shift from anchor point
            horiz              : (Hp,Wp-1,K,K) patch instance horizontal connectivity
            verti              : (Hp-1,Wp,K,K) patch instance vertical connectivity
    """
    P = 16
    point_map = e_depth[...,None] * ray_dir
    H,W = e_depth.shape
    assert (H%P,W%P) == (0,0), "H and W should be divisible by P"

    topk_anchors        = - np.ones((H//P,W//P,K,2), dtype=np.int64)
    topk_anchor_e_depth = - np.ones((H//P,W//P,K), dtype=np.float32)
    num_inst            = - np.ones((H//P,W//P), dtype = np.int8)

    pixel_inst  = - np.ones((H,W), dtype=np.int8)
    pixel_shift = np.zeros((H,W), dtype=np.float32)

    grid_i, grid_j = np.meshgrid(
        np.arange(H, dtype=np.int64),
        np.arange(W, dtype=np.int64),
        indexing="ij",
    )
    verts = np.stack([grid_i, grid_j], axis=-1)  # (H,W,2)

    right = verts[  :, 1:]  # (H,W-1,2)
    bot   = verts[ 1:,  :]  # (H-1,W,2)
    left  = verts[  :,:-1]  # (H,W-1,2)
    top   = verts[:-1,  :]  # (H-1,W,2)

    horiz = np.stack([left,right], axis=2) # (H,W-1,2,2)
    verti = np.stack([ top,  bot], axis=2) # (H-1,W,2,2)

    padded_horiz = np.pad(
        horiz, 
        pad_width=((0,0),(1,1),(0,0),(0,0)), 
        mode="edge", # borders and corners replication 
    ) # (H,W+1,2,2)

    padded_verti = np.pad(
        verti, 
        pad_width=((1,1),(0,0),(0,0),(0,0)), 
        mode="edge", # borders and corners replication 
    ) # (H+1,W,2,2)

    horiz_left  = padded_horiz[  :,:-2] # (H,W-1,2,2) 
    horiz_right = padded_horiz[  :, 2:] # (H,W-1,2,2)

    verti_top   = padded_verti[:-2,  :] # (H-1,W,2,2)  
    verti_bot   = padded_verti[ 2:,  :] # (H-1,W,2,2)

    horiz_pts       = point_map[horiz      [...,0],       horiz[...,1]] # (H,W-1,2,3)
    horiz_left_pts  = point_map[horiz_left [...,0],  horiz_left[...,1]] # (H,W-1,2,3)
    horiz_right_pts = point_map[horiz_right[...,0], horiz_right[...,1]] # (H,W-1,2,3)

    verti_pts       = point_map[verti      [...,0],       verti[...,1]] # (H-1,W,2,3)
    verti_top_pts   = point_map[verti_top  [...,0],   verti_top[...,1]] # (H-1,W,2,3)
    verti_bot_pts   = point_map[verti_bot  [...,0],   verti_bot[...,1]] # (H-1,W,2,3)

    horiz_vect       =       horiz_pts[:,:,1] -       horiz_pts[:,:,0]  # (H,W-1,3)
    horiz_left_vect  =  horiz_left_pts[:,:,1] -  horiz_left_pts[:,:,0]  # (H,W-1,3)
    horiz_right_vect = horiz_right_pts[:,:,1] - horiz_right_pts[:,:,0]  # (H,W-1,3)

    verti_vect       =       verti_pts[:,:,1] -       verti_pts[:,:,0]  # (H-1,W,3)
    verti_top_vect   =   verti_top_pts[:,:,1] -   verti_top_pts[:,:,0]  # (H-1,W,3)
    verti_bot_vect   =   verti_bot_pts[:,:,1] -   verti_bot_pts[:,:,0]  # (H-1,W,3)

    horiz_size       = np.linalg.norm(horiz_vect,       axis=-1) # (H,W-1)
    horiz_left_size  = np.linalg.norm(horiz_left_vect,  axis=-1) # (H,W-1)
    horiz_right_size = np.linalg.norm(horiz_right_vect, axis=-1) # (H,W-1)
    
    verti_size     = np.linalg.norm(verti_vect,     axis=-1)     # (H-1,W)
    verti_top_size = np.linalg.norm(verti_top_vect, axis=-1)     # (H-1,W)
    verti_bot_size = np.linalg.norm(verti_bot_vect, axis=-1)     # (H-1,W)
    
    horiz_neighbors = np.stack(
        [
            horiz_left_size,
            horiz_right_size,
        ],
        axis=0,
    )

    verti_neighbors = np.stack(
        [
            verti_top_size,
            verti_bot_size,
        ],
        axis=0,
    )

    eps = 1e-3
    horiz_nb_pseudomin = np.min(
        np.where(horiz_neighbors > eps, horiz_neighbors, np.inf),
        axis=0,
    ) # (H,W-1)

    verti_nb_pseudomin = np.min(
        np.where(verti_neighbors > eps, verti_neighbors, np.inf),
        axis=0,
    ) # (H-1,W)

    disprop_factor = 6.0
    max_conti_size = 0.3
    horiz_disc = (
        (horiz_size >= horiz_nb_pseudomin * disprop_factor) | 
        (np.max(horiz_neighbors, axis=0) <= eps)            |
        (horiz_size > max_conti_size)
    )
    verti_disc = (
        (verti_size >= verti_nb_pseudomin * disprop_factor) | 
        (np.max(verti_neighbors, axis=0) <= eps)            |
        (verti_size > max_conti_size)
    )

    horiz_patch = horiz//P
    verti_patch = verti//P

    horiz_intrapatch = (horiz_patch[...,0,1] == horiz_patch[...,1,1])
    verti_intrapatch = (verti_patch[...,0,0] == verti_patch[...,1,0])

    edges_2d = np.concatenate(
        [
            horiz[~horiz_disc & horiz_intrapatch],
            verti[~verti_disc & verti_intrapatch],
        ], axis=0,
    )

    # these will be usefull below to retrieve the (Hp,Wp-1,K,K)
    # horizontal and (Hp-1,Wp,K,K) vertical connectivities

    horiz_interpatch  = ~horiz_intrapatch
    verti_interpatch = ~verti_intrapatch

    interpatch_hz_cont = ~horiz_disc & horiz_interpatch
    interpatch_vt_cont = ~verti_disc & verti_interpatch

    # retrieve components using intrapatch edges

    global_2d_to_1d_idx = np.ravel_multi_index(
        (verts[...,0], verts[...,1]),
        dims=(H,W)
    )

    global_1d_to_2d_idx = verts.reshape(-1,2)

    edges_1d = global_2d_to_1d_idx[edges_2d[...,0], edges_2d[...,1]]

    components = trimesh.graph.connected_components(
        edges=edges_1d,
        nodes=None,
        min_len=1,
    )

    patch_cc = {
        (i,j) : [] for i in range(H//P) for j in range(W//P)
    }

    for c in components:
        idx_2d = global_1d_to_2d_idx[c[0]]
        patch_idx = (idx_2d // P)
        patch_i, patch_j = int(patch_idx[0]), int(patch_idx[1])
        patch_cc[patch_i, patch_j].append(c)

    for i in range(H//P):
        for j in range(W//P):
            # Sort CCs by num nodes and only keep components with 
            # at least one edge and keep only the K most populated 
            # ccs when there is more than K
            cc = [
                c for c in sorted(patch_cc[i,j], key=len) #used to be : lambda x: x.size but len is better if some trimesh dependency changes
                if len(c) >= 2
            ][::-1][:K]
            
            # annotate num_inst (0 for 1 inst and so on)
            num_inst[i,j] = len(cc) - 1

            anchors = []

            # for each cc, compute anchor pixel (central pixel) in discrete px cords
            for c in cc:
                c_2d = global_1d_to_2d_idx[c]
                median = np.median(c_2d, axis=0)
                nearest = c_2d[np.argmin(np.linalg.norm(c_2d - median, axis=1))]
                anchors.append(nearest)

            # sort ccs by euclidean depth of anchor pixel, nearest to farthest
            depths = [e_depth[p[0], p[1]] for p in anchors]
            order = np.argsort(depths)
            cc      = [cc[i] for i in order]
            anchors = [anchors[i] for i in order]
            depths  = [depths[i] for i in order]

            # annotate topk anchors
            topk_anchors[i,j] = (
                anchors[:K] +
                [np.array([-1, -1], dtype=int)] * max(0, K - len(anchors))
            )

            topk_anchor_e_depth[i,j] = (
                depths[:K] +
                [-1] * max(0, K - len(depths))
            )

            # for each cc, annotate each pixel's shift and inst
            for idx, c in enumerate(cc):
                c_2d = global_1d_to_2d_idx[c]
                pixel_shift[c_2d[...,0], c_2d[...,1]] = (
                    depths[idx] - e_depth[c_2d[...,0], c_2d[...,1]]
                )
                pixel_inst[c_2d[...,0], c_2d[...,1]] = idx

    # retrieve the (Hp,Wp-1,K,K) horizontal and (Hp-1,Wp,K,K) 
    # vertical connectivities using pixel instance and 
    # interpatch horizontal and vertical discontinuities

    # horiz part

    horiz = np.stack(
        [
            pixel_inst[:,:-1],
            pixel_inst[:, 1:],
        ],
        axis=-1,
    ) # (H,W-1,2)

    horiz_missing = (horiz == -1).any(axis=-1) # (H,W-1)

    horiz[horiz == -1] = 0 # (H,W-1,2)

    horiz = K*horiz[:,:,0] + horiz[:,:,1] # (H,W-1)
    horiz = np.eye(K**2)[horiz].astype(bool) # (H,W-1,K**2)
    horiz = horiz.reshape(H,W-1,K,K)
    horiz = horiz & ~horiz_missing[:,:,None,None] & interpatch_hz_cont[:,:,None,None]

    horiz = horiz[:,:-(P-1),:,:] # (H,W-P,K,K)
    horiz = horiz.reshape(H//P,P,W//P - 1, P, K,K).transpose(
        0,2,4,5,1,3,
    ) # (Hp,Wp-1,K,K,P,P)
    horiz = horiz.any(axis=(-1,-2)) # (Hp,Wp-1,K,K)

    # verti part

    verti = np.stack(
        [
            pixel_inst[:-1,:],
            pixel_inst[ 1:,:],
        ],
        axis=-1,
    ) # (H-1,W,2)

    verti_missing = (verti == -1).any(axis=-1) # (H-1,W)

    verti[verti == -1] = 0 # (H-1,W,2)

    verti = K*verti[:,:,0] + verti[:,:,1] # (H-1,W)
    verti = np.eye(K**2)[verti].astype(bool) # (H-1,W,K**2)
    verti = verti.reshape(H-1,W,K,K)
    verti = verti & ~verti_missing[:,:,None,None] & interpatch_vt_cont[:,:,None,None]

    verti = verti[:-(P-1),:,:,:] # (H-P,W,K,K)
    verti = verti.reshape(H//P-1,P,W//P, P, K,K).transpose(
        0,2,4,5,1,3,
    ) # (Hp-1,Wp,K,K,P,P)
    verti = verti.any(axis=(-1,-2)) # (Hp-1,Wp,K,K)

    assert (num_inst != -1).all(), "One patch has ended up with no component"

    return topk_anchors, topk_anchor_e_depth, num_inst, pixel_inst, pixel_shift, horiz, verti

if __name__ == "__main__":

    from data_processing.config import standardize_paths, hypersim_name

    sample_paths = [
        standardize_paths / hypersim_name / "train/files/00/00/00/00/00.npz",
        standardize_paths / hypersim_name / "train/files/00/00/01/08/01.npz",
        standardize_paths / hypersim_name / "train/files/00/00/02/07/08.npz",
    ]
    idx = 0
    sample = np.load(sample_paths[idx])
    K = 3
    img, ray_dir, e_depth = (
        sample["img"],
        sample["ray_dir"],
        sample["dist"]
    )
    (
        topk_anchors, 
        topk_anchor_e_depth, 
        num_inst, 
        pixel_inst, 
        pixel_shift,
        horiz,
        verti,
    ) = get_patch_inst_labels(
        ray_dir, e_depth, K,
    )

    # patch instance graph visualization

    import polyscope as ps

    H,W = pixel_inst.shape
    Hp, Wp = topk_anchors.shape[:2]

    # horiz part

    # edge_left = topk_anchors[:,:-1].reshape(Hp,Wp-1,3,1,2).expand(

    # horiz_edges = np.stack(
    #     [
    #         topk_anchors[:,:-1],
    #         topk_anchors[:, 1:],
    #     ],
    #     axis=-2,
    # ) # (Hp,Wp,K,2,2)

    # horiz_valid = ~((horiz_edges == -1).any(axis=(-2,-1)))

    # horiz_edges= horiz_edges[:,:,:,0]*W + horiz_edges[:,:,:,1]

    # horiz_edges = horiz_edges[horiz_valid]

    point_map = e_depth[:,:,None]*ray_dir

    anchor_indices = topk_anchors[..., 0] * W + topk_anchors[..., 1]  # (Hp, Wp, K)

    # Horizontal edges
    i_idx, j_idx, k1_idx, k2_idx = np.where(horiz)
    left_flat = anchor_indices[i_idx, j_idx, k1_idx]
    right_flat = anchor_indices[i_idx, j_idx + 1, k2_idx]  # j+1 = right patch
    horiz_edges = np.stack([left_flat, right_flat], axis=-1)

    # Vertical edges
    i_idx, j_idx, k1_idx, k2_idx = np.where(verti)
    top_flat = anchor_indices[i_idx, j_idx, k1_idx]
    bot_flat = anchor_indices[i_idx + 1, j_idx, k2_idx]  # i+1 = bottom patch
    verti_edges = np.stack([top_flat, bot_flat], axis=-1)

    # Combine
    all_edges = np.concatenate([horiz_edges, verti_edges], axis=0)

    unique_nodes = np.unique(all_edges)
    nodes = point_map.reshape(-1, 3)[unique_nodes]
    edges = np.searchsorted(unique_nodes, all_edges)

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

    ps.set_navigation_style("first_person")
    ps.set_up_dir("neg_y_up")
    ps.init()
    ps.set_ground_plane_mode("none")   # disable ground plane

    ps.register_point_cloud(
        name = "cam",
        points = np.array([[0,0,0]]),
        enabled = True,
        radius = 0.0001,
        point_render_mode = "sphere",
        transparency = 1.0,
    )

    ps.register_curve_network(
        name = "axis",
        nodes = axis_nodes,
        edges = axis_edges,
        enabled = True,
        radius = 0.00007,
    )

    ps.register_point_cloud(
        name = "pts",
        points = point_map.reshape(-1,3),
        enabled = True,
        radius = 0.0005,
        point_render_mode = "quad",
        transparency = 1.0,
    ).add_color_quantity(
        name="rgb",
        values=img.reshape(-1,3),
        enabled=True,
    )

    ps.register_point_cloud(
        name = "anchors",
        points = nodes,
        enabled = True,
        radius = 0.001,
        point_render_mode = "sphere",
        transparency = 1.0,
        color = np.array([0,1,0]),
    )

    ps.register_curve_network(
        name="graph",
        nodes=nodes,
        edges=edges,
        enabled=True,
        radius=0.0001,
        color = np.array([0.5,0.1,0.5])
    )


    ps.show()