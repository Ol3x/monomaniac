import polyscope as ps
import numpy as np

def viz_point_map(pmap, img, valid):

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

    ps_pmap = ps.register_point_cloud(
        name = "pts",
        points = pmap[valid],
        enabled = True,
        radius = 0.0005,
        point_render_mode = "sphere",
        transparency = 1.0,
    ).add_color_quantity(
        name="rgb",
        values=img[valid],
        enabled=True,
    )

    return ps_pmap