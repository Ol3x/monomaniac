def order_1(
        f,
):
    """
    args:
        f    : (B,H,W)
    returns: 
        fx   : (B,H,W-1) on horiz edge centers
        fy   : (B,H-1,W) on verti edge centers
    """

    f_l = f[  :,  :,:-1] # (B,H,W-1)
    f_r = f[  :,  :, 1:] # (B,H,W-1)
    f_t = f[  :,:-1,  :] # (B,H-1,W)
    f_b = f[  :, 1:,  :] # (B,H-1,W)

    fx = f_r - f_l   # (B,H,W-1)
    fy = f_b - f_t   # (B,H-1,W)

    return fx, fy

def order_2(
        f,
):
    """
    args:
        f    : (B,H,W)
    returns: 
        lplc : (B,H-2,W-2) on points
    """

    f_cross_l = f[  :,1:-1, :-2] # (B,H-2,W-2)
    f_cross_r = f[  :,1:-1,  2:] # (B,H-2,W-2)
    f_cross_t = f[  :, :-2,1:-1] # (B,H-2,W-2)
    f_cross_b = f[  :,  2:,1:-1] # (B,H-2,W-2)
    f_mid     = f[  :,1:-1,1:-1] # (B,H-2,W-2)

    lplc = f_cross_l + f_cross_r + f_cross_t + f_cross_b - 4*f_mid

    return lplc

def order_2_valid(valid):
    """
    args:
        valid : (B,H,W)
    returns:
        valid_lplc : (B,H-2,W-2)
    """
    valid_lplc = (
        valid[:, 1:-1, 1:-1]
        & valid[:, 1:-1, :-2]
        & valid[:, 1:-1, 2:]
        & valid[:, :-2, 1:-1]
        & valid[:, 2:, 1:-1]
    )

    return valid_lplc