# ours_standalone_network_head.py

import fast_simplification
import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional

class PaINHead(nn.Module):
    def __init__(
            self, 
            Hn : int, 
            Wn : int, 
            P  : int, 
            D  : int, 
            K  : int,
            min_e_depth: float,
            max_e_depth: float,
    ):
        super().__init__()
        assert Hn % P == 0 and Wn % P == 0
        self.Hn = Hn
        self.Wn = Wn
        self.P = P
        self.D = D
        self.K = K

        self.min_pred = min_e_depth
        self.max_pred = max_e_depth
        self.pred_range = max_e_depth - min_e_depth

        self.grid_H = self.Hn//self.P
        self.grid_W = self.Wn//self.P

        self.e_depth_head = nn.Sequential(
            nn.Conv2d(D, 4*D, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(4*D, K, kernel_size=1),
        )

        self.num_inst_head = nn.Sequential(
            nn.Conv2d(D, 4*D, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(4*D, K, kernel_size=1),
        )

        self.horiz_connect_head = nn.Sequential(
            nn.Conv2d(D, 4*D, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(4*D, 2*K, kernel_size=1),
        )

        self.verti_connect_head = nn.Sequential(
            nn.Conv2d(D, 4*D, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(4*D, 2*K, kernel_size=1),
        )

        self.inst_head = nn.Sequential(
            nn.Conv2d(D, 4*D, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(4*D, K*(P**2), kernel_size=1),
        )

    def _forward_patch(self, x):

        B, _, Hp, Wp = x.shape
        K = self.K

        topk_e_depth = (
            self.min_pred 
            + 
            self.pred_range*torch.sigmoid(
                self.e_depth_head(x)
            )
        ) # (B,K,Hp,Wp)
        num_inst_logits = self.num_inst_head(x)   # (B,K,Hp,Wp)

        horiz_logits = self.horiz_connect_head(x) # (B,2K,Hp,Wp)
        verti_logits = self.verti_connect_head(x) # (B,2K,Hp,Wp)

        horiz_logits = horiz_logits.reshape(
            B,2,K,Hp,Wp
        )[:,:,:,:,:-1] # (B,2,K,Hp,Wp-1)

        verti_logits = verti_logits.reshape(
            B,2,K,Hp,Wp
        )[:,:,:,:-1,:] # (B,2,K,Hp-1,Wp)
        
        return topk_e_depth, num_inst_logits, horiz_logits, verti_logits

    def _forward_pixel(self, x):
        inst_logits = self.inst_head(x) # (B,K*(P**2),Hp,Wp)
        inst_logits = F.pixel_shuffle(
            inst_logits, 
            upscale_factor=self.P,
        ) # (B,K,Hn,Wn)

        return inst_logits
    
    def forward(self, x, return_mode):
        """
        x : (B,Np,D) 
        """
        x = x.permute(0,2,1).reshape(x.size(0), self.D, self.grid_H, self.grid_W) # (B,D,H/P,W/P)
                
        if return_mode == "patch_only":
            return self._forward_patch(x)

        elif return_mode == "all" :
            (
                topk_e_depth, 
                num_inst_logits, 
                horiz_logits, 
                verti_logits,
            ) = self._forward_patch(x)
            inst_logits = self._forward_pixel(x)
            return (
                topk_e_depth, 
                num_inst_logits, 
                horiz_logits, 
                verti_logits, 
                inst_logits,
            )
        
        elif return_mode == "pixel_only":
            return self._forward_pixel(x)

    def get_anchors_from_inst(
            self,
            inst,      
    ):
        """
            inst : (B,Hn,Wn)
        """

        P = self.P
        K = self.K
        B,Hn,Wn = inst.shape
        Hp = Hn//P
        Wp = Wn//P

        mask = inst.reshape(B,Hp,P,Wp,P).permute(
            0,1,3,2,4,
        ).flatten(-2) # (B,Hp,Wp,P²)

        mask = F.one_hot(
            mask,
            K
        ).permute(
            0,1,2,4,3,
        ).bool() # (B,Hp,Wp,K,P²)

        coords = torch.stack(
            torch.meshgrid(
                torch.arange(
                    Hn,
                    device=inst.device,
                ),
                torch.arange(
                    Wn,
                    device=inst.device,
                ),
                indexing="ij",
            ),
            dim=-1
        ).reshape(Hp,P,Wp,P,2).permute(
            0,2,4,1,3
        ).flatten(3).permute(
            0,1,3,2
        ) # (Hp,Wp,P²,2)

        coords = coords[None,:,:,None] # (1,Hp,Wp,1,P²,2)

        coords = torch.where(
            mask[...,None],
            coords,
            torch.full_like(coords, Hn*Wn)
        ) # (B,Hp,Wp,K,P²,2)

        # Build topk_anchors using the 2D median of coords
        x_coords = coords[..., 0]  # (B,Hp,Wp,K,P²)
        y_coords = coords[..., 1]  # (B,Hp,Wp,K,P²)

        valid_count = mask.sum(dim=-1)  # (B,Hp,Wp,K)

        # Sort coordinates along the P² dimension (invalid coords = Hn*Wn are at the end)
        sorted_x, _ = torch.sort(x_coords, dim=-1)
        sorted_y, _ = torch.sort(y_coords, dim=-1)

        # Median index for each (B,Hp,Wp,K): lower median
        k = torch.clamp((valid_count - 1) // 2, min=0)

        # Gather median x and y
        median_x = torch.gather(sorted_x, dim=-1, index=k.unsqueeze(-1)).squeeze(-1)
        median_y = torch.gather(sorted_y, dim=-1, index=k.unsqueeze(-1)).squeeze(-1)

        # Default to [-1,-1]  when no valid points for this (B,Hp,Wp,K)
        default_x = -1
        default_y = -1
        median_x = torch.where(valid_count > 0, median_x, default_x)
        median_y = torch.where(valid_count > 0, median_y, default_y)

        topk_anchors = torch.stack([median_x, median_y], dim=-1)  # (B,Hp,Wp,K,2)

        return topk_anchors # (B,Hp,Wp,K,2)

    def graph_interpolation(
            self, 
            horiz, 
            verti, 
            inst,
            topk_anchors,
            topk_e_depth,
    ):
        """
            horiz : (B,Hp,Wp-1,K,K)
            verti : (B,Hp-1,Wp,K,K)
            inst : (B,Hn,Wn)
            topk_e_depth : (B,K,Hp,Wp)
        """
        B,K,Hp,Wp = topk_e_depth.shape
        _,Hn,Wn   = inst.shape
        P = self.P

        topk_e_depth = topk_e_depth.permute(
            0,2,3,1
        ) # (B,Hp,Wp,K)

        ## Overall goal : obtain : 
        ##  - values v  (B,Hp,Wp,5K)    float
        ##  - diffs d   (B,Hp,Wp,P²,5k) float
        ##  - connect c (B,Hp,Wp,P²,5k) bool
        ## Then, weights w = g(diffs)*connect where g is a function
        ## e_depth = batch matrix product between v and weights : 
        ## (B,Hp,Wp,P²,5k), (B,Hp,Wp,5k,1) --> (B,Hp,Wp,P²,1)
        ## then reshape to (B,Hn,Wn)

        ## values part

        t = topk_e_depth

        v = torch.zeros(
            (B,Hp,Wp,5,K),
            device=inst.device,
            dtype=torch.float,
        ) # self, top, right, bot, left

        v[:,  :,  :,0] = t             # self gets self value
        v[:, 1:,  :,1] = t[:,:-1,  :]  # bot people get a top value
        v[:,  :,:-1,2] = t[:,  :, 1:]  # left people get a right value
        v[:,:-1,  :,3] = t[:, 1:,  :]  # top people get a bot value
        v[:,  :, 1:,4] = t[:,  :,:-1]  # right people get a left value

        v = v.reshape(
            B,Hp,Wp,5*K
        ).unsqueeze(-1) # (B,Hp,Wp,5*K,1)

        ## connect part

        c = torch.zeros(
            (B,Hp,Wp,K,4,K), # first K for self, second for other
            dtype=bool,
            device=inst.device,
        ) # top, right, bot, left

        c[:, 1:,  :,:,0,:] = verti.transpose(-1,-2) # bot people get a top connexion
        c[:,  :,:-1,:,1,:] = horiz # left people get a right connexion
        c[:,:-1,  :,:,2,:] = verti # top people get a bot connexion
        c[:,  :, 1:,:,3,:] = horiz.transpose(-1,-2) # right people get a left connexion


        patched_inst = inst.reshape(B,Hp,P,Wp,P).permute(
            0,1,3,2,4,
        ).flatten(-2) # (B,Hp,Wp,P²)

        c = torch.concatenate(
            [
                F.one_hot(
                    patched_inst,
                    K
                ).unsqueeze(-2).bool(), # (B,Hp,Wp,P²,1,K)
                torch.gather(
                    c,
                    dim=3,
                    index=patched_inst[
                        ..., None, None,
                    ].expand(-1, -1, -1, -1, 4, K),
                ),                      # (B,Hp,Wp,P²,4,K)
            ],
            dim=-2,
        ).flatten(-2) # (B,Hp,Wp,P²,5K)


        ## diff part

        a = topk_anchors # (B,Hp,Wp,K,2)

        verts = torch.stack(
            torch.meshgrid(
                torch.arange(Hn,device=inst.device),
                torch.arange(Wn,device=inst.device),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(Hp,P,Wp,P,2).permute(
            0,2,1,3,4
        ).unsqueeze(0).expand(B,Hp,Wp,P,P,2).reshape(
            B,Hp,Wp,P**2,2
        ).float()

        a_new = torch.empty(
            (B,Hp,Wp,5,K,2),
            dtype=torch.long,
            device=inst.device,
        ) # self, top, right, bot, left

        a_new[:,  :,  :,0] = a            #  self gets self
        a_new[:, 1:,  :,1] = a[:,:-1,  :] #   bot gets top
        a_new[:,  :,:-1,2] = a[:,  :, 1:] #  left gets right
        a_new[:,:-1,  :,3] = a[:, 1:,  :] #   top gets bot
        a_new[:,  :, 1:,4] = a[:,  :,:-1] # right gets left

        a_new = a_new.reshape(B,Hp,Wp,5*K,2).float()

        d = torch.cdist(
            a_new, verts, p=2
        ).transpose(-2,-1) # (B,Hp,Wp,P²,5K)

        ## Final formula

        w = torch.where(
            c,
            1.0 / d.clamp_min(1e-3).pow(2.0),
            torch.zeros_like(d),
        )

        den = w.sum(dim=-1, keepdim=True)
        w = w / den

        e_depth = torch.einsum(
            "bhwpq,bhwqk->bhwpk",
            w,
            v,
        ).squeeze(-1).reshape(B,Hp,Wp,P,P).permute(
            0,1,3,2,4
        ).reshape(B,Hn,Wn)

        return e_depth # (B,Hn,Wn)

    def get_topk_e_depth_from_query_e_depth(
            self,
            inst,
            query_e_depth,
    ):
        """
        inst          : (B,Hn,Wn)
        query_e_depth : (B,Hn,Wn) euclidean depth
        """
        topk_anchors = self.get_anchors_from_inst(
            inst
        ) # (B,Hp,Wp,K,2)
        valid = (topk_anchors != -1).any(dim=-1)

        # Extract coordinates from anchors
        y_coords = topk_anchors[..., 0]  # (B,Hp,Wp,K)
        x_coords = topk_anchors[..., 1]  # (B,Hp,Wp,K)

        # Replace -1 with 0 for safe indexing (will be masked out later)
        y_coords = torch.where(y_coords == -1, 0, y_coords).long()
        x_coords = torch.where(x_coords == -1, 0, x_coords).long()

        # Create batch indices
        batch_idx = torch.arange(inst.shape[0], device=inst.device).view(-1,1,1,1)

        # Sample depth values from query_e_depth
        topk_e_depth = query_e_depth[batch_idx, y_coords, x_coords]  # (B,Hp,Wp,K)

        # Replacing invalid by -1 to make eventual bugs non silent
        topk_e_depth = torch.where(valid, topk_e_depth, -1)

        return topk_e_depth.permute(0,3,1,2) # (B,K,Hp,Wp)
    
    @torch.no_grad()
    def infer_e_depth(
        self, 
        features,
        rays,
        return_intermediary_preds : bool,
        query_e_depth : Optional[torch.Tensor]=None,
    ):

        (
            topk_e_depth_orig,
            num_inst_logits,
            horiz_logits,
            verti_logits,
            inst_logits,
        ) = self(features, return_mode="all")
        
        num_inst = torch.argmax(num_inst_logits, dim=1) # (B,Hp,Wp)
        active = torch.ones(
            size   = inst_logits.shape,
            dtype  = torch.bool,
            device = inst_logits.device
        )
        num_inst_new = num_inst.repeat_interleave(
            self.P, 
            dim=1,
        ).repeat_interleave(self.P, dim=2) # (B,Hn,Wn)
        # 0 means 0 is active, 1 means 0 and 1 are active, etc.

        for i in range(1,self.K):
            # Instance 0 remains always active by assumption
            active[:,i] = (num_inst_new >= i) 

        inst_logits[~active] = -torch.inf
        
        inst = torch.argmax(inst_logits, dim=1) # (B,Hn,Wn)

        if query_e_depth != None:
            topk_e_depth_orig = self.get_topk_e_depth_from_query_e_depth(
                inst,
                query_e_depth,
            )

        topk_e_depth = topk_e_depth_orig.repeat_interleave(
            self.P, dim=2
        ).repeat_interleave(self.P, dim=3) # (B,K,Hn,Wn)

        B,K,H,W = topk_e_depth.shape
        P = self.P
        pred_pixel_inst = inst.reshape(
            B,H//P,P,W//P,P
        ).permute(0,1,3,2,4)

        topk_e_depth_new = topk_e_depth.reshape(
            B,K,H//P,P,W//P,P,
        ).permute(0,1,2,4,3,5)[:,:,:,:,0,0] # (B,K,Hp,Wp)

        # Connect argmins
        horiz_connect = torch.argmax(
            horiz_logits,
            dim=1,
        ).permute(
            0,2,3,1,
        ).bool() # (B,K,Hp,Wp-1,K)

        verti_connect = torch.argmax(
            verti_logits,
            dim=1,
        ).permute(
            0,2,3,1,
        ).bool() # (B,K,Hp-1,Wp,K)

        #### Horiz part

        left  = pred_pixel_inst[:,:,:-1,:,-1]
        right = pred_pixel_inst[:,:, 1:,:, 0]

        border_neighbors = F.one_hot(
            (left*K + right),
            K**2,
        ).any(dim=-2).reshape(B,H//P,W//P-1,K,K)


        left_depth  = topk_e_depth_new[:,:,:,:-1].permute(0,2,3,1)
        right_depth = topk_e_depth_new[:,:,:, 1:].permute(0,2,3,1)

        diffs = torch.abs(
            left_depth[..., :, None] -
            right_depth[..., None, :]
        )

        diffs = diffs.masked_fill(
            ~border_neighbors,
            torch.inf,
        )

        left_argmin = F.one_hot(
            torch.argmin(
                diffs,
                dim=3,
            ),
            K,
        ).bool().transpose(-1, -2)   # <-- realign to (K_left, K_right)

        right_argmin = F.one_hot(
            torch.argmin(
                diffs,
                dim=4
            ),
            K,
        ).bool()

        horiz = left_argmin & right_argmin & horiz_connect[...,None]
        horiz &= border_neighbors

        #### Verti part

        top = pred_pixel_inst[:,:-1,:,-1,:]
        bot = pred_pixel_inst[:, 1:,:, 0,:]

        border_neighbors = F.one_hot(
            (top*K + bot),
            K**2,
        ).any(dim=-2).reshape(B,H//P - 1,W//P,K,K)

        top_depth = topk_e_depth_new[:,:,:-1,:].permute(0,2,3,1)
        bot_depth = topk_e_depth_new[:,:, 1:,:].permute(0,2,3,1)

        diffs = torch.cdist(
            top_depth.unsqueeze(-1), 
            bot_depth.unsqueeze(-1),
            p=1.0,
        )

        diffs[~border_neighbors] = torch.inf

        top_argmin = F.one_hot(
            torch.argmin(
                diffs,
                dim=3,
            ),
            K,
        ).bool().transpose(-1, -2)   # <-- realign to (K_left, K_right)

        bot_argmin = F.one_hot(
            torch.argmin(
                diffs,
                dim=4
            ),
            K,
        ).bool()

        verti = top_argmin & bot_argmin & verti_connect[...,None]
        verti &= border_neighbors


        topk_anchors = self.get_anchors_from_inst(
            inst
        ) # (B,Hp,Wp,K,2)


        # disproportionate edges removal start -------------------
        if True: # DEBUG TODO remove

            # retrieve (B,Hp,Wp,K,3) 3D anchors
            topk_anchors_3D = rays.permute(
                0,2,3,1
            )[
                torch.arange(
                    B,device=rays.device
                )[:,None,None,None],
                topk_anchors[...,0], 
                topk_anchors[...,1]
            ] * topk_e_depth_orig.permute(0,2,3,1)[...,None]

            B,Hp,Wp,K,_ = topk_anchors_3D.shape

            horiz_pts = - torch.ones(
                (B,Hp,Wp-1,K,K,2,3),
                dtype=torch.float,
                device=rays.device,
            )

            horiz_left_pts = - torch.ones(
                (B,Hp,Wp-1,K,K,K,2,3), # first K,K for self, last K for left edge
                dtype=torch.float,
                device=rays.device,
            )

            horiz_right_pts = - torch.ones(
                (B,Hp,Wp-1,K,K,K,2,3), # first K,K for self, last K for right edge
                dtype=torch.float,
                device=rays.device,
            )

            verti_pts = - torch.ones(
                (B,Hp-1,Wp,K,K,2,3),
                dtype=torch.float,
                device=rays.device,
            )

            verti_top_pts = - torch.ones(
                (B,Hp-1,Wp,K,K,K,2,3), # first K,K for self, last K for top edge
                dtype=torch.float,
                device=rays.device,
            )

            verti_bot_pts = - torch.ones(
                (B,Hp-1,Wp,K,K,K,2,3), # first K,K for self, last K for bot edge
                dtype=torch.float,
                device=rays.device,
            )

            horiz_pts[:,:,:,:,:,0,:] = topk_anchors_3D[:,:,:-1,   :,None,:]
            horiz_pts[:,:,:,:,:,1,:] = topk_anchors_3D[:,:, 1:,None,   :,:]

            verti_pts[:,:,:,:,:,0,:] = topk_anchors_3D[:,:-1,:,   :,None,:]
            verti_pts[:,:,:,:,:,1,:] = topk_anchors_3D[:, 1:,:,None,   :,:]

            for i in range(K):
                for j in range(K):
                    horiz_left_pts  [:,:,1:,i,j,:] = horiz_pts[:,:,:-1,:,i]
                    horiz_right_pts[:,:,:-1,i,j,:] = horiz_pts[:,:, 1:,j,:]

                    verti_top_pts[:, 1:,:,i,j,:] = verti_pts[:,:-1,:,:,i]
                    verti_bot_pts[:,:-1,:,i,j,:] = verti_pts[:, 1:,:,j,:]

            horiz_vect       =       horiz_pts[:,:,:,:,:,1]   -         horiz_pts[:,:,:,:,:,0] # (B,Hp,Wp-1,K,K,3)
            horiz_left_vect  =  horiz_left_pts[:,:,:,:,:,:,1] -  horiz_left_pts[:,:,:,:,:,:,0] # (B,Hp,Wp-1,K,K,K,3)
            horiz_right_vect = horiz_right_pts[:,:,:,:,:,:,1] - horiz_right_pts[:,:,:,:,:,:,0] # (B,Hp,Wp-1,K,K,K,3)

            verti_vect     =     verti_pts[:,:,:,:,:,1]   -       verti_pts[:,:,:,:,:,0] # (B,Hp-1,Wp,K,K,3)
            verti_top_vect = verti_top_pts[:,:,:,:,:,:,1] - verti_top_pts[:,:,:,:,:,:,0] # (B,Hp-1,Wp,K,K,K,3)
            verti_bot_vect = verti_bot_pts[:,:,:,:,:,:,1] - verti_bot_pts[:,:,:,:,:,:,0] # (B,Hp-1,Wp,K,K,K,3)

            horiz_size        = torch.linalg.norm(horiz_vect,       dim=-1) # (B,Hp,Wp-1,K,K) 
            horiz_left_size   = torch.linalg.norm(horiz_left_vect,  dim=-1) # (B,Hp,Wp-1,K,K,K)
            horiz_right_size  = torch.linalg.norm(horiz_right_vect, dim=-1) # (B,Hp,Wp-1,K,K,K)

            verti_size     = torch.linalg.norm(verti_vect,     dim=-1) # (B,Hp-1,Wp,K,K)
            verti_top_size = torch.linalg.norm(verti_top_vect, dim=-1) # (B,Hp-1,Wp,K,K,K)
            verti_bot_size = torch.linalg.norm(verti_bot_vect, dim=-1) # (B,Hp-1,Wp,K,K,K)

            hz_neighbors = torch.stack(
                [
                    horiz_left_size,
                    horiz_right_size,
                ],
                dim=-1,
            ) # (B,Hp,Wp-1,K,K,K,2)

            hz_neighbors = hz_neighbors.flatten(-2) # (B,Hp,Wp-1,K,K,2K)

            vt_neighbors = torch.stack(
                [
                    verti_top_size,
                    verti_bot_size,
                ],
                dim=-1,
            ) # (B,Hp-1,Wp,K,K,K,2)

            vt_neighbors = vt_neighbors.flatten(-2) # (B,Hp-1,Wp,K,K,2K)

            eps=1e-3
            hz_nb_pseudomin = torch.min(
                torch.where(hz_neighbors > eps, hz_neighbors, torch.inf),
                dim=-1
            ).values # (B,Hp,Wp-1,K,K)

            vt_nb_pseudomin = torch.min(
                torch.where(vt_neighbors > eps, vt_neighbors, torch.inf),
                dim=-1
            ).values # (B,Hp-1,Wp,K,K)

            disprop_factor = 6.0
            max_conti_size = 1.0

            horiz_disprop = (
                (horiz_size >= hz_nb_pseudomin*disprop_factor) |
                (horiz_size > max_conti_size)
            ) # (B,Hp,Wp-1,K,K)

            verti_disprop = (
                (verti_size >= vt_nb_pseudomin*disprop_factor) |
                (verti_size > max_conti_size)
            ) # (B,Hp-1,Wp,K,K)

            horiz &= ~horiz_disprop
            verti &= ~verti_disprop

        # disproportionate edges removal end ----------------------

        # First, interpolate pixels with their neighbor anchors
        e_depth = self.graph_interpolation(
            horiz, 
            verti, 
            inst,
            topk_anchors,
            topk_e_depth_orig,
        )

        # Second, add adaptive smoothing
        # strong smoothing far from predicted discontinuities,
        # weak smoothing near predicted discontinuities.
        # ---------------------------------------------------------

        # horiz pixel part

        patch_flat_id = torch.arange(
            H//P * W//P,
            device = pred_pixel_inst.device,
        ).reshape(H//P,W//P)

        pred_pixel_inst_global = pred_pixel_inst + K*patch_flat_id[None,:,:,None,None]

        pred_pixel_inst_global = pred_pixel_inst_global.permute(
            0,1,3,2,4,
        ).reshape(B,H,W)

        global_left  = pred_pixel_inst_global[:,:,:-1]
        global_right = pred_pixel_inst_global[:,:, 1:]

        horiz_pix = (global_left == global_right)


        ## slow loop -----------------------------
        
        # for b in range(B):
        #     for i in range(H//P):
        #         for j in range(W//P - 1):
        #             left  = pred_pixel_inst[b,i,  j,:,-1]
        #             right = pred_pixel_inst[b,i,j+1,:,0]

        #             couples = torch.stack(
        #                 [left,right],
        #                 dim=-1
        #             )

        #             valid_couples = horiz[b,i,j].nonzero()

        #             pix_rel_j = (P-1) + j*P

        #             for p, couple in enumerate(couples):
        #                 pix_rel_i = p + i*P
        #                 if couple in valid_couples:
        #                     horiz_pix[b,pix_rel_i,pix_rel_j] = True

        ## -----------------------------

        ## Equivalent code with advanced indexing -----------------------------

        left  = pred_pixel_inst[:,:,:-1,:,-1]   # (B, H//P, W//P-1, P) — instance id per border pixel, left side
        right = pred_pixel_inst[:,:, 1:,:, 0]   # (B, H//P, W//P-1, P) — instance id per border pixel, right side

        b_idx = torch.arange(B).view(B,1,1,1).expand_as(left)
        i_idx = torch.arange(H//P).view(1,H//P,1,1).expand_as(left)
        j_idx = torch.arange(W//P-1).view(1,1,W//P-1,1).expand_as(left)

        # For each border pixel, look up whether its (left_inst, right_inst) pair is a valid match
        valid = horiz[b_idx, i_idx, j_idx, left, right]   # (B, H//P, W//P-1, P)

        # Rearrange so the P axis merges into the H axis (pix_rel_i = p + i*P)
        valid = valid.permute(0, 1, 3, 2).reshape(B, H, W//P - 1)   # (B, H, W//P-1)

        # The target columns are (P-1) + j*P for each patch-column j
        col_idx = (P - 1) + P * torch.arange(W//P - 1)

        horiz_pix[:, :, col_idx] |= valid

        # ---------------------------------------------------


        # verti pixel part

        global_top  = pred_pixel_inst_global[:,:-1,:]
        global_bot  = pred_pixel_inst_global[:, 1:,:]

        verti_pix = (global_top == global_bot)

        ## slow loop

        # for b in range(B):
        #     for i in range(H//P-1):
        #         for j in range(W//P):
        #             top = pred_pixel_inst[b,  i,j,-1,:]
        #             bot = pred_pixel_inst[b,i+1,j, 0,:]

        #             couples = torch.stack(
        #                 [top,bot],
        #                 dim=-1
        #             )

        #             valid_couples = verti[b,i,j].nonzero()

        #             pix_rel_i = (P-1) + i*P

        #             for p, couple in enumerate(couples):
        #                 pix_rel_j = p + j*P
        #                 if couple in valid_couples:
        #                     verti_pix[b,pix_rel_i,pix_rel_j] = True


        ## Equivalent code with advanced indexing

        top = pred_pixel_inst[:,:-1,:,-1,:]   # (B, H//P-1, W//P, P) — instance id per border pixel, top side
        bot = pred_pixel_inst[:, 1:,:, 0,:]   # (B, H//P-1, W//P, P) — instance id per border pixel, bottom side

        b_idx = torch.arange(B).view(B,1,1,1).expand_as(top)
        i_idx = torch.arange(H//P-1).view(1,H//P-1,1,1).expand_as(top)
        j_idx = torch.arange(W//P).view(1,1,W//P,1).expand_as(top)

        # For each border pixel, look up whether its (top_inst, bot_inst) pair is a valid match
        valid = verti[b_idx, i_idx, j_idx, top, bot]   # (B, H//P-1, W//P, P)

        # Rearrange so the P axis merges into the W axis (pix_rel_j = p + j*P)
        valid = valid.permute(0, 1, 2, 3).reshape(B, H//P-1, W)   # (B, H//P-1, W)

        # The target rows are (P-1) + i*P for each patch-row i
        row_idx = (P - 1) + P * torch.arange(H//P - 1)

        verti_pix[:, row_idx, :] |= valid
        
        ## ----------------------

        # Predicted discontinuity at each pixel.
        edge = torch.zeros_like(e_depth)

        edge[:, :, :-1] = torch.maximum(
            edge[:, :, :-1],
            (~horiz_pix).float(),
        )
        edge[:, :, 1:] = torch.maximum(
            edge[:, :, 1:],
            (~horiz_pix).float(),
        )
        edge[:, :-1, :] = torch.maximum(
            edge[:, :-1, :],
            (~verti_pix).float(),
        )
        edge[:, 1:, :] = torch.maximum(
            edge[:, 1:, :],
            (~verti_pix).float(),
        )

        # Wider edge influence
        kernel_size = 31

        edge_influence = F.avg_pool2d(
            edge[:, None],
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
        )[:, 0]

        # Stronger suppression of smoothing near edges
        edge_strength = 3.0
        smooth_weight = torch.exp(
            -edge_strength * edge_influence
        )

        instance_smooth_steps = 100

        for _ in range(instance_smooth_steps):
            s = torch.zeros_like(e_depth)
            n = torch.zeros_like(e_depth)

            s[:, :, 1:] += torch.where(
                horiz_pix, e_depth[:, :, :-1], 0
            )
            s[:, :, :-1] += torch.where(
                horiz_pix, e_depth[:, :, 1:], 0
            )
            s[:, 1:, :] += torch.where(
                verti_pix, e_depth[:, :-1, :], 0
            )
            s[:, :-1, :] += torch.where(
                verti_pix, e_depth[:, 1:, :], 0
            )

            n[:,  :, 1:] += horiz_pix
            n[:,  :,:-1] += horiz_pix
            n[:, 1:,  :] += verti_pix
            n[:, :-1, :] += verti_pix

            neighbor_mean = torch.where(
                n > 0,
                s / n.clamp_min(1),
                e_depth,
            )

            # Adaptive amount of smoothing.
            e_depth = (
                (1.0 - smooth_weight) * e_depth
                + smooth_weight * neighbor_mean
            )

        # --------------------------------------------------

        if return_intermediary_preds:
            return (
                e_depth, 
                topk_e_depth, 
                num_inst, 
                horiz, 
                verti, 
                inst,
                horiz_pix,
                verti_pix
            )
        else:
            return e_depth

    def resize_to_data_resolution(self, e_depth, Hd, Wd):
        return F.interpolate(
            e_depth[:,None,:,:], 
            size=(Hd, Wd), 
            mode='nearest', 
        ).squeeze(1)

    @torch.no_grad()
    def infer_point_map(self, features, ray_dir, return_preds=False):
        if return_preds:
            (
                e_depth, 
                topk_e_depth, 
                num_inst, 
                horiz, 
                verti, 
                inst,
                horiz_pix,
                verti_pix,
            ) = self.infer_e_depth(
                features,
                ray_dir,
                return_intermediary_preds=True,
            )
        else:
            e_depth = self.infer_e_depth(
                features,
                ray_dir,
                return_intermediary_preds=False,
            )    # (B,Hn,Wn)

        point_map = (
            e_depth[:,None,:,:] * ray_dir
        ).permute(
            0,2,3,1
        )
        
        if return_preds:
            return point_map, e_depth, topk_e_depth, num_inst, horiz, verti, inst
        else:
            return point_map

    @torch.no_grad()
    def infer_point_map_and_mesh(
        self,
        features,
        ray_dir,
        return_preds=False,
    ):
        (
            e_depth,
            topk_e_depth,
            num_inst,
            horiz,
            verti,
            inst,
            horiz_pix,
            verti_pix,
        ) = self.infer_e_depth(
            features,
            ray_dir,
            return_intermediary_preds=True,
        )

        point_map = (
            e_depth[:,None,:,:] * ray_dir
        ).permute(
            0,2,3,1
        )

        verts, faces = self.infer_mesh(
            horiz,
            verti,
            inst,
            point_map,
        )

        if return_preds:
            return (
                point_map,
                verts,
                faces,
                e_depth,
                topk_e_depth,
                num_inst,
                horiz,
                verti,
                inst,
                horiz_pix,
                verti_pix,
            )
        else:
            return point_map, verts, faces

    @torch.no_grad()
    def infer_graph(
        self,
        horiz,
        verti,
        inst,
        pmap,
    ):

        P = self.P
        K = self.K
        B,Hn,Wn = inst.shape
        Hp = Hn//P
        Wp = Wn//P

        # Canonical anchors: (B,Hp,Wp,K,2)
        # [..., 0] = row
        # [..., 1] = col
        topk_anchors = self.get_anchors_from_inst(inst)

        # Convert (row, col) -> flattened pixel index.
        # Empty instances use (-1, -1), so preserve that as -1.
        anchor_rows = topk_anchors[..., 0]
        anchor_cols = topk_anchors[..., 1]

        anchors_1d = torch.where(
            anchor_rows >= 0,
            anchor_rows * Wn + anchor_cols,
            torch.full_like(anchor_rows, -1),
        ) # (B,Hp,Wp,K)

        # Horiz edges

        horiz_edges = torch.empty(
            (B,Hp,Wp-1,K,K,2),
            dtype = torch.long,
            device=inst.device,
        )

        horiz_edges[:,:,:,:,:,0] = anchors_1d[:,:,:-1,:,None]
        horiz_edges[:,:,:,:,:,1] = anchors_1d[:,:, 1:,None,:]

        # Verti edges

        verti_edges = torch.empty(
            (B,Hp-1,Wp,K,K,2),
            dtype = torch.long,
            device=inst.device,
        )

        verti_edges[:,:,:,:,:,0] = anchors_1d[:,:-1,:,:,None]
        verti_edges[:,:,:,:,:,1] = anchors_1d[:, 1:,:,None,:]

        pmap_flat = pmap.reshape(
            B,
            Hn * Wn,
            3,
        )

        graph_nodes = []
        graph_edges = []

        for b in range(B):
            edges_b = torch.cat(
                [
                    horiz_edges[b][horiz[b]],
                    verti_edges[b][verti[b]],
                ],
                dim=0,
            )

            node_idx, edges_b = torch.unique(
                edges_b.reshape(-1),
                sorted=True,
                return_inverse=True,
            )

            graph_nodes.append(
                pmap_flat[b, node_idx]
            )

            graph_edges.append(
                edges_b.reshape(-1, 2)
            )

        return graph_nodes, graph_edges

    @torch.no_grad()
    def infer_mesh(self, horiz, verti, inst, pmap):
        """
        horiz : (B,Hp,Wp-1,K,K)
        verti : (B,Hp-1,Wp,K,K)
        inst  : (B,Hn,Wn)
        pmap  : (B,Hn,Wn,3)
        """
        B,Hp,Wpm1,K,_ = horiz.shape
        _,Hpm1,Wp,_,_ = verti.shape
        _,Hn,Wn = inst.shape

        P = Hn // Hp

        hz_px_edge = (
            inst[:,:,:-1]
            == inst[:,:,1:]
        ) # (B,Hn,Wn-1)

        hz_boundary_cols = (
            torch.arange(
                P - 1,
                Wn - 1,
                P,
                device=inst.device,
            )
        )

        for wp, col in enumerate(hz_boundary_cols):
            k_left = inst[:,:,col]
            k_right = inst[:,:,col + 1]

            hp = (
                torch.arange(
                    Hn,
                    device=inst.device,
                )
                // P
            )

            b = torch.arange(
                B,
                device=inst.device,
            )[:,None]

            hz_px_edge[:,:,col] = horiz[
                b,
                hp[None,:],
                wp,
                k_left,
                k_right,
            ]

        vt_px_edge = (
            inst[:,:-1,:]
            == inst[:,1:,:]
        ) # (B,Hn-1,Wn)

        vt_boundary_rows = (
            torch.arange(
                P - 1,
                Hn - 1,
                P,
                device=inst.device,
            )
        )

        for hp, row in enumerate(vt_boundary_rows):
            k_top = inst[:,row,:]
            k_bottom = inst[:,row + 1,:]

            wp = (
                torch.arange(
                    Wn,
                    device=inst.device,
                )
                // P
            )

            b = torch.arange(
                B,
                device=inst.device,
            )[:,None]

            vt_px_edge[:,row,:] = verti[
                b,
                hp,
                wp[None,:],
                k_top,
                k_bottom,
            ]

        vertex_idx = torch.arange(
            Hn * Wn,
            device=inst.device,
        ).reshape(Hn, Wn)

        # top-left triangle:
        #
        # v0 ---- v1
        # |
        # |
        # v2
        face_tl = (
            hz_px_edge[:,:-1,:]
            & vt_px_edge[:,:,:-1]
        ) # (B,Hn-1,Wn-1)

        # bottom-right triangle:
        #
        #         v1
        #         |
        #         |
        # v2 ---- v3
        face_br = (
            vt_px_edge[:,:,1:]
            & hz_px_edge[:,1:,:]
        ) # (B,Hn-1,Wn-1)

        v0 = vertex_idx[:-1,:-1]
        v1 = vertex_idx[:-1,1:]
        v2 = vertex_idx[1:,:-1]
        v3 = vertex_idx[1:,1:]

        faces_tl = torch.stack(
            [
                v0.expand(B,-1,-1),
                v1.expand(B,-1,-1),
                v2.expand(B,-1,-1),
            ],
            dim=-1,
        )

        faces_br = torch.stack(
            [
                v1.expand(B,-1,-1),
                v3.expand(B,-1,-1),
                v2.expand(B,-1,-1),
            ],
            dim=-1,
        )

        verts = []
        faces = []

        pmap_flat = pmap.reshape(B, -1, 3)

        for b in range(B):
            faces_b = torch.cat(
                [
                    faces_tl[b][face_tl[b]],
                    faces_br[b][face_br[b]],
                ],
                dim=0,
            )

            vert_idx, faces_b = torch.unique(
                faces_b.reshape(-1),
                sorted=True,
                return_inverse=True,
            )

            verts_b = pmap_flat[b, vert_idx]
            faces_b = faces_b.reshape(-1, 3)

            verts_np, faces_np = fast_simplification.simplify(
                verts_b.detach().cpu().numpy(),
                faces_b.detach().cpu().numpy(),
                target_reduction=0.95,
            )

            verts_b = torch.as_tensor(
                verts_np,
                device=pmap.device,
                dtype=pmap.dtype,
            )

            faces_b = torch.as_tensor(
                faces_np,
                device=pmap.device,
                dtype=torch.long,
            )

            verts.append(verts_b)
            faces.append(faces_b)

        return verts, faces

# smoke test
if __name__ == "__main__":

    import torch
    from network.dinov3 import DinoV3
    from external_repos.repo_paths import DINOV3_ROOT

    repo_dir = str(DINOV3_ROOT)
    ckpt_path = "checkpoints/dinov3_vitl16.pth"
    device = "cuda:0"

    dino = DinoV3(repo_dir, ckpt_path)
    dino = dino.to(device).eval()

    B = 2
    C = 3
    Hn = 768
    Wn = 1024
    P = 16
    D = 1024
    K = 3
    min_e_depth = 0.1
    max_e_depth = 25.0

    min_depth = 0.01
    max_depth = 25.0

    Hp = Hn//P
    Wp = Wn//P

    head = PaINHead(
        Hn, 
        Wn, 
        P, 
        D, 
        K,
        min_e_depth,
        max_e_depth,
    )

    head = head.to(device).train()

    img = torch.randn(
        B,C,Hn,Wn,
        device=device
    )

    rays = torch.randn(
        (B,3,Hn,Wn),
        device=device
    )

    rays = rays / torch.linalg.norm(rays, dim=1, keepdims=True)

    with torch.no_grad():
        x = dino(img)

    
    (
        topk_e_depth, 
        num_inst_logits, 
        horiz_logits, 
        verti_logits,        
    )  = head(
        x, return_mode="patch_only",
    )
    assert    topk_e_depth.shape == (B,K,Hp,Wp)
    assert num_inst_logits.shape == (B,K,Hp,Wp)
    assert    horiz_logits.shape == (B,2,K,Hp,Wp-1)
    assert    verti_logits.shape == (B,2,K,Hp-1,Wp)
    assert    topk_e_depth.isfinite().all()
    assert num_inst_logits.isfinite().all()
    assert    horiz_logits.isfinite().all()
    assert    verti_logits.isfinite().all()

    (
        topk_e_depth, 
        num_inst_logits, 
        horiz_logits, 
        verti_logits, 
        inst_logits,        
    ) = head(
        x, return_mode="all",
    )
    assert    topk_e_depth.shape == (B,K,Hp,Wp)
    assert num_inst_logits.shape == (B,K,Hp,Wp)
    assert    horiz_logits.shape == (B,2,K,Hp,Wp-1)
    assert    verti_logits.shape == (B,2,K,Hp-1,Wp)
    assert     inst_logits.shape == (B,K,Hn,Wn)
    assert    topk_e_depth.isfinite().all()
    assert num_inst_logits.isfinite().all()
    assert    horiz_logits.isfinite().all()
    assert    verti_logits.isfinite().all()
    assert     inst_logits.isfinite().all()

    inst_logits = head(
        x, return_mode="pixel_only",
    )
    assert     inst_logits.shape == (B,K,Hn,Wn)
    assert     inst_logits.isfinite().all()

    point_map, verts, faces = head.infer_point_map_and_mesh(
        x,
        rays,
    )

    assert point_map.shape == (B,Hn,Wn,3)
    assert point_map.isfinite().all()

    assert len(verts) == B
    assert len(faces) == B

    for verts_b, faces_b in zip(verts, faces):
        assert verts_b.ndim == 2
        assert verts_b.shape[1] == 3

        assert faces_b.ndim == 2
        assert faces_b.shape[1] == 3

        assert verts_b.isfinite().all()

        if faces_b.numel() > 0:
            assert faces_b.min() >= 0
            assert faces_b.max() < verts_b.shape[0]

    (
        _, 
        _, 
        _, 
        horiz, 
        verti, 
        inst,
        horiz_pix,
        verti_pix,
    ) = head.infer_e_depth(
        x,
        rays,
        return_intermediary_preds=True,
    )

    topk_anchors = head.get_anchors_from_inst(inst)

    assert (topk_anchors >= -1).all()
    assert (topk_anchors < Hn*Wn).all()
    assert topk_anchors.isfinite().all()

    graph_nodes, graph_edges = head.infer_graph(
        horiz,
        verti,
        inst,
        point_map,
    )

    assert len(graph_nodes) == B
    assert len(graph_edges) == B

    for nodes_b, edges_b in zip(graph_nodes, graph_edges):
        assert nodes_b.ndim == 2
        assert nodes_b.shape[1] == 3
        assert nodes_b.isfinite().all()

        assert edges_b.ndim == 2
        assert edges_b.shape[1] == 2
        assert edges_b.dtype == torch.long

        if edges_b.numel() > 0:
            assert edges_b.min() >= 0
            assert edges_b.max() < nodes_b.shape[0]

    verts, faces = head.infer_mesh(
        horiz,
        verti,
        inst,
        point_map,
    )

    assert len(verts) == B
    assert len(faces) == B

    for verts_b, faces_b in zip(verts, faces):
        assert verts_b.ndim == 2
        assert verts_b.shape[1] == 3

        assert faces_b.ndim == 2
        assert faces_b.shape[1] == 3

        assert verts_b.isfinite().all()
        assert faces_b.isfinite().all()

        assert faces_b.dtype == torch.long

        if faces_b.numel() > 0:
            assert faces_b.min() >= 0
            assert faces_b.max() < verts_b.shape[0]


    img_resized = img
    rays_resized = rays

    Hd = 480
    Wd = 640

    img_orig = torch.randn(
        B,C,Hn,Wn,
        device=device
    )

    rays_orig = torch.randn(
        (B,3,Hn,Wn),
        device=device
    )

    rays_orig = rays_orig / torch.linalg.norm(rays_orig, dim=1, keepdims=True)

    features = x

    e_depth = head.infer_e_depth(
        features,
        rays_resized,
        return_intermediary_preds=False,
    )

    e_depth = head.resize_to_data_resolution(
        e_depth=e_depth,
        Hd=Hd,
        Wd=Wd,
    )

    assert e_depth.shape == (B,Hd,Wd)
    assert torch.isfinite(e_depth).all()
