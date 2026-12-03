# depth_pro_network.py

import sys
import torch
import torch.nn as nn

class DepthPro(nn.Module):
    def __init__(self, repo_dir):
        super().__init__()
        sys.path.insert(0, str(repo_dir / "src"))
        import depth_pro
        self.net, _ = depth_pro.create_model_and_transforms()
        self.net.eval()

    def process_img(self, img):
        """
        input : 
                img : (B,C,Hd,Wd) RGB in [0,1]
        returns : 
                img : (B,C,Hd,Wd) RGB in [-1,1]
        """
        return (img - 0.5)*2 


    def forward(self, img, ray_dir):
        # ray_dir : 3D unit sphere rays
        
        _,_,Hd,Wd = img.shape

        img = self.process_img(img)

        ray_planar = (
            ray_dir / ray_dir[:,:,:,2][...,None]
        )

        f = torch.abs(
            (Wd-1)/(ray_planar[:,0,-1,0] - ray_planar[:,0,0,0])
        )

        prediction = self.net.infer(
            img, 
            f_px=f[:,None,None,None], 
            interpolation_mode="nearest"
        )
        z = prediction["depth"] # (B,Hd,Wd) for B>1 else (Hd,Wd)
        if z.ndim == 2:
            z = z.unsqueeze(0) # Now always (B,Hd,Wd)

        return z

# smoke test
if __name__ == "__main__":

    from external_repos.repo_paths import DEPTH_PRO_ROOT

    repo_dir = DEPTH_PRO_ROOT
    device = "cuda:0"

    net = DepthPro(repo_dir)
    net = net.to(device)

    B = 4
    C = 3
    Hd = 768
    Wd = 1024

    img = torch.rand(B,C,Hd,Wd)

    img = img.to(device)

    ray_dir = torch.randn(
        (B,Hd,Wd,3),
        device=device
    )
    ray_dir /= ray_dir.norm(dim=-1, keepdim=True)

    z_depth = net(img, ray_dir)

    assert z_depth.shape == (B,Hd,Wd)
    assert torch.isfinite(z_depth).all()

    # Batch of size 1

    B = 1
    img = torch.rand(B,C,Hd,Wd)

    img = img.to(device)

    ray_dir = torch.randn(
        (B,Hd,Wd,3),
        device=device
    )
    ray_dir /= ray_dir.norm(dim=-1, keepdim=True)

    z_depth = net(img, ray_dir)

    assert z_depth.shape == (B,Hd,Wd)
    assert torch.isfinite(z_depth).all()

    print("Smoke test passed")