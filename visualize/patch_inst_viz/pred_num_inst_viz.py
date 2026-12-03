import torch
from PIL import Image, ImageDraw, ImageFont

def visualize_num_inst_pred(
    pred_num_inst : torch.Tensor,
    targ_num_inst : torch.Tensor,
    img           : torch.Tensor,
    P             : int,
    iou           : float,
) -> Image :
    """
    Inputs : 
        pred_num_inst : (Hn/P,Wn/P) integer in {0,1,...,k}
        targ_num_inst : (Hn/P,Wn/P) integer in {0,1,...,k}
        img           : (Hn,Wn,3) rgb image in [0,1]³
    Visualization with correct patch prediction in green
    and incorrect in red. For incorrect patches, displays small white
    text "t/p" inside each patch. Adds a legend explaining colors and
    text convention.
    """

    correct = (pred_num_inst == targ_num_inst)

    correct_full = correct.repeat_interleave(P, dim=0)\
                          .repeat_interleave(P, dim=1)

    green = torch.tensor([0., 1., 0.], dtype=img.dtype)
    red   = torch.tensor([1., 0., 0.], dtype=img.dtype)

    overlay = torch.where(correct_full[..., None], green, red)

    alpha = 0.4
    out = (1 - alpha) * img + alpha * overlay
    out = (out.clamp(0, 1) * 255).byte().numpy()

    pil_img = Image.fromarray(out)
    draw = ImageDraw.Draw(pil_img)

    try :
        font_small = ImageFont.truetype("DejaVuSans.ttf", size=max(6, P // 6))
        font_legend = ImageFont.truetype("DejaVuSans.ttf", size=12)
    except :
        font_small  = ImageFont.load_default()
        font_legend = ImageFont.load_default()

    Hc, Wc = pred_num_inst.shape

    # --- per-patch text (incorrect only) ---
    for i in range(Hc) :
        for j in range(Wc) :

            if pred_num_inst[i,j] == targ_num_inst[i,j] :
                continue

            text = f"{int(targ_num_inst[i,j])}/{int(pred_num_inst[i,j])}"

            bbox = draw.textbbox((0, 0), text, font=font_small)
            tw   = bbox[2] - bbox[0]
            th   = bbox[3] - bbox[1]

            if tw > P or th > P :
                continue

            x0 = j * P
            y0 = i * P
            x  = x0 + (P - tw) // 2
            y  = y0 + (P - th) // 2

            draw.text((x + 1, y + 1), text, fill=(0, 0, 0), font=font_small)
            draw.text((x, y),         text, fill=(255, 255, 255), font=font_small)

    # --- legend ---
    legend_text = "green: correct | red: incorrect | t/p: target/pred"

    bbox = draw.textbbox((0,0), legend_text, font=font_legend)
    tw   = bbox[2] - bbox[0]
    th   = bbox[3] - bbox[1]

    pad = 4
    x = pad
    y = pad

    # background box for readability
    draw.rectangle(
        [x - pad, y - pad, x + tw + pad, y + th + pad],
        fill=(0, 0, 0)
    )

    draw.text((x, y), legend_text, fill=(255,255,255), font=font_legend)


    # --- IoU display in top-right corner ---:
    iou_text = f"Macro IoU: {iou:.2f}"
    bbox = draw.textbbox((0,0), iou_text, font=font_legend)
    tw_iou = bbox[2] - bbox[0]
    th_iou = bbox[3] - bbox[1]
    x_iou = Wc * P - tw_iou - pad
    y_iou = pad
    draw.rectangle([x_iou - pad, y_iou - pad, x_iou + tw_iou + pad, y_iou + th_iou + pad], fill=(0,0,0))
    draw.text((x_iou, y_iou), iou_text, fill=(255,255,255), font=font_legend)

    return pil_img