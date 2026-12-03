import torch

def accumulate(metrics_sum, batch_metrics):
    for k, v in batch_metrics.items():
        v = v["value"].detach()

        if k not in metrics_sum:
            metrics_sum[k] = torch.zeros(
                (),
                device=v.device,
                dtype=v.dtype,
            )

        metrics_sum[k] += v.sum()