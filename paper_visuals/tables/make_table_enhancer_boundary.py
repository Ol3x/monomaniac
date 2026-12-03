# make_table_enhancer_boundary.py

import json
import subprocess
from pathlib import Path

from data_processing.config import (
    wmg_indoor_name,
)


benchmark_name = "boundary_metrics_synthetic_datasets"

benchmark_path = (
    Path("out")
    / "benchmarks"
    / benchmark_name
)


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------

method_groups = [
    [
        ("moge2", "MoGe2"),
        ("ours_enhancer_moge2", "OursEnhancer (MoGe2)"),
    ],
    [
        ("depth-pro", "DepthPro"),
        ("ours_enhancer_depth_pro", "OursEnhancer (DepthPro)"),
    ],
    [
        ("dav3", "DAV3"),
        ("ours_enhancer_dav3", "OursEnhancer (DAV3)"),
    ],
]

methods = [
    method
    for group in method_groups
    for method in group
]


# ---------------------------------------------------------------------------
# Dataset / metrics
# ---------------------------------------------------------------------------

datasets = [
    wmg_indoor_name,
]

metrics = [
    "boundary_masked_chamfer_best_possible_geometry_l2_t0",
    "boundary_masked_t2p_best_possible_geometry_l2_t0",
    "boundary_masked_p2t_best_possible_geometry_l2_t0",
    "abs_rel_metric",
    "delta_1_metric",
    "abs_rel_scaled",
    "delta_1_scaled",
    "abs_rel_scale_shift",
    "delta_1_scale_shift",
]

metric_labels = [
    "CD $\\downarrow$",
    "T2P $\\downarrow$",
    "P2T $\\downarrow$",
    "AbsRel $\\downarrow$",
    "$\\delta_1 \\uparrow$",
    "AbsRel $\\downarrow$",
    "$\\delta_1 \\uparrow$",
    "AbsRel $\\downarrow$",
    "$\\delta_1 \\uparrow$",
]


# ---------------------------------------------------------------------------
# Load results
# ---------------------------------------------------------------------------

results = {}

for method_key, _ in methods:
    results_path = (
        benchmark_path
        / f"{benchmark_name}_{method_key}.json"
    )

    if not results_path.is_file():
        raise FileNotFoundError(results_path)

    with open(results_path, "r") as f:
        results[method_key] = json.load(f)


def get_metric_value(metric):
    if isinstance(metric, dict):
        return metric["value"]

    return metric


# ---------------------------------------------------------------------------
# Generate LaTeX
# ---------------------------------------------------------------------------

num_cols = (
    1
    + len(datasets) * len(metrics)
)

latex = "\\footnotesize\n"
latex += "\\setlength{\\tabcolsep}{4pt}\n"
latex += "\\resizebox{\\linewidth}{!}{%\n"
latex += (
    f"\\begin{{tabular}}"
    f"{{l{'c' * (num_cols - 1)}}}\n"
)

latex += "\\toprule\n"


# ---------------------------------------------------------------------------
# Dataset header
# ---------------------------------------------------------------------------

for dataset in datasets:
    dataset_name = dataset.replace(
        "_",
        "\\_",
    )

    latex += (
        f" & \\multicolumn{{{len(metrics)}}}"
        f"{{c}}{{{dataset_name}}}"
    )

latex += " \\\\\n"

start_col = 2

for _ in datasets:
    end_col = (
        start_col
        + len(metrics)
        - 1
    )

    latex += (
        f"\\cmidrule(lr)"
        f"{{{start_col}-{end_col}}}\n"
    )

    start_col = end_col + 1


# ---------------------------------------------------------------------------
# Boundary header
# ---------------------------------------------------------------------------

for _ in datasets:
    latex += " & \\multicolumn{3}{c}{Boundaries}"
    latex += " & \\multicolumn{2}{c}{Metric}"
    latex += " & \\multicolumn{2}{c}{Scaled}"
    latex += " & \\multicolumn{2}{c}{Scaled + Shifted}"

latex += " \\\\\n"

start_col = 2

for _ in datasets:
    latex += f"\\cmidrule(lr){{{start_col}-{start_col + 2}}}\n"
    latex += f"\\cmidrule(lr){{{start_col + 3}-{start_col + 4}}}\n"
    latex += f"\\cmidrule(lr){{{start_col + 5}-{start_col + 6}}}\n"
    latex += f"\\cmidrule(lr){{{start_col + 7}-{start_col + 8}}}\n"

    start_col += len(metrics)


# ---------------------------------------------------------------------------
# Metric names
# ---------------------------------------------------------------------------

latex += "Method"

for _ in datasets:
    for label in metric_labels:
        latex += f" & {label}"

latex += " \\\\\n"
latex += "\\midrule\n"


# ---------------------------------------------------------------------------
# Formatting helper
# ---------------------------------------------------------------------------

def format_method_row(
    method_key,
    method_name,
):
    row = method_name

    for dataset in datasets:
        values = results[method_key][dataset]

        for metric in metrics:
            value = get_metric_value(
                values[metric]
            )

            if metric.startswith("boundary_masked_"):
                formatted = f"{value:.3f}"
            else:
                formatted = f"{value * 100:.2f}"

            row += f" & {formatted}"

    row += " \\\\\n"

    return row


# ---------------------------------------------------------------------------
# Base regressors + corresponding enhancers
# ---------------------------------------------------------------------------

for group_idx, group in enumerate(method_groups):
    if group_idx > 0:
        latex += "\\addlinespace\n"

    for method_key, method_name in group:
        latex += format_method_row(
            method_key=method_key,
            method_name=method_name,
        )


latex += "\\bottomrule\n"
latex += "\\end{tabular}%\n"
latex += "}\n"


# ---------------------------------------------------------------------------
# Write table
# ---------------------------------------------------------------------------

out_path = (
    Path("out")
    / "tables"
    / "table_enhancer_boundary.tex"
)

out_path.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with open(out_path, "w") as f:
    f.write(latex)


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------

preview_latex = "\\documentclass{article}\n"
preview_latex += "\\usepackage{booktabs}\n"
preview_latex += "\\usepackage{graphicx}\n"
preview_latex += "\\usepackage[margin=1in]{geometry}\n"
preview_latex += "\\begin{document}\n"
preview_latex += "\\begin{table}[ht]\n"
preview_latex += "\\centering\n"
preview_latex += "\\input{table_enhancer_boundary.tex}\n"
preview_latex += (
    "\\caption{Boundary metrics for each base depth "
    "regressor and its corresponding MonoManiac enhancer.}\n"
)
preview_latex += "\\end{table}\n"
preview_latex += "\\end{document}\n"

preview_path = (
    Path("out")
    / "tables"
    / "preview_table_enhancer_boundary.tex"
)

with open(preview_path, "w") as f:
    f.write(preview_latex)


subprocess.run(
    [
        "pdflatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        preview_path.name,
    ],
    cwd=preview_path.parent,
    check=True,
)

print(latex)