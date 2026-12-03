# make_table_01.py

import json
import subprocess
from pathlib import Path

from data_processing.config import (
    wmg_indoor_name,
    hammer_name,
)

benchmark_name = "boundary_metrics_synthetic_datasets"

benchmark_path = Path("out") / "benchmarks" / benchmark_name

methods = [
    ("ours_enhancer_moge2", "OursEnhancer (MoGe2)"),
    ("ours_standalone", "OursStandalone"),
    # ("ours_enhancer_depth_pro", "OursEnhancer (DepthPro)"),
    # ("ours_enhancer_dav3", "OursEnhancer (DAV3)"),
    ("mda", "MDA"),
    ("pixel-perfect-depth", "PPD"),
    ("depth-pro", "DepthPro"),
    ("moge2", "MoGe2"),
    ("dav2", "DAV2"),
    ("dav3", "DAV3"),
]

flying_pixel_methods = {
    "ours_standalone",
    # "ours_enhancer_depth_pro",
    # "ours_enhancer_dav3",
    "ours_enhancer_moge2",
    "pixel-perfect-depth",
    "mda",
}

results = {}

for method_key, _ in methods:
    results_path = benchmark_path / f"{benchmark_name}_{method_key}.json"

    with open(results_path, "r") as f:
        results[method_key] = json.load(f)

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

def get_metric_value(metric):
    if isinstance(metric, dict):
        return metric["value"]
    return metric

num_cols = 1 + len(datasets) * len(metrics)

latex = "\\footnotesize\n"
latex += "\\definecolor{rankone}{RGB}{255,239,166}\n"
latex += "\\definecolor{ranktwo}{RGB}{226,226,226}\n"
latex += "\\definecolor{rankthree}{RGB}{238,211,178}\n"
latex += "\\setlength{\\tabcolsep}{2pt}\n"
latex += "\\resizebox{\\linewidth}{!}{%\n"
latex += f"\\begin{{tabular}}{{l{'c' * (num_cols - 1)}}}\n"
latex += "\\toprule\n"

for dataset in datasets:
    dataset_name = dataset.replace("_", "\\_")
    latex += f" & \\multicolumn{{{len(metrics)}}}{{c}}{{{dataset_name}}}"
latex += " \\\\\n"

start_col = 2
for _ in datasets:
    end_col = start_col + len(metrics) - 1
    latex += f"\\cmidrule(lr){{{start_col}-{end_col}}}\n"
    start_col = end_col + 1

latex += ""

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

latex += "Method"
for _ in datasets:
    for label in metric_labels:
        latex += f" & {label}"
latex += " \\\\\n"

latex += "\\midrule\n"

ranked_values = {}

for dataset in datasets:
    ranked_values[dataset] = {}

    for metric in metrics:
        values = [
            get_metric_value(results[method_key][dataset][metric])
            for method_key, _ in methods
            if method_key in flying_pixel_methods
        ]

        higher_is_better = metric.startswith("delta_1")

        ranked_values[dataset][metric] = sorted(
            set(values),
            reverse=higher_is_better,
        )[:3]

for method_idx, (method_key, method_name) in enumerate(methods):

    if method_idx == 0:
        latex += (
            f"\\multicolumn{{{num_cols}}}{{l}}"
            "{\\textit{Methods with observed Anti-Flying-Pixels capacity}}"
            " \\\\\n"
        )

    if (
        method_idx > 0
        and method_key not in flying_pixel_methods
        and methods[method_idx - 1][0] in flying_pixel_methods
    ):
        latex += "\\midrule\n"
        latex += (
            f"\\multicolumn{{{num_cols}}}{{l}}"
            "{\\textit{General monocular depth / geometry methods with systematic flying-pixel artifacts}}"
            " \\\\\n"
        )

    latex += method_name

    for dataset in datasets:
        values = results[method_key][dataset]

        formatted_values = {}
        for metric in metrics:
            value = get_metric_value(values[metric])

            if metric.startswith("boundary_masked_"):
                formatted = f"{value:.3f}"
            else:
                formatted = f"{value * 100:.2f}"

            if method_key in flying_pixel_methods:
                ranked = ranked_values[dataset][metric]

                if value in ranked:
                    rank = ranked.index(value)

                    rank_color = [
                        "rankone",
                        "ranktwo",
                        "rankthree",
                    ][rank]

                    formatted = (
                        f"\\cellcolor{{{rank_color}}}"
                        f"{formatted}"
                    )

            formatted_values[metric] = formatted

        for metric in metrics:
            latex += f" & {formatted_values[metric]}"

    latex += " \\\\\n"

latex += "\\bottomrule\n"
latex += "\\end{tabular}%\n"
latex += "}\n"

out_path = Path("out") / "tables" / "table_01.tex"
out_path.parent.mkdir(parents=True, exist_ok=True)

with open(out_path, "w") as f:
    f.write(latex)

preview_latex = "\\documentclass{article}\n"

preview_latex += "\\usepackage[table]{xcolor}\n"
preview_latex += "\\usepackage{booktabs}\n"
preview_latex += "\\usepackage{graphicx}\n"
preview_latex += "\\usepackage[margin=1in]{geometry}\n"
preview_latex += "\\begin{document}\n"
preview_latex += "\\begin{table}[ht]\n"
preview_latex += "\\centering\n"
preview_latex += "\\input{table_01.tex}\n"
preview_latex += "\\caption{Boundary and standard depth metrics on synthetic data.}\n"
preview_latex += "\\end{table}\n"
preview_latex += "\\end{document}\n"

preview_path = Path("out") / "tables" / "preview_table_01.tex"
preview_path.parent.mkdir(parents=True, exist_ok=True)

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
