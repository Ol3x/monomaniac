# make_table_03.py

import json
import subprocess
from pathlib import Path

benchmark_name = "inference_cost"

benchmark_path = (
    Path("out")
    / "benchmarks"
    / benchmark_name
)

metric_alignment_methods = {
    "pixel-perfect-depth",
    "mda",
}

methods = [
    ("ours_standalone", "OursStandalone"),
    # ("ours_enhancer_depth_pro", "OursEnhancer (DepthPro)"),
    # ("ours_enhancer_dav3", "OursEnhancer (DAV3)"),
    ("ours_enhancer_moge2", "OursEnhancer (MoGe2)"),
    ("mda", "MDA + MoGe2 align."),
    ("pixel-perfect-depth", "PPD + MoGe2 align."),
    ("depth-pro", "DepthPro"),
    ("moge2", "MoGe2"),
    # ("dav2", "DAV2"),
    # ("dav3", "DAV3"),
]

flying_pixel_methods = {
    "ours_standalone",
    "ours_enhancer_depth_pro",
    "ours_enhancer_dav3",
    "ours_enhancer_moge2",
    "pixel-perfect-depth",
    "mda",
}

metrics = [
    "relative_depth_median_ms",
    "metric_alignment_median_ms",
    "mean_ms",
    "median_ms",
    "std_ms",
    "fps",
    "peak_vram_gb",
]

results = {}

for method_key, _ in methods:
    results_path = (
        benchmark_path
        / f"{benchmark_name}_{method_key}.json"
    )

    with open(results_path, "r") as f:
        results[method_key] = json.load(f)


num_cols = 1 + len(metrics)

latex = "\\footnotesize\n"
latex += "\\definecolor{rankone}{RGB}{255,239,166}\n"
latex += "\\definecolor{ranktwo}{RGB}{226,226,226}\n"
latex += "\\definecolor{rankthree}{RGB}{238,211,178}\n"
latex += "\\setlength{\\tabcolsep}{3pt}\n"
latex += "\\resizebox{\\linewidth}{!}{%\n"
latex += f"\\begin{{tabular}}{{l{'c' * (num_cols - 1)}}}\n"
latex += "\\toprule\n"

latex += " "
latex += " & \\multicolumn{1}{c}{Relative depth}"
latex += " & \\multicolumn{1}{c}{Metric alignment}"
latex += " & \\multicolumn{4}{c}{Total Inference Time}"
latex += " & \\multicolumn{1}{c}{Memory}"
latex += " \\\\\n"

latex += "\\cmidrule(lr){2-2}\n"
latex += "\\cmidrule(lr){3-3}\n"
latex += "\\cmidrule(lr){4-7}\n"
latex += "\\cmidrule(lr){8-8}\n"

latex += "Method"
latex += " & Median (ms)"
latex += " & Median (ms)"
latex += " & Mean (ms) $\\downarrow$"
latex += " & Median (ms) $\\downarrow$"
latex += " & Std (ms)"
latex += " & FPS $\\uparrow$"
latex += " & Peak VRAM (GB) $\\downarrow$"

latex += " \\\\\n"
latex += "\\midrule\n"

ranked_metrics = {
    "mean_ms",
    "median_ms",
    "fps",
    "peak_vram_gb",
}

ranked_values = {}

for metric in ranked_metrics:
    values = [
        results[method_key]["aggregated"][metric]
        for method_key, _ in methods
        if method_key in flying_pixel_methods
    ]

    ranked_values[metric] = sorted(
        set(values),
        reverse=(metric == "fps"),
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

    values = results[method_key]["aggregated"]

    for metric in metrics:
        value = values[metric]

        is_alignment_metric = (
            metric.startswith("relative_depth_")
            or metric.startswith("metric_alignment_")
        )

        if (
            method_key not in metric_alignment_methods
            and is_alignment_metric
        ):
            formatted = "-"

        else:
            if metric.endswith("_ms"):
                formatted = f"{value:.1f}"

            elif metric == "fps":
                formatted = f"{value:.2f}"

            elif metric == "peak_vram_gb":
                formatted = f"{value:.2f}"

            if (
                method_key in flying_pixel_methods
                and metric in ranked_metrics
            ):
                ranked = ranked_values[metric]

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

        latex += f" & {formatted}"

    latex += " \\\\\n"


latex += "\\bottomrule\n"
latex += "\\end{tabular}%\n"
latex += "}\n"


out_path = (
    Path("out")
    / "tables"
    / "table_03.tex"
)

out_path.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with open(out_path, "w") as f:
    f.write(latex)


preview_latex = "\\documentclass{article}\n"
preview_latex += "\\usepackage[table]{xcolor}\n"
preview_latex += "\\usepackage{booktabs}\n"
preview_latex += "\\usepackage{graphicx}\n"
preview_latex += "\\usepackage[margin=1in]{geometry}\n"
preview_latex += "\\begin{document}\n"
preview_latex += "\\begin{table*}[ht]\n"
preview_latex += "\\centering\n"
preview_latex += "\\input{table_03.tex}\n"
preview_latex += (
    "\\caption{Inference cost for producing a metric 3D point map, "
    "aggregated over all benchmark datasets. For methods requiring "
    "metric alignment, relative-depth inference and metric-alignment "
    "costs are reported separately, together with their total. "
    "Timing is measured with batch size 1.}\n"
)
preview_latex += "\\end{table*}\n"
preview_latex += "\\end{document}\n"


preview_path = (
    Path("out")
    / "tables"
    / "preview_table_03.tex"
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