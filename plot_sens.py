#!/usr/bin/env python3
# ============================================================================
# plot_sens.py - sensitivity-analysis figure (Figure-2 style) for sens.*.sh
# ============================================================================
# Reads the result files written by sens.beauty.sh / sens.sports.sh /
# sens.toys.sh, i.e. lines of the form
#
#   sens=<param>_<value> | <note> | INFO:root:Test Results: OrderedDict({...})
#
# and draws a grid of panels:
#
#   rows    = swept hyper-parameters (adapter_rank, adapter_alpha,
#             crowd weights, lr)          -> x axis of each panel
#   columns = metrics (Recall@5, NDCG@5, Recall@10, NDCG@10)
#   lines   = datasets
#
# ---------------------------------------------------------------------------
# Usage
#   python plot_sens.py                        # all 3 datasets, 4 x 4 panels
#   python plot_sens.py --out fig2.pdf         # vector output for the paper
#   python plot_sens.py --dry-run              # print the parsed table only
#   python plot_sens.py --category Beauty      # single dataset
#   python plot_sens.py --metrics recall@10 ndcg@10
#   python plot_sens.py --data-dir /path/to/SCRec
#
# Notes
#   * matplotlib is imported lazily, so --dry-run works on a host without it.
#   * x values are placed on CATEGORICAL positions (equal spacing, tick labels
#     show the real values), which is what the reference figure does - a log
#     axis would bunch the lr sweep at one end of the panel.
#   * missing (param, value, metric) entries are simply skipped, so partially
#     finished sweeps still plot.
# ============================================================================
import argparse
import ast
import glob
import os
import re
import sys

# ── What to plot ───────────────────────────────────────────────────────────
# param key -> (row label, ylabel-free display order is taken from this dict)
PARAMS = [
    ("rank",  r"$r$"),
    ("alpha", r"$\alpha$"),
    ("w",     r"$w$"),
    ("lr",    r"$\eta$"),
]

# metric key in the result line -> column title
METRICS = [
    ("recall@5",  "Recall@5"),
    ("ndcg@5",    "NDCG@5"),
    ("recall@10", "Recall@10"),
    ("ndcg@10",   "NDCG@10"),
]

# category key (filename) -> (legend label, colour, marker, linestyle)
CATEGORY_STYLE = {
    "Beauty":             ("Beauty",              "#1f77b4", "o", "-"),
    "Sports_and_Outdoors": ("Sports and Outdoors", "#ff7f0e", "s", ":"),
    "Toys_and_Games":     ("Toys and Games",      "#2ca02c", "^", (0, (4, 2, 1, 2))),
}

TAG_RE = re.compile(r"^sens=(?P<tag>[^ ]+)")


# ── Parsing (matplotlib-free, so --dry-run works anywhere) ────────────────
def parse_ordered_dict(line):
    """Extract and evaluate the ``OrderedDict({...})`` payload of a log line."""
    key = "OrderedDict("
    i = line.find(key)
    if i < 0:
        return None
    start = line.find("{", i)
    if start < 0:
        return None
    depth = 0
    for j in range(start, len(line)):
        ch = line[j]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return ast.literal_eval(line[start:j + 1])
                except (ValueError, SyntaxError):
                    return None
    return None


def parse_result_file(path):
    """-> {param: {value(float): {metric: value}}} for one dataset."""
    table = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = TAG_RE.match(line)
            if not m:
                continue
            tag = m.group("tag")
            if "_" not in tag:
                continue
            param, _, raw = tag.partition("_")
            try:
                value = float(raw)
            except ValueError:
                continue          # e.g. a hand-edited tag: skip
            metrics = parse_ordered_dict(line)
            if not metrics:
                continue
            table.setdefault(param, {})[value] = metrics
    return table


def load_tables(data_dir, pattern, categories=None):
    """-> {category: {param: {value: {metric: value}}}}"""
    tables = {}
    for path in sorted(glob.glob(os.path.join(data_dir, pattern))):
        category = None
        for key in CATEGORY_STYLE:
            if key in os.path.basename(path):
                category = key
                break
        if category is None:
            category = os.path.basename(path).replace("sens_results_", "").split("_c")[0]
        if categories and category not in categories:
            continue
        tables[category] = parse_result_file(path)
    return tables


# ── Formatting helpers ────────────────────────────────────────────────────
def fmt_value(v):
    """0.01 -> '0.01', 0.0001 -> '1e-4', 16.0 -> '16'."""
    if v == int(v):
        return str(int(v))
    return f"{v:g}"


def print_table(tables, params):
    """Human-readable dump used by --dry-run."""
    for category, table in tables.items():
        label = CATEGORY_STYLE.get(category, (category,))[0]
        title = label if label == category else f"{label} ({category})"
        print(f"=== {title} ===")
        for key, plabel in params:
            series = table.get(key)
            if not series:
                print(f"  {key:6s}: (no rows)")
                continue
            header = "  " + f"{key:6s}" + "".join(f"{m:>12s}" for m, _ in METRICS)
            print(header)
            for v in sorted(series):
                row = f"  {fmt_value(v):6s}"
                for m, _ in METRICS:
                    val = series[v].get(m)
                    row += f"{val:12.5f}" if isinstance(val, (int, float)) else f"{'-':>12s}"
                print(row)
        print()


# ── Figure ───────────────────────────────────────────────────────────────
def make_figure(tables, params, metrics, out_path, dpi=300, log_y=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nrows, ncols = len(params), len(metrics)
    # constrained_layout reserves room for per-row x labels automatically; the
    # tight_layout + subplots_adjust combination used to paint them over.
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(3.9 * ncols, 2.9 * nrows),
        squeeze=False,
        layout="constrained",
    )

    order = [c for c in CATEGORY_STYLE if c in tables]
    for r, (pkey, plabel) in enumerate(params):
        # x positions: union over datasets, so lines share the same ticks
        xs = sorted({v for cat in tables for v in tables[cat].get(pkey, {})})
        pos = {v: i for i, v in enumerate(xs)}

        for c, (mkey, mlabel) in enumerate(metrics):
            ax = axes[r][c]
            for cat in order:
                label, color, marker, ls = CATEGORY_STYLE[cat]
                series = tables[cat].get(pkey, {})
                px, py = [], []
                for v in sorted(series):
                    val = series[v].get(mkey)
                    if isinstance(val, (int, float)):
                        px.append(pos[v])
                        py.append(val)
                if not px:
                    continue
                ax.plot(px, py, color=color, marker=marker, linestyle=ls,
                        linewidth=2.0, markersize=6.5, label=label,
                        markeredgewidth=0.0, zorder=3)

            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels([fmt_value(v) for v in xs])
            ax.grid(True, color="0.88", linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("0.6")
            ax.tick_params(labelsize=10, colors="0.25")
            if log_y:
                ax.set_yscale("log")
            if r == 0:
                ax.set_title(mlabel, fontsize=15)
            ax.set_xlabel(plabel, fontsize=15)


    handles, labels = axes[0][0].get_legend_handles_labels()
    if len(order) > 1:
        # "outside lower center" is placed by constrained_layout, so the legend
        # never overlaps the last row's ticks.
        fig.legend(handles, labels, loc="outside lower center",
                   ncol=len(labels), frameon=False, fontsize=15,
                   handlelength=2.6)
    fig.savefig(out_path, dpi=dpi)
    print(f"figure written to {out_path}")
    return out_path


# ── CLI ──────────────────────────────────────────────────────────────────
def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(
        description="Sensitivity figure for the sens.*.sh sweeps.")
    ap.add_argument("--data-dir", default=here,
                    help="directory holding sens_results_*.txt (default: this script's dir)")
    ap.add_argument("--pattern", default="sens_results_*_c17.txt",
                    help="glob of the result files (default: %(default)s)")
    ap.add_argument("--out", default=os.path.join(here, "sens_analysis.png"),
                    help="output figure path (png/pdf/svg); default: %(default)s")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--category", nargs="*", default=None,
                    choices=list(CATEGORY_STYLE),
                    help="restrict to these categories")
    ap.add_argument("--params", nargs="*", default=None,
                    choices=[p for p, _ in PARAMS],
                    help="restrict/order the swept parameters (rows)")
    ap.add_argument("--metrics", nargs="*", default=None,
                    choices=[m for m, _ in METRICS],
                    help="restrict/order the metrics (columns)")
    ap.add_argument("--log-y", action="store_true",
                    help="log-spaced y axis (useful for the lr sweep)")
    ap.add_argument("--dry-run", action="store_true",
                    help="only parse and print the table, draw nothing")
    args = ap.parse_args(argv)

    params = [(p, l) for p, l in PARAMS
              if args.params is None or p in args.params]
    metrics = [(m, l) for m, l in METRICS
               if args.metrics is None or m in args.metrics]
    if not params or not metrics:
        ap.error("nothing to plot")

    tables = load_tables(args.data_dir, args.pattern, args.category)
    if not tables:
        sys.exit(f"no result files matched {os.path.join(args.data_dir, args.pattern)}")

    print_table(tables, params)
    if args.dry_run:
        return 0

    make_figure(tables, params, metrics, args.out, dpi=args.dpi, log_y=args.log_y)
    return 0


if __name__ == "__main__":
    sys.exit(main())
