"""Render the registered token and latency estimates for the 480 live pairs."""
import io

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def render(summary, timing):
    ink, muted, grid = "#192635", "#445466", "#DBE3E7"
    deep, light = "#006C70", "#A4D3CE"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.unicode_minus": True, "figure.facecolor": "white"})
    fig = plt.figure(figsize=(12, 5.6))
    fig.text(.047, .913, "Token use and warm latency on 480 live pairs", fontsize=22, color=ink, weight="bold")
    fig.text(.049, .848, "Qwen2.5-7B-Instruct in BF16  ·  GSM8K development questions  ·  RTX A6000",
             fontsize=12, color=muted)
    fig.text(.049, .73, "Mean tokens per question", fontsize=14, color=ink, weight="bold")
    fig.text(.54, .73, "Warm time difference per question", fontsize=14, color=ink, weight="bold")
    cost = fig.add_axes([.125, .30, .357, .357])
    latency = fig.add_axes([.544, .30, .414, .357])
    for ax in (cost, latency):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=grid, lw=.7)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(length=0, pad=7, colors=muted)
    names = ("pair_start", "four_first")
    for y, name in zip((1, 0), names):
        m = summary["policies"][name]["means"]
        inputs, outputs = m["input_tokens"], m["output_tokens"]
        cost.barh(y, inputs, color=deep, height=.38)
        cost.barh(y, outputs, left=inputs, color=light, height=.38)
        cost.text(inputs+outputs+18, y, f"{inputs+outputs:,.0f}", va="center", color=ink, weight="bold")
    cost.set(yticks=[1, 0], yticklabels=["Two-first", "Four-first"], ylim=(-.6, 1.58),
             xticks=[0, 250, 500, 750, 1000], xlim=(0, 1150))
    cost.set_xlabel("Repeated input + generated output tokens", labelpad=9, color=muted)
    latency.set(yticks=[], ylim=(-.48, 1.64), xlim=(-.253, .15), xticks=[-.2, -.1, 0, .1])
    latency.axvline(0, color=muted, ls="--", lw=1.05)
    center = timing["mean_two_minus_four_seconds"]
    for y, key, name, marker in ((1.02, "stratified_95", "Order-stratified (primary)", "o"),
                                (.14, "complete_block_95", "Adjacent-block sensitivity", "D")):
        lo, hi = timing[key]
        latency.text(-.244, y+.24, name, va="center", fontsize=10.1, color=muted)
        latency.hlines(y, lo, hi, color=deep, lw=2)
        latency.vlines([lo, hi], y-.075, y+.075, color=deep, lw=1.1)
        latency.plot(center, y, marker=marker, color=deep, ms=7)
    latency.set_xlabel("Seconds, two-first minus four-first", labelpad=9, color=muted)
    fig.legend(handles=[Patch(color=deep, label="Input"), Patch(color=light, label="Output")],
               loc="lower left", bbox_to_anchor=(.117, .119), ncol=2, frameon=False,
               fontsize=10, labelcolor=muted, handlelength=1.3)
    fig.text(.544, .145, "Lines show paired 95% bootstrap intervals.", fontsize=10.3, color=muted)
    correct = [summary["policies"][n]["correct"] for n in names]
    fig.text(.049, .052, f"Both policies scored {correct[0]}/{summary['complete']}."
             f" Their final answers agreed on {summary['answers_same']}/{summary['complete']} questions.",
             color=ink, fontsize=11)
    if correct[0] != correct[1]:
        raise ValueError("The release figure expects the registered equal correct counts")
    files = {}
    for ext in ("pdf", "png"):
        buffer = io.BytesIO()
        meta = ({"Creator": "Value-Based Topology Router", "CreationDate": None, "ModDate": None}
                if ext == "pdf" else {"Software": "Matplotlib"})
        fig.savefig(buffer, format=ext, dpi=300, metadata=meta)
        files["live-timing." + ext] = buffer.getvalue()
    plt.close(fig)
    return files
