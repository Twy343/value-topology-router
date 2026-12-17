"""Paired forest plot and portable reproduction of sealed tables and decisions."""
from io import BytesIO
import math

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

PANELS = (("numina", "AMC 12 · Numina", "Up to five"), ("native", "AMC 12 · replication", "Four"),
          ("gsm", "GSM8K · control", "Up to five"))
LABELS = {"uniform": "Uniform tied leader", "shuffle": "Shuffled confidence",
          "earliest": "Earliest leader", "shortest": "Shortest response"}
DARK, MUTED, GRID = "#1a3247", "#465f70", "#dce5e9"
TEAL, BLUE = "#00766c", "#275d98"


def fmt(value, digits=2):
    return f"{float(value):.{digits}f}".rstrip("0").rstrip(".")


def draw(summaries, info):
    bounds = [abs(float(r[k]))*100 for r in summaries if r["method"] in LABELS
              for k in ("delta_lo", "delta_hi")]
    limit = max(2, 2*math.ceil(max(bounds)/2))
    fig = plt.figure(figsize=(11.7, 8.2))
    fig.text(.045, .944, "Does confidence improve tied votes?", fontsize=18, weight="bold")
    fig.text(.046, .901, "Qwen2.5-7B-Instruct    /    Identical candidates for every control    /    Whole-panel accuracy differences",
             fontsize=10.4, color=MUTED)
    fig.text(.055, .845, "Control", fontsize=10, weight="bold")
    fig.text(.329, .845, "Correct", fontsize=10, ha="right", weight="bold")
    fig.text(.565, .845, "Confidence minus control (pp)", fontsize=10, ha="center", weight="bold")
    fig.text(.952, .845, "Change [95% interval]", ha="right", fontsize=10, weight="bold")
    for i, (panel, label, cap) in enumerate(PANELS):
        data = {r["method"]: r for r in summaries if r["panel"] == panel}
        meta = info[panel]
        n, ties = meta["visits"], meta["ties"]
        count = int(float(data["confidence"]["correct"]))
        bottom = .628-.229*i
        ax = fig.add_axes([.377, bottom, .376, .151])
        ax.set_ylim(-.5, 3.5)
        ax.set_xlim(-limit*1.05, limit*1.05)
        ax.set_xticks(np.linspace(-limit, limit, 5))
        ax.set_yticks([])
        ax.tick_params(axis="x", colors=MUTED, labelsize=8.8, length=0, labelbottom=i == 2, pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="x", color=GRID, lw=.65)
        ax.axvline(0, lw=1.15, color=MUTED, zorder=1)
        fig.add_artist(mpl.patches.Rectangle((.043, bottom+.156), .92, .043, facecolor="#eaf1f5",
                       edgecolor="none", transform=fig.transFigure, zorder=-1))
        fig.text(.054, bottom+.171, label, fontsize=10.5, weight="bold")
        fig.text(.329, bottom+.171, f"{meta['questions']} questions   /   {cap.lower()} draws   /   {ties} ties in {n} requests",
                 fontsize=9.5, color=MUTED)
        fig.text(.952, bottom+.171, f"Confidence   {count} / {n}", fontsize=10.5, weight="bold", ha="right")
        for j, (name, title) in enumerate(LABELS.items()):
            row = data[name]
            delta, low, high = [100*float(row[k]) for k in ("delta", "delta_lo", "delta_hi")]
            y = bottom+(3.5-j)*.151/4
            color = TEAL if j == 0 else BLUE
            fig.text(.055, y, title, fontsize=10, va="center", color=TEAL if j == 0 else DARK)
            fig.text(.329, y, fmt(row["correct"])+f" / {n}", fontsize=10, va="center", ha="right")
            val = f"{delta:+.2f}  [{low:+.2f}, {high:+.2f}]".replace("+0.00", "0.00").replace("-0.00", "0.00")
            fig.text(.952, y, val.replace("-", "−"), fontsize=10, va="center", ha="right")
            ax.plot([low, high], [3-j]*2, lw=1.8, marker="|", markersize=6, color=color)
            ax.plot(delta, 3-j, marker="D" if j == 0 else "o", markersize=6, mec="white", mew=.65,
                    color=color, zorder=4)
    fig.text(.565, .116, "←  Favors control                          Favors confidence  →",
             fontsize=9.3, color=MUTED, ha="center")
    fig.text(.046, .065, "Fractional scores are exact expectations over random choices. A positive change means confidence was more accurate.",
             fontsize=9.1, color=MUTED)
    fig.text(.046, .038, "Paired 95% intervals use 10,000 question resamples. AMC resamples keep both seeds together within exam bands.",
             fontsize=9.1, color=MUTED)
    buf = BytesIO()
    fig.savefig(buf, format="pdf", metadata={"CreationDate": None, "ModDate": None, "Creator": "VTR"})
    plt.close(fig)
    return buf.getvalue()
