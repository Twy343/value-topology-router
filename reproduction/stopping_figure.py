"""Reproducible vector comparison and companion table. All coordinates use release estimates."""
from io import BytesIO

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from stopping_policy import METHODS

NAMES = dict(single="Single", two="Fixed two", five="Up to five", full="Full vote",
             disagree4="Disagreement only", two_first="Two-first", margin="Margin two",
             esc2="ESC-2", esc5="ESC-5", ac="Adaptive-Consistency", f2r="First-to-Repeat",
             bayes="Bayesian, L=3", cisc2="CISC-RP, two", cisc5="CISC-RP, five", reasc="ReASC")
ORDER = ("two_first", "margin", "f2r", "bayes", "reasc", "cisc2", "cisc5", "ac", "esc2", "esc5",
         "single", "two", "five", "full", "disagree4")
SHOW = ("two_first", "f2r", "bayes", "reasc", "cisc5", "ac", "esc2", "full")
SHORT = dict(two_first="Two-first", f2r="F2R", bayes="Bayes", reasc="ReASC", cisc5="CISC-5", ac="AC",
             esc2="ESC-2", full="Full")
DARK, LIGHT, GRID = "#162D42", "#4D6578", "#DAE3E9"
BLUE, TEAL, GOLD = "#0956AC", "#00776D", "#A0490C"
DOMAINS = {"gsm": "GSM8K", "amc": "AMC 12"}


def color(m):
    if m == "two_first":
        return BLUE
    if m in ("cisc2", "cisc5", "reasc"):
        return GOLD
    return TEAL if m in ("bayes", "f2r") else LIGHT


def pdf(fig, preview):
    handle = BytesIO()
    fig.savefig(handle, format="pdf", metadata={"CreationDate": None, "ModDate": None, "Creator": "VTR"})
    if preview is not None:
        fig.savefig(preview, dpi=135)
    plt.close(fig)
    return handle.getvalue()


def plot(summary, preview):
    """Fixed callouts for the eight preselected series. Keep every data marker at its measured value."""
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6))
    fig.subplots_adjust(left=.082, right=.976, top=.835, bottom=.166, wspace=.172, hspace=.34)
    fig.text(.04, .943, "Accuracy and generation cost on shared answer streams", fontsize=17, weight="bold")
    fig.text(.04, .898, "Qwen2.5-7B-Instruct    /    300 GSM8K questions    /    36 AMC 12 questions at two seeds",
             fontsize=10, color=LIGHT)
    # Locations are in axes coordinates, independent of the measured token counts.
    labels = {
        ("gsm", "tokens"): dict(two_first=(.16, .92), esc2=(.19, .61), reasc=(.41, .91),
              ac=(.59, .89), full=(.84, .89), bayes=(.11, .385), f2r=(.38, .135), cisc5=(.75, .36)),
        ("gsm", "issued_tokens"): dict(two_first=(.30, .915), esc2=(.31, .72), reasc=(.692, .65),
              ac=(.65, .915), full=(.835, .887), bayes=(.31, .495), f2r=(.325, .205), cisc5=(.84, .295)),
        ("amc", "tokens"): dict(two_first=(.275, .70), esc2=(.286, .078), reasc=(.506, .674),
              ac=(.672, .487), full=(.902, .446), bayes=(.51, .067), f2r=(.117, .395), cisc5=(.81, .815)),
        ("amc", "issued_tokens"): dict(two_first=(.348, .665), esc2=(.506, .073), reasc=(.591, .71),
              ac=(.724, .476), full=(.902, .446), bayes=(.632, .072), f2r=(.323, .134), cisc5=(.83, .885))}
    for col, (domain, title) in enumerate(DOMAINS.items()):
        data = {r["method"]: r for r in summary if r["domain"] == domain and r["method"] in SHOW}
        for row, key in enumerate(("tokens", "issued_tokens")):
            ax = axes[row, col]
            ax.set_xlim((0, 1950) if col == 0 else (2020, 3800))
            ax.set_ylim((93.2, 95.25) if col == 0 else (45.45, 52.6))
            ax.set_axisbelow(True)
            ax.grid(color=GRID, lw=.6)
            ax.yaxis.set_major_locator(mtick.MultipleLocator(.5 if col == 0 else 2))
            ax.xaxis.set_major_locator(mtick.MultipleLocator(400 if col == 0 else 300))
            ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
            ax.tick_params(axis="both", colors=LIGHT, length=0, labelsize=8, pad=5)
            ax.set_title(title+"   /   "+("Consulted prefix" if row == 0 else "Entire issued batches"),
                         loc="left", fontsize=11, pad=8, weight="bold")
            ax.set_ylabel("Accuracy (%)", fontsize=9, labelpad=6)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for m in reversed(SHOW):
                r = data[m]
                x, y = r[key], r["accuracy"]*100
                point = (x, y)
                ax.annotate(SHORT[m], xy=point, xytext=labels[domain, key][m], xycoords="data",
                            textcoords="axes fraction", color=color(m), fontsize=8.6, va="center", ha="center",
                            fontweight="bold" if m == "two_first" else "normal",
                            bbox=dict(facecolor="white", edgecolor="none", pad=.9, alpha=.96),
                            arrowprops=dict(arrowstyle="-", color=color(m), lw=.85, shrinkA=1.5, shrinkB=3))
                ax.plot(x, y, marker="D" if m == "two_first" else "o", ms=6.4 if m == "two_first" else 5,
                        color=color(m), mec="white", mew=.6, zorder=3)
    fig.text(.53, .104, "Mean generation tokens per request, including repeated prompts", ha="center", fontsize=10)
    fig.text(.04, .052, "Amber methods use reconstructed confidence. Extra scoring positions and paired 95% intervals appear in the companion table.",
             color=LIGHT, fontsize=9)
    fig.text(.04, .026, "Points can coincide. The two rows hold answers fixed and charge different portions of each original batch.",
             color=LIGHT, fontsize=9)
    return pdf(fig, preview)


def table(summary, paired, preview):
    fig = plt.figure(figsize=(12.8, 10.6))
    fig.text(.039, .958, "Paired accuracy and cost by stopping rule", fontsize=17, weight="bold")
    fig.text(.04, .929, "Qwen2.5-7B-Instruct     /     Retrospective development replay     /     Reference policy is two-first",
             color=LIGHT, fontsize=10)
    fields = ["Method", "Right", "Acc. (%)", "Change in pp  [95% CI]", "G / L", "Same", "Draws",
              "Prefix", "Issued", "Scoring", "At cap"]
    xs = [.041, .254, .325, .511, .579, .642, .70, .766, .831, .90, .961]
    for i, (d, title) in enumerate(DOMAINS.items()):
        base = .886-.407*i
        panel = {r["method"]: r for r in summary if r["domain"] == d}
        contrast = {r["method"]: r for r in paired if r["domain"] == d and r["reference"] == "two_first"}
        subtitle = "300 questions, one seed each" if i == 0 else "36 questions, two seeds each"
        fig.text(.04, base, title+"    /    "+subtitle, fontsize=11, weight="bold", color=DARK)
        for j, s in enumerate(fields):
            fig.text(xs[j], base-.029, s, ha="right" if j else "left", fontsize=8.9, weight="bold", color=LIGHT)
        for k, m in enumerate(ORDER):
            y = base-.054-.022*k
            p = panel[m]
            if not k or k % 2 == 0:
                fig.add_artist(mpl.patches.Rectangle((.034, y-.0058), .935, .0216, transform=fig.transFigure,
                               facecolor="#E6F0FC" if not k else "#F1F5F7", edgecolor="none", zorder=-1))
            diff = contrast.get(m)
            if diff:
                a, lo, hi = [100*diff["correct"+suffix] for suffix in ("", "_lo", "_hi")]
                delta = f"{a:+.2f}  [{lo:+.2f}, {hi:+.2f}]".replace("+0.00", "0.00")
                gl = f'{diff["gains"]} / {diff["losses"]}'
                same = str(diff["same"])
            else:
                delta, gl, same = "Reference", "—", "—"
            vals = [NAMES[m], f'{p["right"]}/{p["n"]}', f'{100*p["accuracy"]:.2f}', delta, gl, same,
                    f'{p["samples"]:.2f}', f'{p["tokens"]:,.0f}', f'{p["issued_tokens"]:,.0f}',
                    f'{p["score_positions"]:,.0f}' if p["score_positions"] else "—", str(p["exhausted_n"])]
            for j, s in enumerate(vals):
                fig.text(xs[j], y, s, ha="right" if j else "left", fontsize=8.95,
                         weight="bold" if not k else "normal", color=color(m) if not j else DARK)
    notes = ["Change is method minus two-first in percentage points. G / L counts paired gains and losses. Same includes shared abstentions.",
             "Draws and token costs are means. Prefix counts consulted inputs and outputs. Issued includes all generated slots in the last batch.",
             "Scoring counts extra unpadded teacher-forcing positions for consulted responses. At cap counts requests using every archived slot.",
             "Intervals resample questions 10,000 times, keeping both AMC seeds together within exam bands. Calibration uncertainty is excluded."]
    for j, note in enumerate(notes):
        fig.text(.04, .080-.018*j, note, color=LIGHT, fontsize=8.9)
    return pdf(fig, preview)


def exhibit(summary, paired, folder):
    assert set(ORDER) == set(METHODS)
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.color": DARK,
                         "axes.labelcolor": DARK, "axes.titlecolor": DARK, "axes.unicode_minus": False}):
        return {"comparison.pdf": plot(summary, folder/"comparison.png" if folder else None),
                "table.pdf": table(summary, paired, folder/"table.png" if folder else None)}
