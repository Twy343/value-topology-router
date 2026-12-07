"""Portable excerpts from scripts/esc_poster/display.py. Original functions retain their registered bodies."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator


ROWS = (
    ("pair_start", "Two-first", "study"),
    ("missing_only", "Two + missing-only fallback", "study"),
    ("esc2", "ESC-2", "prior"),
    ("esc5", "ESC-5", "prior"),
    ("beta", "Adaptive-Consistency", "prior"),
    ("single", "Single sample", "control"),
    ("fixed_two", "Fixed two", "control"),
    ("one_batch", "One batch of up to four", "control"),
    ("four_first", "Four-first", "control"),
    ("random", "Cost-matched random*", "control"),
    ("full", "Full bounded sampling", "control"),
)


STYLE = {"study": ("#006C70", "o"), "prior": ("#994615", "D"), "control": ("#48566C", "s")}


INK = "#192635"


MUTED = "#445466"


LINES = "#CAD3D9"


PDF_META = {"Creator": "Value-Based Topology Router", "CreationDate": None, "ModDate": None}


def interval(row, field, scale=1):
    return np.array([float(row[field + suffix]) * scale for suffix in ("", "_lo", "_hi")])


def place_interval(ax, y, result, group, hollow=False):
    center, low, high = result
    color, marker = STYLE[group]
    ax.hlines(y, low, high, color=color, linewidth=1.8, zorder=2)
    ax.vlines([low, high], y-.095, y+.095, color=color, linewidth=1, zorder=2)
    ax.plot(center, y, linestyle="none", marker=marker, markersize=6.8, color=color,
            markerfacecolor="white" if hollow else color, markeredgewidth=1.3, zorder=3, clip_on=False)


def cost_figure(policies, pairs):
    fig, (cost, accuracy) = plt.subplots(1, 2, figsize=(12.2, 6.95), sharey=True,
                                        gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(left=.252, right=.974, top=.785, bottom=.198, wspace=.16)
    fig.text(.034, .938, "Sampling cost and paired accuracy on GSM8K", fontsize=22,
             weight="bold", color=INK)
    fig.text(.036, .879, "300 development questions  ·  Qwen2.5-7B-Instruct  ·  identical recorded candidates",
             fontsize=12.4, color=MUTED)
    ys = [11.55, 10.55, 8.98, 7.98, 6.98, 5.41, 4.41, 3.41, 2.41, 1.41, .41]
    acc_bounds = []
    for y, (key, _, group) in zip(ys, ROWS, strict=True):
        place_interval(cost, y, interval(policies[key], "mean_tokens"), group, key == "random")
        acc = np.zeros(3) if key == "fixed_two" else interval(pairs[key], "accuracy_delta", 100)
        acc_bounds.extend(acc[1:])
        place_interval(accuracy, y, acc, group, key == "random")
    cost.set_yticks(ys, labels=[r[1] for r in ROWS])
    cost.tick_params(axis="y", pad=10, labelsize=11.2)
    cost.set_ylim(-.15, 12.13)
    for ax in (cost, accuracy):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E1E7EA", lw=.75)
        ax.tick_params(axis="both", length=0, colors=MUTED)
        ax.tick_params(axis="x", pad=6)
        for y in (9.76, 6.2):
            ax.axhline(y, color=LINES, lw=.7)
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(LINES)
    cost.set_title("Mean tokens per question", loc="left", size=13, weight="bold", pad=13, color=INK)
    accuracy.set_title("Accuracy change vs. fixed two", loc="left", size=13, weight="bold", pad=13, color=INK)
    cost.set_xlim(0, max(float(r["mean_tokens_hi"]) for r in policies.values()) * 1.07)
    cost.xaxis.set_major_locator(MultipleLocator(500))
    max_abs = max(1, np.ceil(max(abs(v) for v in acc_bounds)))
    accuracy.set_xlim(-max_abs-.22, max_abs+.22)
    accuracy.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    accuracy.axvline(0, color="#6D7982", lw=1.1, ls="--", zorder=1)
    cost.set_xlabel("Prompt + generated tokens", labelpad=7, color=MUTED)
    accuracy.set_xlabel("Percentage points", labelpad=7, color=MUTED)
    categories = (("study", "Study policies"), ("prior", "Prior-art rules"), ("control", "Controls"))
    legend = [Line2D([], [], color=STYLE[g][0], marker=STYLE[g][1], lw=0, label=label, markersize=6.5)
              for g, label in categories]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(.027, .075), ncol=3, frameon=False,
               handletextpad=.1, columnspacing=1.45, labelcolor=MUTED, fontsize=10)
    fig.text(.035, .047, "Bars show paired question-bootstrap 95% intervals.  *Random is the expectation under the locked calibration mixture.",
             color=MUTED, fontsize=9.4)
    fig.text(.035, .021, "ESC follows Li et al. (ICLR 2024). Adaptive-Consistency uses the Beta rule of Aggarwal et al. (EMNLP 2023).",
             color=MUTED, fontsize=9.4)
    return fig


def count(value, expected):
    return format(float(value), ".1f" if expected else ".0f")


def interval_text(values, digits):
    est, low, high = values
    return f"{est:,.{digits}f} [{low:,.{digits}f}, {high:,.{digits}f}]"


def cells(row, expected, full_mean):
    inputs = float(row["mean_input_tokens"])
    outputs = float(row["mean_output_tokens"])
    saved = 100 * (1 - float(row["mean_tokens"]) / full_mean)
    return [count(row["accuracy_count"], expected), interval_text(interval(row, "accuracy", 100), 1),
            interval_text(interval(row, "mean_tokens"), 0), f"{inputs:,.0f} / {outputs:,.0f}",
            interval_text(interval(row, "mean_calls"), 2), f"{saved:.1f}",
            count(row["budget_count"], expected), count(row["agree_full_count"], expected),
            count(row["gains_fixed_two"], expected) + " / " + count(row["losses_fixed_two"], expected)]


def table_figure(policies):
    fig = plt.figure(figsize=(18.0, 7.1))
    ax = fig.add_axes([.025, .02, .95, .96])
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.text(0, .94, "Sampling policies on identical GSM8K candidate streams", size=22, color=INK, weight="bold")
    ax.text(0, .886, "Qwen2.5-7B-Instruct  ·  300 development questions  ·  bracketed values are 95% intervals",
            size=12, color=MUTED)
    right = [.206, .326, .485, .563, .683, .746, .799, .891, .995]
    headers = ["Correct", "Accuracy (%)", "Mean tokens", "In / out", "Mean samples", "Saved (%)", "At cap", "Same as full", "Gains / losses"]
    full_mean = float(policies["full"]["mean_tokens"])
    ax.text(0, .806, "Policy", size=11.5, color=INK, weight="bold")
    for x, label in zip(right, headers, strict=True):
        ax.text(x, .806, label, ha="right", size=11.4, color=INK, weight="bold")
    ax.hlines(.788, 0, 1, color=INK, lw=1)
    y = .753
    for i, (key, label, group) in enumerate(ROWS):
        if i in (2, 5):
            ax.hlines(y+.027, 0, 1, color=LINES, lw=.7)
            y -= .014
        ax.text(0, y, label, fontsize=11.0, color=STYLE[group][0],
                weight="bold" if group == "study" else "normal", va="center")
        for x, value in zip(right, cells(policies[key], key == "random", full_mean), strict=True):
            ax.text(x, y, value, ha="right", va="center", size=10.9, color=INK)
        y -= .047
    ax.hlines(y+.018, 0, 1, lw=.9, color=INK)
    notes = (
        "At cap means another prompt plus a 320-token output reservation would exceed 2,048 tokens. Same as full counts identical canonical answers.",
        "Gains / losses count wrong-to-right / right-to-wrong changes against fixed two. In / out gives mean repeated input and generated tokens. Saved compares total tokens with full sampling.",
        "Invalid samples incur their full cost. Observed accuracy uses exact binomial intervals. Mean costs and sample counts use a 10,000-draw question bootstrap.",
        "*Random counts are expectations under the fixed calibration mixture. ESC follows Li et al. (ICLR 2024). The Beta rule follows Aggarwal et al. (EMNLP 2023).",
    )
    for j, msg in enumerate(notes):
        ax.text(0, y-.018-.034*j, msg, fontsize=9.8, color=MUTED)
    return fig


def latex(policies):
    full_mean = float(policies["full"]["mean_tokens"])
    lines = [r"% Requires booktabs and graphicx.", r"\begin{table*}[t]", r"\centering\small",
             r"\caption{Sampling policies on identical Qwen2.5-7B-Instruct streams from 300 GSM8K development questions. ESC follows Li et al. (ICLR 2024) and Adaptive-Consistency follows Aggarwal et al. (EMNLP 2023). Brackets give 95\% intervals.}",
             r"\label{tab:esc-poster}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r"Policy & Correct & Accuracy (\%) & Mean tokens & In / out & Mean samples & Saved (\%) & At cap & Same as full & Gains / losses \\",
             r"\midrule"]
    for i, (key, label, _) in enumerate(ROWS):
        if i in (2, 5):
            lines.append(r"\midrule")
        name = label.replace("*", r"$^{*}$")
        lines.append(" & ".join([name] + cells(policies[key], key == "random", full_mean)) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\par\smallskip",
        r"\begin{minipage}{0.98\linewidth}\footnotesize At cap counts requests unable to admit another prompt plus 320 reserved output tokens within 2,048 tokens. Same as full counts equal canonical answers. Gains and losses compare correctness with fixed two. In / out shows mean repeated input and actual output tokens. Saved (\%) compares total tokens with full sampling. Observed accuracy uses exact binomial intervals. Means and $^{*}$mixture expectations use a 10,000-draw question bootstrap.\end{minipage}",
        r"\end{table*}", ""])
    return "\n".join(lines).encode()
