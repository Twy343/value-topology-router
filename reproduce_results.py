"""Reproduce the released results from recorded candidates on CPU."""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
from collections import defaultdict
from fractions import Fraction
from itertools import groupby
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reproduction"))
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"

from release_io import LIVE, SAMPLING, VALIDATION, compare, manifest, read, verify_file
from scripts.checker_audit.packet import encoded, sha
from scripts.topology_stop.audit import check
from vtr.evaluation import normalize_question, vote


def sampling():
    from scripts.esc_poster.audit import describe, verify_prefixes
    from scripts.esc_poster.policy import replay
    from scripts.esc_poster.report import audit_columns
    from scripts.esc_poster.run import score

    config = read(SAMPLING / "policy-settings.json")
    panels = {}
    for split in ("calibration", "evaluation"):
        lock = read(SAMPLING / (split + "-lock.json"))
        path = SAMPLING / lock["data"]
        check(sha(path.read_bytes()) == lock["sha256"] and lock["benchmark_keys_opened"] == 0, "Sampling prediction lock")
        if split == "evaluation":
            check(lock["calibration_lock_sha256"] == sha((SAMPLING / "calibration-lock.json").read_bytes()), "Calibration chronology")
        rows = read(path)
        inputs = read(SAMPLING / "inputs" / (split + "-candidates.json.gz"))
        check(len(inputs) == len(rows) == lock["requests"], "Sampling stream count")
        panels[split] = {}
        for trace, recorded in zip(inputs, rows, strict=True):
            q, seed, qid, calls = (trace[k] for k in ("question", "seed", "qid", "calls"))
            identity = sha(normalize_question(q).encode())
            panels[split][qid] = identity
            check((qid, seed, identity, sha(encoded(calls))) ==
                  (recorded["qid"], recorded["seed"], recorded["hash"], recorded["stream_sha256"]), "Sampling prefix identity")
            first = list(next(groupby(calls, key=lambda c: c["batch_id"]))[1])
            baseline = {"one_batch": {"calls": len(first), "answer": vote([c["text"] for c in first])}}
            policies, group = replay(calls, q, seed, config, baseline)
            slots = [describe(c) for c in calls]
            verify_prefixes(slots, policies, config)
            check((slots, group, policies) == (recorded["slots"], recorded["group"], recorded["policies"]),
                  f"{split} selection, parsed answer or cost differs for {qid}")
        check(panels[split] == lock["questions"], "Sampling panel hash mismatch")
    a, b = panels["calibration"], panels["evaluation"]
    check(len(a) == 232 and len(b) == 300 and a.keys().isdisjoint(b) and set(a.values()).isdisjoint(b.values()), "Split overlap")
    results = score(audit_columns(rows), lock)
    check(set(results) == set(read(SAMPLING / "verification.json")["files"]), "Missing numerical products")
    for name, data in results.items():
        compare(SAMPLING / name, data)
    print("Sampling comparison: 800 calibration requests, 300 evaluation questions, 11 policies, all paired and audit tables.")


def validation():
    from scripts.report_validation import controls, transfer

    cfg = read(SAMPLING / "policy-settings.json")
    rows = read(VALIDATION / "predictions.json.gz")
    lock = read(VALIDATION / "prediction-lock.json")
    check(sha((VALIDATION / "predictions.json.gz").read_bytes()) == lock["predictions_sha256"] and lock["reference_keys_used"] == 0,
          "Independent validation lock")
    source = VALIDATION / "source"
    original = read(source / "prediction-lock.json")
    check(sha((source / "raw.json.gz").read_bytes()) == original["files"]["raw.json.gz"], "Validation source lock")
    questions = {q["qid"]: q for q in read(source / "questions.json.gz")}
    expected = {r["qid"]: r for r in rows}
    seen = set()
    for trace in read(source / "raw.json.gz"):
        qid, side, seed, calls = (trace[k] for k in ("qid", "arm", "seed", "calls"))
        check((qid, side) not in seen and seed == expected[qid]["seed"], "Repeated or misaligned validation stream")
        seen.add((qid, side))
        saved = expected[qid]["streams"][side]
        check(trace["job"] == saved["original_job"] and len(calls) == saved["source_calls"], "Physical source differs")
        for arm in transfer.ARMS:
            outcome = transfer.replay(calls, questions[qid]["question"], seed, cfg, arm)
            check(outcome == saved["policies"][arm], f"Validation policy differs for {qid}/{side}/{arm}")
    check(len(expected) == len(questions) == 300 and len(seen) == 600, "Validation denominator")
    cal = defaultdict(list)
    for r in read(SAMPLING / "calibration.json.gz"):
        cal[r["qid"]].append(r)
    budget = []
    for group in cal.values():
        lengths = {r["slots"][0]["prompt_tokens"] for r in group}
        check(len(lengths) == 1, "Calibration prompt length changed")
        budget.append(dict(length=lengths.pop(), **{a: mean(Fraction(r["policies"][a]["tokens"]) for r in group)
                                                      for a in transfer.ARMS}))
    frozen = read(VALIDATION / "control-decisions.json")
    check(controls.cutoff(budget) == frozen["cutoff_prompt_tokens"] and
          controls.cost_mix(budget) == Fraction(*frozen["calibrated_probability"]), "Calibration allocation mismatch")
    check({q: int(v["prompt_tokens"] >= frozen["cutoff_prompt_tokens"]) for q, v in questions.items()} == frozen["length_decisions"],
          "Prompt-length allocation mismatch")
    for side in ("router", "unanimity"):
        costs = [{arm: r["streams"][side]["policies"][arm]["tokens"] for arm in transfer.ARMS} for r in rows]
        check(controls.cost_mix(costs) == Fraction(*frozen["matched_probabilities"][side]), "Cost-matched random allocation")
    transfer.score()
    controls.score()
    print("Independent validation: 300 questions, 600 recorded streams, both sampling comparisons and all three allocation controls.")


def timing():
    from scripts.pair_live.audit import project
    from scripts.representative_timing.design import schedule, timing as estimate
    from scripts.representative_timing.results import products

    settings = read(LIVE / "settings.json")
    engine = read(LIVE / "engine-settings.json")
    registered = read(LIVE / "manifest.json")
    binding = read(LIVE / "binding.json")
    lock = read(LIVE / "prediction-lock.json")
    # The collection binding covers machine-specific paths removed from the portable settings.
    check(sha(encoded(engine)) == "e044d176c5dd1991e57d444f16e9bb5806de3ed259c318049e3ca104c72ad067",
          "Portable engine settings differ")
    check(sha((LIVE / "manifest.json").read_bytes()) == binding["manifest_sha256"], "Live panel differs")
    check(sha((LIVE / "parent-manifest.json").read_bytes()) == settings["parent_sha256"] and
          sha((LIVE / "questions.json.gz").read_bytes()) == binding["questions_sha256"], "Live panel source mismatch")
    items = schedule(read(LIVE / "parent-manifest.json")["ids"]["future_train_pool"], settings["questions"])
    check(items == registered["schedule"] and sha(encoded(binding)) == lock["binding"] and lock["references_opened"] == 0,
          "Live randomization or prediction lock differs")
    for name, fingerprint in lock["files"].items():
        check(sha((LIVE / name).read_bytes()) == fingerprint, "Changed physical evidence: " + name)
    raw = read(LIVE / "raw.json.gz")
    sides, common = project(raw, engine, items, read(LIVE / "questions.json.gz"), lock["binding"], replay=True)
    check(sides == read(LIVE / "predictions.json.gz") and common == read(LIVE / "common.json.gz"), "Per-arm replay differs")
    check(estimate(items, sides) == read(LIVE / "timing.json"), "Order-stratified or block timing interval differs")
    verified = read(LIVE / "verification.json")
    check(sha((LIVE / "prediction-lock.json").read_bytes()) == verified["prediction_lock"], "Scoring lock mismatch")
    for name, data in products(items, sides, common, read(LIVE / "references.json")).items():
        compare(LIVE / name, data)
        check(sha(data) == verified["products"][name], "Official live score digest differs")
    hw = read(LIVE / "hardware.json")
    check((len(items), len(raw), sum(r["batches"] for r in sides), len(read(LIVE / "unpaired.json.gz"))) ==
          (480, 960, verified["physical_batches"], hw["unmatched_arms"]), "Physical coverage mismatch")
    check(sum(j["charged"] for j in hw["jobs"]) == hw["stage_gpu_seconds"] == 3918, "Original GPU accounting differs")
    print("Live timing: 480 pairs, 960 physical arms, 1,002 batches. Paired latency, both 95% intervals, accuracy and token costs reproduced.")


def figures(destination):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from live_figure import render
    from scripts.esc_poster import display
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.unicode_minus": True, "figure.facecolor": "white"})
    with (SAMPLING / "policies.csv").open() as f:
        policies = {r["method"]: r for r in csv.DictReader(f)}
    with (SAMPLING / "paired.csv").open() as f:
        pairs = {r["method"]: r for r in csv.DictReader(f) if r["comparator"] == "fixed_two"}
    destination.mkdir(parents=True, exist_ok=True)
    items = {"table.tex": display.latex(policies)}
    for name, fig in (("figure", display.cost_figure(policies, pairs)), ("table", display.table_figure(policies))):
        for ext in ("pdf", "png"):
            buf = io.BytesIO()
            fig.savefig(buf, format=ext, dpi=300, metadata=display.PDF_META if ext == "pdf" else {"Software": "Matplotlib"})
            items[f"{name}.{ext}"] = buf.getvalue()
        plt.close(fig)
    items.update(render(read(LIVE / "summary.json"), read(LIVE / "timing.json")))
    from confidence_figure import draw
    from stopping_figure import exhibit
    stopping_dir = ROOT / "results/stopping"
    confidence_dir = ROOT / "results/confidence"

    def rows(folder, filename):
        with (folder / filename).open(newline="") as source:
            reader = csv.DictReader(source)
            if folder == stopping_dir:
                # Recover integer counts and real estimates for the original plotting functions.
                return [{key: value if key in {"domain", "method", "reference"} else json.loads(value)
                         for key, value in row.items()} for row in reader]
            return list(reader)

    with mpl.rc_context():
        mpl.rcdefaults()
        recent = exhibit(rows(stopping_dir, "methods.csv"), rows(stopping_dir, "paired.csv"), None)
        items.update({"stopping-" + name: data for name, data in recent.items()})
        summaries, details = [], {}
        for panel in ("controls", "replication"):
            summaries.extend(r for r in rows(confidence_dir, panel + "-comparisons.csv")
                             if r["mode"] == "recorded" and r["subset"] == "panel")
            details.update(read(confidence_dir / (panel + "-diagnostics.json")))
        with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                             "text.color": "#1a3247", "axes.unicode_minus": False}):
            items["confidence.pdf"] = draw(summaries, details)
    for name, data in items.items():
        path = destination / name
        with path.open("xb") as output:
            output.write(data)
    expected = read(SAMPLING / "rendering.json")["products"]
    expected.update({k: manifest()[(LIVE / k).resolve()] for k in ("live-timing.pdf", "live-timing.png")})
    expected.update({"stopping-" + k: manifest()[(stopping_dir / k).resolve()] for k in recent})
    expected["confidence.pdf"] = manifest()[(confidence_dir / "comparison.pdf").resolve()]
    identical = sum(hashlib.sha256(data).hexdigest() == expected[k] for k, data in items.items())
    print(f"Rendered {len(items)} exhibits in {destination}. {identical}/{len(items)} match the reference bytes with this font and graphics stack.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("all", "sampling", "validation", "timing", "stopping", "width", "four", "confidence"), default="all")
    parser.add_argument("--figures", type=Path, help="render all supported exhibits in a new or empty directory")
    args = parser.parse_args()
    for file in manifest():
        verify_file(file)
    print(f"Verified {len(manifest())} release files.", flush=True)
    panels = [set(read(SAMPLING / "evaluation-lock.json")["questions"]),
              {r["qid"] for r in read(VALIDATION / "predictions.json.gz")},
              {r["qid"] for r in read(LIVE / "questions.json.gz")}]
    check([len(p) for p in panels] == [300, 300, 480] and len(set.union(*panels)) == 1080,
          "Cross-study evaluation panels overlap")
    import confidence
    import four_sample
    import stopping
    import width
    studies = {"sampling": sampling, "validation": validation, "timing": timing,
               "stopping": stopping.replay, "width": width.replay, "four": four_sample.replay,
               "confidence": confidence.replay}
    for name, action in studies.items():
        if args.study in ("all", name):
            action()
    if args.figures is not None:
        if args.figures.exists() and any(args.figures.iterdir()):
            parser.error("--figures requires a new or empty directory")
        figures(args.figures)
