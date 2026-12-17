"""Recompute the analyses that support the two-column report from recorded measurements."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(1, str(ROOT))


def verify() -> None:
    """Check fixed report inputs and numerical targets. The core replay has its own manifest."""
    for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (HERE / name).resolve()
        if not path.is_relative_to(HERE) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed input or target: {name}")


def compare(reference, new, name="estimates"):
    if isinstance(reference, dict):
        assert reference.keys() == new.keys(), name
        for key, value in reference.items():
            compare(value, new[key], f"{name}.{key}")
    elif isinstance(reference, list):
        assert len(reference) == len(new), name
        for i, (left, right) in enumerate(zip(reference, new)):
            compare(left, right, f"{name}[{i}]")
    elif isinstance(reference, float):
        assert math.isclose(reference, new, abs_tol=1e-9, rel_tol=1e-9), name
    else:
        assert reference == new, name


def replay_item(item: int) -> None:
    """Use only the recorded input slots to make decisions, then show the grading key."""
    from analysis import DATA, EVIDENCE, read, run

    qid = f"gsm8k/test/{item}"
    row = next((r for r in read(EVIDENCE / "test_streams.json.gz") if r["qid"] == qid), None)
    if row is None:
        raise SystemExit(f"{qid} is outside this 356-question archive. Try 1183, 611 or 689.")
    print(f"{qid} | Recorded candidate replay")
    slots = row["slots"]
    for policy, label in [("fixed_two", "Fixed two"), ("pair_start", "Two-first"), ("esc2", "ESC-2")]:
        n, tokens, answer = run(slots, policy)
        assert (n, tokens, answer) == tuple(row["policies"][policy][k] for k in ("calls", "tokens", "answer"))
        votes = ", ".join(s["vote"] or "abstain" for s in slots[:n])
        print(f"{label:10} [{votes}] -> {answer or 'abstain'} ({n} draws, {tokens} tokens)")
    ref = next(r["reference"] for r in read(DATA / "held-out/cases.csv.gz") if r["qid"] == qid)
    print(f"Reference: {ref}")


def report_checks(dest: Path) -> None:
    from analysis import DATA, additional, read
    from exhibits import render

    estimates = additional()
    compare(json.loads((HERE / "estimates.json").read_text()), estimates)
    cases = [r for r in read(DATA / "held-out/cases.csv.gz") if r["policy"] == "pair_start"]
    wrong = [r for r in cases if r["correct"] == "False"]
    agreed = [r for r in cases if r["group"] == "valid_agree"]
    shared_errors = sum(r["correct"] == "False" for r in agreed)
    assert (len(cases), len(wrong), len(agreed), shared_errors) == (356, 38, 313, 20)
    print(f"Two-first returned the same wrong opening answer in {shared_errors} of {len(wrong)} errors.")
    contrast = next(r for r in read(DATA / "held-out/paired.csv")
                    if r["method"] == "pair_start" and r["comparator"] == "fixed_two")
    assert (int(contrast["gains"]), int(contrast["losses"])) == (8, 2)
    assert round(100 * float(contrast["accuracy_delta"]), 2) == 1.69
    assert [round(100 * x, 2) for x in json.loads(contrast["accuracy_delta_ci"])] == [0.0, 3.37]
    assert round(float(contrast["tokens_delta"]), 1) == 98.8

    dest.mkdir(parents=True, exist_ok=True)
    (dest / "estimates.json").write_text(json.dumps(estimates, indent=2, sort_keys=True, allow_nan=False) + "\n")
    render(dest / "exhibits", estimates)
    targets = sorted((HERE / "tables").glob("*.tex"))
    assert len(targets) == 5
    for table in targets:
        if table.read_bytes() != (dest / "exhibits" / table.name).read_bytes():
            raise ValueError(f"Generated table differs: {table.name}")
    print("Report estimates and five numerical table bodies verified. Three vector figures regenerated.")
    print(f"Results written to {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--report-only", action="store_true", help="Skip core tests and seven-study replay")
    options.add_argument("--example", type=int, help="Replay one archived GSM8K test item by ID, e.g. 1183")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python without optimization to keep the numerical checks enabled.")
    if not (ROOT / "reproduce_results.py").is_file() or not (ROOT / "results").is_dir():
        parser.error("Place report_replay/ beside reproduce_results.py in the value-topology-router checkout.")
    verify()
    if args.example is not None:
        replay_item(args.example)
        return
    if not args.report_only:
        for command in (["-m", "unittest", "discover", "-s", "tests"], ["reproduce_results.py"]):
            subprocess.run([sys.executable, *command], cwd=ROOT, check=True)
    report_checks(ROOT / "rendered" / "report-replay")


if __name__ == "__main__":
    main()
