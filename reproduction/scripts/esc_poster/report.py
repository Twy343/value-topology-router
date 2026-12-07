"""Portable excerpts from scripts/esc_poster/report.py. Original functions retain their registered bodies."""
from scripts.topology_stop.audit import check


def audit_columns(rows):
    annotated = []
    for row in rows:
        slots = []
        for slot in row["slots"]:
            check("candidate_seed" not in slot, "Ambiguous candidate seed")
            item = slot.copy()
            item["candidate_seed"] = item.pop("seed")
            restored = item.copy()
            restored["seed"] = restored.pop("candidate_seed")
            check(restored == slot, "Candidate audit columns lost information")
            slots.append(item)
        annotated.append({**row, "slots": slots})
    return annotated
