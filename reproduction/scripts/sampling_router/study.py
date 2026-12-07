"""Portable excerpts from scripts/sampling_router/study.py. Original functions retain their registered bodies."""
from scripts.topology_stop.audit import check


class RecordedEngine:
    """Release only the next requested batch and check all seeds, prompts and caps."""
    def __init__(self, stream):
        self.stream = iter(stream)
        self.first = stream[0][0]
        self.n = 0

    def encode(self, prompt):
        check(prompt == self.first["prompt"], "Solve prompt mismatch")
        return range(self.first["prompt_tokens"])

    def generate(self, requests, temperature=None):
        batch = next(self.stream)
        observed = [(c["kind"], c["prompt"], c["max_tokens"], c["seed"]) for c in batch]
        check(temperature is None and requests == observed, "The live entry point requested a different stream")
        self.n += len(batch)
        return batch
