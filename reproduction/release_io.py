"""File access for the published replay. Every input is local to this checkout."""
import gzip
import hashlib
import json
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLING = ROOT / "results/sampling-comparison"
VALIDATION = ROOT / "results/independent-validation"
LIVE = ROOT / "results/live-timing"


@lru_cache
def manifest():
    sums = {}
    for line in (ROOT / "RESEARCH-SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or path in sums:
            raise ValueError(f"Invalid checksum path {name}")
        sums[path] = expected
    return sums


def verify_file(path):
    path = Path(path).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest()[path]:
        raise ValueError(f"File differs from release manifest: {path.name}")
    return path


def read(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def compress(data):
    return gzip.compress(data, compresslevel=6, mtime=0)


def compare(path, data):
    expected = Path(path).read_bytes()
    if data == expected:
        return
    if Path(path).suffix == ".gz" and gzip.decompress(data) == gzip.decompress(expected):
        return
    raise ValueError(f"Recomputed product differs: {path}")


@contextmanager
def archive(split):
    if split != "evaluation":
        raise ValueError(f"Unknown reference split {split}")

    def member(name):
        if name != "assets/data/labels.json.gz":
            raise ValueError(f"Unexpected reference member {name}")
        return read(verify_file(SAMPLING / "inputs/references.json"))
    yield member


def validation_input(name):
    if Path(name).as_posix() != "reports/live-sampling-router-v1/references.json":
        raise ValueError(f"Unexpected validation reference path {name}")
    return verify_file(VALIDATION / "source/references.json")


def validation_json(name, value):
    from scripts.checker_audit.packet import encoded
    compare(VALIDATION / name, encoded(value))
