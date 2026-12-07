"""Portable excerpts from scripts/checker_audit/packet.py. Original functions retain their registered bodies."""
import hashlib, json


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
