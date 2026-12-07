"""Portable excerpts from scripts/topology_stop/audit.py. Original functions retain their registered bodies."""



def check(ok, message):
    if not ok:
        raise ValueError(message)
