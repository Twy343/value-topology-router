"""Portable excerpts from scripts/vote_stop/common.py. Original functions retain their registered bodies."""
import csv, io


def table_bytes(rows):
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()
