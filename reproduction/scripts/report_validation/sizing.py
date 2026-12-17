"""Portable excerpts from scripts/report_validation/sizing.py. Original functions retain their registered bodies."""
import math
from statistics import NormalDist
Z = NormalDist().inv_cdf(.975)


def wilson(count, total):
    p = count / total
    divisor = 1 + Z**2 / total
    center = (p + Z**2 / (2 * total)) / divisor
    radius = Z * math.sqrt(p * (1 - p) / total + Z**2 / (4 * total**2)) / divisor
    return max(0., center - radius), min(1., center + radius)
