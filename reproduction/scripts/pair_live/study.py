"""Read the registered vote margin from the distributed policy settings."""
from release_io import SAMPLING, read
C = read(SAMPLING / "policy-settings.json")
