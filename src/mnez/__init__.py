"""Small helpers that make MNE-Python easier to use.

- ``physio``: find heartbeats, pulses, blinks and saccades, and check and fix them by hand.
- ``epochs``: epochs around any events, named by the part of the recording they fall in.
- ``hep``: epochs around each heartbeat.
- ``annotations``: mark parts of a recording from its triggers.
- ``preprocessing``: mark noisy stretches, set the average reference.
- ``browser``: extra features for the MNE Qt browser.
- ``caps``: montages of the Brain Products caps.
- ``checks``: check from the blinks that the electrodes were plugged in right.
- ``pipeline``: run the same steps over many participants.
"""

from . import (
    annotations,
    browser,
    caps,
    checks,
    epochs,
    hep,
    physio,
    pipeline,
    preprocessing,
)

__all__ = [
    "annotations",
    "browser",
    "caps",
    "checks",
    "epochs",
    "hep",
    "physio",
    "pipeline",
    "preprocessing",
]
