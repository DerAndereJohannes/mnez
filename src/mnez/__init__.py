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

The annotation and preprocessing functions can also be chained on a recording, e.g.,
``raw.mnez.annotate_spans("rest", "S1", "S2").mnez.annotate_ptp(dict(eeg=500e-6))``.
"""

import functools
from collections.abc import Callable
from typing import Any, Concatenate

import mne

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
    "Raw",
    "annotations",
    "browser",
    "caps",
    "chain",
    "checks",
    "epochs",
    "hep",
    "physio",
    "pipeline",
    "preprocessing",
]


class _Method[**P, R]:
    def __init__(self, function: Callable[Concatenate[Any, P], R]):
        self.function = function

    def __get__(self, methods, owner=None) -> Callable[P, R]:
        return functools.wraps(self.function)(
            functools.partial(self.function, methods._raw)
        )


class _Step[**P](_Method[P, Any]):
    def __get__(self, methods, owner=None) -> Callable[P, "Raw"]:
        return super().__get__(methods, owner)


class Methods:
    """The mnez functions called on a recording, e.g., ``raw.mnez.annotate_ptp(...)``."""

    def __init__(self, raw):
        self._raw = raw

    annotate_spans = _Step(annotations.annotate_spans)
    add_annotations = _Step(annotations.add_annotations)
    add_events = _Step(annotations.add_events)
    add_spans = _Step(annotations.add_spans)
    mark_bad_channels = _Step(preprocessing.mark_bad_channels)
    annotate_muscle = _Step(preprocessing.annotate_muscle)
    annotate_ptp = _Step(preprocessing.annotate_ptp)
    set_average_reference = _Step(preprocessing.set_average_reference)
    crop_spans = _Method(annotations.crop_spans)
    get_spans = _Method(annotations.get_spans)
    read_spans = _Method(annotations.read_spans)
    read_events = _Method(annotations.read_events)
    read_flags = _Method(annotations.read_flags)
    find_bad_channels = _Method(preprocessing.find_bad_channels)


class Raw(mne.io.BaseRaw):
    """A recording with ``raw.mnez`` methods, for type hints, e.g., ``raw: mnez.Raw``."""

    mnez: Methods


def chain(raw) -> Raw:
    """Return ``raw`` unchanged, so editors complete ``.mnez.`` methods on it."""
    return raw


mne.io.BaseRaw.mnez = property(Methods)
