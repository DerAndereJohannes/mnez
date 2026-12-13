"""Helpers for all kinds of events: their names, gap checks, snapping and pairing."""

import numpy as np
from scipy.ndimage import median_filter

PREFIX = dict(ecg="r", ppg="p")
LABELS = dict(ecg="R", ppg="P")


def interval_flags(samples, sfreq, min_interval, window=9, long=1.6, short=0.6):
    """The events after which the gap suggests a missed, an extra or a too-close event."""
    if len(samples) < 2:
        return dict(missed=samples[:0], extra=samples[:0], too_close=samples[:0])
    intervals = np.diff(samples) / sfreq
    local = median_filter(intervals, window, mode="nearest")
    return dict(
        missed=samples[:-1][intervals > long * local],
        extra=samples[:-1][intervals < short * local],
        too_close=samples[:-1][intervals < min_interval],
    )


def snap(signal, samples, first_samp, half):
    """Move each sample to the highest point of ``signal`` within ``half`` samples."""
    snapped = []
    for sample in np.asarray(samples, int) - first_samp:
        lo = max(sample - half, 0)
        snapped.append(first_samp + lo + int(np.argmax(signal[lo : sample + half + 1])))
    return np.unique(np.array(snapped, int))


def pair(first, second, lo, hi):
    """For each event in ``first``, the index of its partner in ``second``, ``lo`` to ``hi`` samples
    later; -1 if it has none.
    """
    owner = np.searchsorted(first, second - lo, side="right") - 1
    valid = (owner >= 0) & (second - first[np.maximum(owner, 0)] <= hi)
    pairs = np.full(len(first), -1)
    for index in np.flatnonzero(valid)[::-1]:
        pairs[owner[index]] = index
    return pairs


def selected(kinds, available):
    """``kinds`` as a list; all ``available`` kinds if None."""
    if kinds is None:
        return available
    if not isinstance(kinds, (str, list, tuple)):
        raise TypeError(
            f"kinds must be a name or a list of names of {available}, got {type(kinds).__name__}"
        )
    kinds = [kinds] if isinstance(kinds, str) else list(kinds)
    unknown = [kind for kind in kinds if kind not in available]
    if unknown:
        raise ValueError(f"kinds must be some of {available}, got {unknown}")
    return kinds
