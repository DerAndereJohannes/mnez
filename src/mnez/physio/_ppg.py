"""Pulses in the PPG."""

import neurokit2 as nk
import numpy as np

from . import _channels

LANDMARKS = ("upstroke", "foot", "peak")


def prepare(raw, ch_name):
    """The PPG cleaned by NeuroKit, flipped if needed so each pulse goes up, and whether it was flipped.

    A sensor that measures light falls with each pulse, so it is flipped when it falls faster than
    it rises.
    """
    cleaned = nk.ppg_clean(
        _channels.data(raw, ch_name), sampling_rate=raw.info["sfreq"]
    )
    slope = np.gradient(cleaned)
    inverted = bool(-np.percentile(slope, 1) > np.percentile(slope, 99))
    return (-cleaned if inverted else cleaned), inverted


def find_pulses(cleaned, sfreq, first_samp):
    """The top of each pulse (NeuroKit's detector), as samples."""
    peaks = nk.ppg_peaks(cleaned, sampling_rate=sfreq, method="elgendi")[1]["PPG_Peaks"]
    return np.asarray(peaks, int) + first_samp


def landmark_signal(cleaned, landmark):
    """The signal whose maximum marks ``landmark``: the PPG, its slope, or the PPG upside down."""
    if landmark not in LANDMARKS:
        raise ValueError(f"p_landmark must be one of {LANDMARKS}, got {landmark!r}")
    return dict(peak=cleaned, upstroke=np.gradient(cleaned), foot=-cleaned)[landmark]


def landmarks(cleaned, peaks, first_samp, sfreq, landmark, lookback=0.3):
    """Move each pulse top back to its ``landmark``, looking up to ``lookback`` s before it."""
    if landmark == "peak":
        return peaks
    slope = np.gradient(cleaned)
    back = round(lookback * sfreq)
    found = []
    for previous, peak in zip(np.r_[0, peaks[:-1] - first_samp], peaks - first_samp):
        lo = max(peak - back, previous)
        upstroke = lo + int(np.argmax(slope[lo : peak + 1]))
        foot = lo + int(np.argmin(cleaned[lo : upstroke + 1]))
        found.append(upstroke if landmark == "upstroke" else foot)
    return np.unique(np.array(found, int) + first_samp)


def pulse_shape(cleaned, samples, first_samp, sfreq):
    """Correlation of each pulse with the average pulse."""
    samples = samples - first_samp
    return nk.ppg_quality(
        cleaned, peaks=samples, sampling_rate=sfreq, method="templatematch"
    )[samples]
