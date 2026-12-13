"""Annotations: mark parts of a recording from its triggers, and turn events into annotations and back."""

import mne
import numpy as np


def annotate_spans(raw, name, start, stop, within=None):
    """Mark the parts of a recording between two triggers, e.g., every rest block.

    Each span runs from a ``start`` trigger to the next ``stop`` trigger and is added to
    ``raw.annotations`` as ``name``::

        annotate_spans(raw, "rest", start="S 1", stop="S 2")

    Trigger names are matched loosely: spaces and anything before a "/" are ignored, so "S1" finds
    "Stimulus/S  1". ``start`` and ``stop`` can also be lists, paired in order. ``within`` only
    looks inside spans you marked before, e.g., ``within="experiment"``, for triggers that are
    reused elsewhere. A start without a stop after it is skipped with a warning.

    Changes ``raw`` in place and returns it.
    """
    annotations = raw.annotations
    if within is None:
        outer = [(-np.inf, np.inf)]
    else:
        match = annotations.description == within
        if not match.any():
            raise ValueError(f"raw has no annotation {within!r}")
        outer = list(
            zip(
                annotations.onset[match],
                annotations.onset[match] + annotations.duration[match],
            )
        )
    onsets, durations = [], []
    for first, last in zip(np.atleast_1d(start), np.atleast_1d(stop)):
        begins = annotations.onset[[_same(first, d) for d in annotations.description]]
        ends = annotations.onset[[_same(last, d) for d in annotations.description]]
        found, unclosed = False, []
        for low, high in outer:
            open_until = -np.inf
            for begin in begins[(begins >= low) & (begins <= high)]:
                end = ends[(ends > begin) & (ends <= high)]
                if not len(end):
                    unclosed.append(begin)
                elif begin >= open_until:
                    open_until = end[0]
                    onsets.append(begin)
                    durations.append(end[0] - begin)
                    found = True
        if not found:
            raise ValueError(
                f"No {first} followed by {last} found"
                + (f" within {within!r}" if within else "")
            )
        if unclosed:
            mne.utils.warn(
                f"Skipped {len(unclosed)} {first} with no {last} after them, the first at {unclosed[0]:.1f} s"
            )
    spans = mne.Annotations(onsets, durations, name, orig_time=annotations.orig_time)
    return raw.set_annotations(annotations + spans)


def get_spans(raw, descriptions):
    """Start and stop samples of the annotations called ``descriptions``, e.g.,
    ``get_spans(raw, ["rest", "task"])``, sorted by start.
    """
    annotations = raw.annotations
    missing = set(descriptions) - set(annotations.description)
    if missing:
        raise ValueError(f"raw has no annotation {sorted(missing)}")
    match = np.isin(annotations.description, descriptions)
    onset, duration = annotations.onset[match], annotations.duration[match]
    spans = np.round(
        np.column_stack([onset, onset + duration]) * raw.info["sfreq"]
    ).astype(int)
    return spans[np.argsort(spans[:, 0])]


def add_events(raw, events):
    """Add events as one-sample annotations, e.g., ``add_events(raw, {"R": (peaks, [])})``.

    ``events`` maps a name to its samples and the samples to flag, which become ``name?``.
    Changes ``raw`` in place and returns it.
    """
    sfreq = raw.info["sfreq"]
    for name, (samples, flagged) in events.items():
        names = np.where(np.isin(samples, flagged), f"{name}?", name)
        raw.annotations.append(samples / sfreq, 1 / sfreq, names)
    return raw


def add_spans(raw, spans):
    """Add spans as annotations, e.g., ``add_spans(raw, {"blink": blinks})``.

    ``spans`` maps a name to its start and stop samples. Changes ``raw`` in place and returns it.
    """
    sfreq = raw.info["sfreq"]
    for name, samples in spans.items():
        if len(samples):
            raw.annotations.append(
                samples[:, 0] / sfreq, (samples[:, 1] - samples[:, 0]) / sfreq, name
            )
    return raw


def read_spans(raw, name):
    """Start and stop samples of the ``name`` (and ``name?``) annotations."""
    marks = raw.annotations[np.isin(raw.annotations.description, [name, f"{name}?"])]
    sfreq = raw.info["sfreq"]
    onsets = np.round(marks.onset * sfreq).astype(int)
    return np.column_stack(
        [onsets, onsets + np.round(marks.duration * sfreq).astype(int)]
    ).reshape(-1, 2)


def read_events(raw, name):
    """Samples of the ``name`` (and ``name?``) annotations."""
    return read_flags(raw, name)[0]


def read_flags(raw, name):
    """Samples of the ``name`` (and ``name?``) annotations, and which of them are ``name?``."""
    marks = raw.annotations[np.isin(raw.annotations.description, [name, f"{name}?"])]
    return np.round(marks.onset * raw.info["sfreq"]).astype(
        int
    ), marks.description == f"{name}?"


def _same(trigger, description):
    """Whether ``description`` is ``trigger``, ignoring spaces and anything before a "/"."""
    return str(description).split("/")[-1].replace(" ", "") == str(trigger).split("/")[
        -1
    ].replace(" ", "")
