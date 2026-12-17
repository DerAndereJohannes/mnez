"""Annotations: mark parts of a recording from its triggers, and turn events into annotations and back."""

from collections.abc import Sequence
from typing import Literal, overload

import mne
import numpy as np


def annotate_spans[RawT: mne.io.BaseRaw](
    raw: RawT,
    name: str,
    start: str | Sequence[str],
    stop: str | Sequence[str],
    within: str | None = None,
    min_duration: float | None = None,
    count: int | None = None,
) -> RawT:
    """Mark the parts of a recording between two triggers, e.g., every rest block.

    Each span runs from a ``start`` trigger to the next ``stop`` trigger and is added to
    ``raw.annotations`` as ``name``::

        annotate_spans(raw, "rest", start="S 1", stop="S 2")

    Trigger names are matched loosely: spaces and anything before a "/" are ignored, so "S1" finds
    "Stimulus/S  1". ``start`` and ``stop`` can also be lists, paired in order. ``within`` only
    looks inside spans you marked before, e.g., ``within="experiment"``, for triggers that are
    reused elsewhere. ``min_duration`` drops spans shorter than this many seconds, e.g., false
    starts. ``count`` then keeps only the first spans, or the last ones if negative, e.g.,
    ``count=1`` or ``count=-1`` if a block was restarted. A start without a stop after it is
    skipped with a warning. If ``raw`` already has ``name``, nothing is added.

    Changes ``raw`` in place and returns it.
    """
    annotations = raw.annotations
    if name in annotations.description:
        mne.utils.logger.info(f"raw already has {name!r}, not annotated again")
        return raw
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
    onsets, durations = np.array(onsets), np.array(durations)
    if min_duration is not None:
        short = durations < min_duration
        for onset, duration in zip(onsets[short], durations[short]):
            mne.utils.logger.info(
                f"Dropped {name!r} at {onset:.1f} s, only {duration:.1f} s long"
            )
        if short.all():
            raise ValueError(f"No {name!r} span is at least {min_duration} s long")
        onsets, durations = onsets[~short], durations[~short]
    order = np.argsort(onsets)
    if count is not None:
        order = order[:count] if count > 0 else order[count:]
    spans = mne.Annotations(
        onsets[order],
        durations[order],
        name,
        orig_time=annotations.orig_time,
    )
    return add_annotations(raw, spans)


def get_spans(raw: mne.io.BaseRaw, descriptions: str | Sequence[str]) -> np.ndarray:
    """Start and stop samples of the annotations called ``descriptions``, e.g.,
    ``get_spans(raw, ["rest", "task"])`` or ``get_spans(raw, "rest")``, sorted by start.
    """
    annotations = raw.annotations
    names = np.atleast_1d(descriptions)
    missing = set(names) - set(annotations.description)
    if missing:
        raise ValueError(f"raw has no annotation {sorted(missing)}")
    match = np.isin(annotations.description, names)
    onset, duration = annotations.onset[match], annotations.duration[match]
    spans = np.round(
        np.column_stack([onset, onset + duration]) * raw.info["sfreq"]
    ).astype(int)
    return spans[np.argsort(spans[:, 0])]


@overload
def crop_spans(
    raw: mne.io.BaseRaw,
    descriptions: str | Sequence[str],
    pad: float = 0.0,
    concatenate: Literal[False] = False,
) -> list[mne.io.RawArray]: ...
@overload
def crop_spans(
    raw: mne.io.BaseRaw,
    descriptions: str | Sequence[str],
    pad: float = 0.0,
    *,
    concatenate: Literal[True],
) -> mne.io.RawArray: ...
def crop_spans(
    raw: mne.io.BaseRaw,
    descriptions: str | Sequence[str],
    pad: float = 0.0,
    concatenate: bool = False,
) -> list[mne.io.RawArray] | mne.io.RawArray:
    """Each part of a recording annotated as ``descriptions`` as its own recording, e.g.,
    ``crop_spans(raw, ["rest"], pad=16.5)``. ``pad`` keeps that many seconds on both sides, e.g.,
    so a filter has room; ``crop_spans(piece, ["rest"])`` cuts it back afterwards. With
    ``concatenate``, the parts are joined into one recording.
    """
    sfreq = raw.info["sfreq"]
    pad = round(pad * sfreq)
    spans = np.clip(
        get_spans(raw, descriptions) + [-pad, pad], raw.first_samp, raw.last_samp + 1
    )
    if not concatenate:
        pieces = []
        for first, last in spans:
            data = raw.get_data(
                start=first - raw.first_samp, stop=last - raw.first_samp
            )
            # MNE's get_data hint also allows a tuple, which only return_times=True gives
            piece = mne.io.RawArray(data, raw.info, first_samp=first, verbose=False)  # pyrefly: ignore[bad-argument-type]
            annotations = raw.annotations.copy()
            if annotations.orig_time is None:
                annotations.onset -= first / sfreq
            pieces.append(piece.set_annotations(annotations, emit_warning=False))
        return pieces
    ends = np.cumsum(spans[:, 1] - spans[:, 0])
    data = np.empty((raw.info["nchan"], ends[-1]))
    annotations = mne.Annotations([], [], [], orig_time=raw.annotations.orig_time)
    for (first, last), stop in zip(spans, ends):
        start = stop - (last - first)
        data[:, start:stop] = raw.get_data(
            start=first - raw.first_samp, stop=last - raw.first_samp
        )
        piece = raw.annotations.copy().crop(
            first / sfreq, last / sfreq, use_orig_time=False
        )
        piece.onset += (spans[0, 0] + start - first) / sfreq
        annotations += piece
    joined = mne.io.RawArray(data, raw.info, first_samp=spans[0, 0], verbose=False)
    if annotations.orig_time is None:
        annotations.onset -= joined.first_time
    joined.set_annotations(annotations)
    edges = (spans[0, 0] + ends[:-1]) / sfreq
    joined.annotations.append(
        np.repeat(edges, 2), 0, ["BAD boundary", "EDGE boundary"] * len(edges)
    )
    return joined


def add_annotations[RawT: mne.io.BaseRaw](
    raw: RawT, annotations: mne.Annotations
) -> RawT:
    """Add ``annotations`` to those of ``raw``. Changes ``raw`` in place and returns it."""
    raw.set_annotations(raw.annotations + annotations)
    return raw


def add_events[RawT: mne.io.BaseRaw](
    raw: RawT, events: dict[str, tuple[np.ndarray, np.ndarray]]
) -> RawT:
    """Add events as one-sample annotations, e.g., ``add_events(raw, {"R": (peaks, [])})``.

    ``events`` maps a name to its samples and the samples to flag, which become ``name?``.
    Changes ``raw`` in place and returns it.
    """
    sfreq = raw.info["sfreq"]
    for name, (samples, flagged) in events.items():
        names = np.where(np.isin(samples, flagged), f"{name}?", name)
        raw.annotations.append(samples / sfreq, 1 / sfreq, names)
    return raw


def add_spans[RawT: mne.io.BaseRaw](raw: RawT, spans: dict[str, np.ndarray]) -> RawT:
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


def read_spans(raw: mne.io.BaseRaw, name: str) -> np.ndarray:
    """Start and stop samples of the ``name`` (and ``name?``) annotations."""
    match = np.isin(raw.annotations.description, [name, f"{name}?"])
    sfreq = raw.info["sfreq"]
    onsets = np.round(raw.annotations.onset[match] * sfreq).astype(int)
    durations = np.round(raw.annotations.duration[match] * sfreq).astype(int)
    return np.column_stack([onsets, onsets + durations]).reshape(-1, 2)


def read_events(raw: mne.io.BaseRaw, name: str) -> np.ndarray:
    """Samples of the ``name`` (and ``name?``) annotations."""
    return read_flags(raw, name)[0]


def read_flags(raw: mne.io.BaseRaw, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Samples of the ``name`` (and ``name?``) annotations, and which of them are ``name?``."""
    match = np.isin(raw.annotations.description, [name, f"{name}?"])
    samples = np.round(raw.annotations.onset[match] * raw.info["sfreq"]).astype(int)
    return samples, raw.annotations.description[match] == f"{name}?"


def _same(trigger: str, description: str) -> bool:
    """Whether ``description`` is ``trigger``, ignoring spaces and anything before a "/"."""
    return description.split("/")[-1].replace(" ", "") == trigger.split("/")[
        -1
    ].replace(" ", "")
