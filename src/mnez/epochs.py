"""Epochs around any events, named after the part of the recording each falls in."""

from collections.abc import Sequence
from typing import Any

import mne
import numpy as np
import pandas as pd

from .annotations import get_spans


def create_epochs(
    raw: mne.io.BaseRaw,
    events: np.ndarray,
    event_id: dict[str, int] | str | None = None,
    conditions: Sequence[str] | None = None,
    metadata: pd.DataFrame | None = None,
    tmin: float = -0.2,
    tmax: float = 0.5,
    **kwargs: Any,
) -> mne.Epochs:
    """Epochs around events, named after the part of the recording each falls in.

    ``events`` is an MNE events array, with ``event_id`` naming its codes as in
    :class:`mne.Epochs`, e.g., ``{"A": 1, "B": 2}``; or the sample numbers of one kind of event,
    e.g., ``physio.blink_peaks_``, with ``event_id`` its name, e.g., ``"blink"``.

    ``conditions`` names the parts of the recording to keep, e.g., ``["rest", "task"]`` (see
    :func:`mnez.annotations.annotate_spans`). Each event is then named "part/event", e.g.,
    "rest/A", so ``epochs["rest"]`` picks a part, ``epochs["A"]`` an event in every part, and
    ``epochs["rest/A"]`` both; events outside every part are left out.

    ``metadata`` has one row per event, e.g., a pandas DataFrame; it is kept in step with the
    events that remain. Other options go to :class:`mne.Epochs`.
    """
    events = np.asarray(events)
    if events.ndim == 1:
        if not isinstance(event_id, (str, type(None))):
            raise TypeError(f"For sample numbers, event_id is a name, got {event_id!r}")
        events, event_id = _events(events), {event_id or "event": 1}
    elif event_id is None:
        event_id = {str(code): code for code in np.unique(events[:, 2])}
    elif not isinstance(event_id, dict):
        raise TypeError(
            f"For an events array, event_id is a dict, e.g., {{'A': 1}}, got {event_id!r}"
        )
    spans, parts = _condition_spans(raw, conditions)
    part = spans[_span_of(events[:, 0], spans), 2]
    known = list(event_id.values())
    kind = np.array([known.index(c) if c in known else -1 for c in events[:, 2]])
    inside = (events[:, 0] >= raw.first_samp) & (events[:, 0] <= raw.last_samp)
    keep = (kind >= 0) & (part > 0) & inside
    codes = (part - 1) * len(event_id) + kind + 1
    names = {
        f"{p}/{name}" if p else name: i * len(event_id) + k + 1
        for i, p in enumerate(parts)
        for k, name in enumerate(event_id)
    }
    events = _events(events[keep, 0], codes[keep])
    if metadata is not None:
        metadata = metadata[keep].reset_index(drop=True)
    names = {name: code for name, code in names.items() if code in events[:, 2]}
    return mne.Epochs(
        raw,
        events,
        event_id=names,
        tmin=tmin,
        tmax=tmax,
        metadata=metadata,
        **kwargs,
    )


def _condition_spans(raw, conditions):
    """``(start, stop, part)`` sample rows for each part of the recording (row 0 is "outside"),
    and the names of the parts; without conditions the whole recording, unnamed."""
    if conditions is None:
        return np.array([[0, -1, 0], [raw.first_samp, raw.last_samp, 1]]), [None]
    rows = [[0, -1, 0]]
    for part, condition in enumerate(conditions, 1):
        rows += [[start, stop, part] for start, stop in get_spans(raw, [condition])]
    return np.array(rows), list(conditions)


def _span_of(samples, spans):
    """The row of ``spans`` each sample falls in, 0 if none."""
    rows = []
    for sample in samples:
        hits = np.flatnonzero((spans[1:, 0] <= sample) & (sample <= spans[1:, 1]))
        if len(hits) > 1:
            raise ValueError("The condition spans overlap")
        rows.append(hits[0] + 1 if len(hits) else 0)
    return np.array(rows, int)


def _events(samples, codes=1):
    """An MNE events array from sample numbers and event codes."""
    return np.column_stack(
        [samples, np.zeros(len(samples), int), np.broadcast_to(codes, len(samples))]
    )
