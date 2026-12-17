"""The physiological channels on top of the MNE Qt browser, each scaled to its own signal."""

from collections.abc import Sequence
from typing import Any

import mne
import numpy as np


def browse(raw: mne.io.BaseRaw, first: Sequence[str | None] = (), **kwargs: Any) -> Any:
    """Plot ``raw`` in the Qt browser with the non-EEG channels on top (``first`` leading), each
    scaled to its own signal. Other options go to ``raw.plot``.
    """
    body = mne.pick_types(
        raw.info, ecg=True, eog=True, bio=True, resp=True, emg=True, misc=True
    )
    lead = [name for name in first if name is not None]
    body = np.array(
        sorted(
            body,
            key=lambda pick: (
                lead.index(raw.ch_names[pick])
                if raw.ch_names[pick] in lead
                else len(lead)
            ),
        ),
        int,
    )
    others = np.setdiff1d(np.arange(len(raw.ch_names)), body)
    kwargs.setdefault("order", np.concatenate([body, others]))
    kwargs.setdefault("n_channels", max(len(body), 1))
    if kwargs.get("scalings") is None or isinstance(kwargs["scalings"], dict):
        kwargs["scalings"] = {**_scalings(raw, body), **(kwargs.get("scalings") or {})}
    with mne.viz.use_browser_backend("qt"):
        return raw.plot(**kwargs)


def _scalings(raw, picks, segment=10.0):
    """A scale per channel type: the 99.5th percentile of the signal's size, the mean removed per
    ``segment`` s. MNE's ``scalings="auto"`` uses the interquartile range, which fits the ECG's
    flat stretches and makes its R spikes far too tall.
    """
    types = np.array(raw.get_channel_types(picks=picks))
    n = int(segment * raw.info["sfreq"])
    scalings = {}
    for kind in np.unique(types):
        data = raw.get_data(picks=picks[types == kind])
        data = data[:, : max(data.shape[1] // n, 1) * n].reshape(
            len(data), -1, min(n, data.shape[1])
        )
        scalings[kind] = np.percentile(
            np.abs(data - data.mean(axis=-1, keepdims=True)), 99.5
        )
    return scalings
