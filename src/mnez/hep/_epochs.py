"""Epochs around each heartbeat."""

from collections.abc import Callable, Sequence
from typing import Any, Literal

import mne
import numpy as np

from ..epochs import _condition_spans, _events, _span_of, create_epochs
from ..physio import PhysioSignals

NAMES = dict(ecg="R", ppg="pulse")


def create_hep_epochs(
    raw: mne.io.BaseRaw,
    physio: PhysioSignals,
    kind: Literal["ecg", "ppg"] = "ecg",
    tmin: float = -0.2,
    tmax: float = 0.8,
    conditions: Sequence[str] | None = None,
    **kwargs: Any,
) -> mne.Epochs:
    """Epochs around each R peak ("ecg") or pulse ("ppg") of a fitted ``PhysioSignals``.

    Each epoch gets a row of ``physio.get_metadata``, so ``epochs["not flagged and eye == 'none'"]``
    keeps the clean beats without eye movements. No baseline correction unless you ask for one.
    ``raw`` may be resampled or cropped since ``fit``. Other options go to :class:`mne.Epochs`.

    ``conditions`` names the parts of the recording to keep, e.g., ``["rest", "task"]``, as in
    :func:`mnez.epochs.create_epochs`: each beat is named after its part, e.g., "rest/R".
    """
    if kind not in NAMES:
        raise ValueError(
            f'kind must be "ecg" (R-locked) or "ppg" (pulse-locked), got {kind!r}'
        )
    kwargs.setdefault("baseline", None)
    return create_epochs(
        raw,
        physio._samples(kind, raw),
        event_id=NAMES[kind],
        conditions=conditions,
        metadata=physio.get_metadata(kind, epoch=(tmin, tmax)),
        tmin=tmin,
        tmax=tmax,
        **kwargs,
    )


def make_surrogate_events(
    raw: mne.io.BaseRaw,
    physio: PhysioSignals,
    kind: Literal["ecg", "ppg"] = "ecg",
    n: int = 1000,
    max_shift: float = 0.5,
    conditions: Sequence[str] | None = None,
    seed: int | None = None,
) -> tuple[list[np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """Fake heartbeats to compare with: the real ones, shifted in time by a random amount.

    Each of the ``n`` sets shifts all beats of a part of the recording by the same random amount
    (up to ``max_shift`` s either way), so the rhythm stays but the beats no longer fall on the
    heartbeats (Park et al., 2016). ``conditions`` as in :func:`create_hep_epochs`; each part is
    shifted on its own.

    Returns ``(surrogates, ci)``: a list of ``n`` events arrays, usable as
    ``mne.Epochs(raw, events, event_id=epochs.event_id)``, and ``ci``, which gives the middle 95%
    of the fake responses for :func:`mne.viz.plot_compare_evokeds`.

    Park, H.-D., Bernasconi, F., Bello-Ruiz, J., Pfeiffer, C., Salomon, R., & Blanke, O. (2016).
    Transient modulations of neural responses to heartbeats covary with bodily self-consciousness.
    Journal of Neuroscience, 36(32), 8453-8460. https://doi.org/10.1523/JNEUROSCI.0311-16.2016
    """
    if kind not in NAMES:
        raise ValueError(
            f'kind must be "ecg" (R-locked) or "ppg" (pulse-locked), got {kind!r}'
        )
    sfreq = raw.info["sfreq"]
    samples = physio._samples(kind, raw)
    spans, _ = _condition_spans(raw, conditions)
    span = _span_of(samples, spans)
    samples, span = samples[span > 0], span[span > 0]
    rng = np.random.default_rng(seed)
    surrogates = []
    for _ in range(n):
        shifts = np.round(
            rng.uniform(-max_shift, max_shift, len(spans)) * sfreq
        ).astype(int)
        shifted = samples + shifts[span]
        inside = (shifted >= raw.first_samp) & (shifted <= raw.last_samp)
        _, keep = np.unique(np.where(inside, shifted, -1), return_index=True)
        keep = keep[inside[keep]]
        surrogates.append(_events(shifted[keep], spans[span[keep], 2]))
    return surrogates, _middle_95


def _middle_95(data: np.ndarray) -> np.ndarray:
    return np.percentile(data, [2.5, 97.5], axis=0)
