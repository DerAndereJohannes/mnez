"""Preprocessing: find bad channels, mark noisy and muscle stretches as bad, and set the average reference."""

import warnings
from collections.abc import Sequence
from typing import Any

import mne
import numpy as np
from mne.preprocessing import annotate_muscle_zscore
from pyprep.find_noisy_channels import NoisyChannels

from .annotations import add_annotations, crop_spans


def find_bad_channels(
    raw: mne.io.BaseRaw,
    deviation: bool = True,
    correlation: bool = True,
    dropout: bool = False,
    hf_noise: bool = False,
    snr: bool = False,
    psd: bool = False,
    ransac: bool = False,
    min_correlation: float = 0.4,
    fraction: float = 0.01,
) -> list[str]:
    """Names of bad EEG channels, found with pyprep's checks.

    Flat channels are always found. By default also those that swing far more than the others
    (``deviation``) or follow them too little (``correlation``): in more than ``fraction`` of 1 s
    windows, they correlate less than ``min_correlation`` with the others. ``dropout``,
    ``hf_noise`` (high-frequency noise), ``snr`` (noisy and uncorrelated), ``psd`` (odd spectrum)
    and ``ransac`` (poorly predicted from the others; slow, needs channel positions) turn on
    pyprep's other checks.
    """
    noisy = NoisyChannels(raw, ransac=ransac)
    if deviation:
        noisy.find_bad_by_deviation()
    if hf_noise or snr:
        noisy.find_bad_by_hfnoise()
    if correlation or dropout or snr:
        noisy.find_bad_by_correlation(
            correlation_threshold=min_correlation, frac_bad=fraction
        )
    if snr:
        noisy.find_bad_by_SNR()
    if psd:
        noisy.find_bad_by_PSD()
    if ransac:
        noisy.find_bad_by_ransac()
    found = noisy.bad_by_nan + noisy.bad_by_flat
    for check, names in [
        (deviation, noisy.bad_by_deviation),
        (correlation, noisy.bad_by_correlation),
        (dropout, noisy.bad_by_dropout),
        (hf_noise, noisy.bad_by_hf_noise),
        (snr, noisy.bad_by_SNR),
        (psd, noisy.bad_by_psd),
        (ransac, noisy.bad_by_ransac),
    ]:
        if check:
            found += names
    return sorted(set(map(str, found)))


def mark_bad_channels[RawT: mne.io.BaseRaw](
    raw: RawT,
    within: str | Sequence[str] | None = None,
    sfreq: float | None = None,
    **kwargs: Any,
) -> RawT:
    """Add the channels :func:`find_bad_channels` finds to ``raw.info["bads"]``.

    ``within`` only looks inside spans you marked before, e.g., ``within=["rest", "task"]``.
    ``sfreq`` checks a resampled copy, which is faster. Other arguments go to
    :func:`find_bad_channels`.

    Changes ``raw`` in place and returns it.
    """
    checked = (
        raw.copy() if within is None else crop_spans(raw, within, concatenate=True)
    )
    if sfreq is not None:
        checked.resample(sfreq)
    found = find_bad_channels(checked, **kwargs)
    raw.info["bads"] = sorted(set(raw.info["bads"]) | set(found))
    return raw


def annotate_muscle[RawT: mne.io.BaseRaw](
    raw: RawT, within: str | Sequence[str] | None = None, **kwargs: Any
) -> RawT:
    """Mark muscle bursts as "BAD_muscle" with :func:`mne.preprocessing.annotate_muscle_zscore`.

    ``within`` only looks inside spans you marked before, each on its own, e.g.,
    ``within=["rest", "task"]``. Other arguments go to
    :func:`~mne.preprocessing.annotate_muscle_zscore`, e.g., ``threshold=5``.

    Changes ``raw`` in place and returns it.
    """
    for part in [raw] if within is None else crop_spans(raw, within):
        muscle, _ = annotate_muscle_zscore(part, **kwargs)
        add_annotations(raw, muscle)
    return raw


def annotate_ptp[RawT: mne.io.BaseRaw](
    raw: RawT,
    reject: dict[str, float],
    window: float = 1.0,
    pad: float = 0.0,
    l_freq: float | None = None,
    h_freq: float | None = None,
) -> RawT:
    """Mark every stretch of ``window`` seconds that swings too much as "BAD_amplitude".

    ``reject`` works as in :class:`mne.Epochs`, e.g., ``dict(eeg=1000e-6)``; bad channels are
    ignored. ``pad`` widens each bad stretch on both sides. With ``l_freq`` / ``h_freq`` the swing
    is measured on a filtered copy, so slow drifts don't count; ``raw`` itself stays unfiltered.

    Changes ``raw`` in place and returns it.
    """
    measured = (
        raw
        if l_freq is None and h_freq is None
        else raw.copy().load_data().filter(l_freq, h_freq)
    )
    size = round(window * raw.info["sfreq"])
    n_windows = measured.n_times // size
    bad = np.zeros(n_windows, bool)
    types = measured.get_channel_types()
    for k, name in enumerate(measured.ch_names):
        if types[k] in reject and name not in measured.info["bads"]:
            # MNE's get_data hint also allows a tuple, which only return_times=True gives
            x = measured.get_data(picks=name)[0, : n_windows * size]  # pyrefly: ignore[bad-index]
            x = x.reshape(n_windows, size)
            bad |= x.max(axis=1) - x.min(axis=1) > reject[types[k]]
    starts = (measured.first_samp + np.arange(n_windows) * size) / raw.info["sfreq"]
    spans = mne.Annotations(
        starts[bad] - pad,
        window + 2 * pad,
        "BAD_amplitude",
        orig_time=raw.annotations.orig_time,
    )
    return add_annotations(raw, spans)


def set_average_reference[RawT: mne.io.BaseRaw](
    raw: RawT,
    online: str | None = None,
    montage: mne.channels.DigMontage | str | None = None,
) -> RawT:
    """Set the EEG to the average reference, adding the online reference channel back first.

    ``online`` is the channel the EEG was recorded against, e.g., "FCz"; it is added as a flat
    channel so it gets its share of the average. ``montage`` gives it a position (and is set on
    ``raw``); without one, ``raw`` must already have one for it. Bad channels are left out of the
    average.

    ``raw`` must be loaded. Changes it in place and returns it.
    """
    if online is not None and online not in raw.ch_names:
        if montage is None:
            raise ValueError(
                f"raw has no {online!r} to place: pass a montage that holds it"
            )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Location for this channel is unknown")
            mne.add_reference_channels(raw, online, copy=False)
    if montage is not None:
        raw.set_montage(montage)
    if (
        online is not None
        and not np.isfinite(
            raw.info["chs"][raw.ch_names.index(online)]["loc"][:3]
        ).all()
    ):
        raise ValueError(
            f"raw has no position for {online!r}: pass a montage that holds it"
        )
    raw.set_eeg_reference("average")
    return raw
