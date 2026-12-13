"""Preprocessing: mark noisy stretches as bad, and set the average reference."""

import warnings

import mne
import numpy as np


def annotate_ptp(raw, reject, window=1.0, pad=0.0, l_freq=None, h_freq=None):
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
    windows = mne.make_fixed_length_epochs(
        measured, duration=window, reject_by_annotation=False, preload=True
    )
    starts = windows.events[:, 0] / raw.info["sfreq"]
    windows.drop_bad(reject=reject)
    bad = np.array([len(log) > 0 for log in windows.drop_log], bool)
    spans = mne.Annotations(
        starts[bad] - pad,
        window + 2 * pad,
        "BAD_amplitude",
        orig_time=raw.annotations.orig_time,
    )
    return raw.set_annotations(raw.annotations + spans)


def set_average_reference(raw, online=None, montage=None):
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
    return raw.set_eeg_reference("average")
