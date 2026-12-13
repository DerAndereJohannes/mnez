"""Plots of the events: the gaps between them over time, and each signal around its events."""

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np

from . import _channels
from ._events import selected

COLOURS = dict(
    missed="#d1495b",
    extra="#2e86ab",
    too_close="#edae49",
    odd_shape="#66a182",
    marked="#e07a1f",
    no_pulse="#7a5195",
    no_r="#7a5195",
)


def intervals(physio, kinds=None, show=True):
    """Plot the gaps between R peaks and between pulses over the recording, flagged ones marked."""
    quality = physio.quality()
    kinds = selected(kinds, physio._kinds())
    fig, axes = plt.subplots(
        len(kinds),
        1,
        figsize=(10, 3 * len(kinds)),
        sharex=True,
        layout="constrained",
        squeeze=False,
    )
    for ax, kind in zip(axes[:, 0], kinds):
        samples = physio._peaks(kind)
        t = (samples[:-1] - physio.first_samp_) / physio.sfreq_
        intervals = np.diff(samples) / physio.sfreq_
        ax.plot(t, intervals, color="0.3", lw=0.8)
        for name in [name for name in COLOURS if name in quality[kind]]:
            hit = np.isin(samples[:-1], quality[kind][name])
            ax.scatter(
                t[hit],
                intervals[hit],
                s=20,
                color=COLOURS[name],
                label=f"{name} ({hit.sum()})",
                zorder=3,
            )
        ax.set_ylabel(f"{'RR' if kind == 'ecg' else 'pulse-to-pulse'} interval (s)")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel("time (s)")
    if show:
        plt.show()
    return fig


def epochs(physio, raw, tmin=-0.3, tmax=0.6, kinds=None, show=True):
    """Plot each signal around its events: every event on the left, the flagged ones on the right.

    Signals as recorded, high-passed at 0.5 Hz; falling saccades are flipped. A few extreme events
    may run off the plot rather than squash the rest.
    """
    quality = physio.quality()
    kinds = selected(kinds, physio._kinds() + physio._spans())
    offsets = np.arange(round(tmin * physio.sfreq_), round(tmax * physio.sfreq_) + 1)
    times = offsets / physio.sfreq_
    fig, axes = plt.subplots(
        len(kinds),
        2,
        figsize=(11, 3.2 * len(kinds)),
        sharex=True,
        layout="constrained",
        squeeze=False,
    )
    for (left, right), kind in zip(axes, kinds):
        spec = physio.channels_[kind]
        scale, unit = (1e3, "mV") if kind in ("ecg", "ppg") else (1e6, "µV")
        signal = (
            nk.signal_filter(
                _channels.data(raw, spec),
                sampling_rate=physio.sfreq_,
                lowcut=0.5,
                method="butterworth",
                order=5,
            )
            * scale
        )
        samples = physio._peaks(kind)
        inside = (samples - physio.first_samp_ + offsets[0] >= 0) & (
            samples - physio.first_samp_ + offsets[-1] < len(signal)
        )
        samples = samples[inside]
        epochs = np.array(
            [signal[sample - physio.first_samp_ + offsets] for sample in samples]
        )
        epochs = epochs - np.median(epochs, axis=1, keepdims=True)
        label = (
            _channels.proxy_label(kind, spec)
            if kind in ("veog", "heog")
            else _channels.label(spec)
        )
        if kind == "heog":
            epochs[physio.saccade_direction_[inside] < 0] *= -1
            label = f"{label}, falling flipped"
        median = np.median(epochs, axis=0)
        left.plot(times, epochs.T, color="0.6", lw=0.4, alpha=0.15)
        left.plot(times, median, color="black", lw=2)
        left.set_title(f"{label}: all {len(samples)}", loc="left", fontsize=10)
        right.plot(times, median, color="black", lw=2, label="median of all")
        shown = np.zeros(len(samples), bool)
        checks = quality.get(kind, {})
        for name in [name for name in COLOURS if name in checks]:
            hit = np.isin(samples, checks[name]) & ~shown
            shown |= hit
            if hit.any():
                right.plot(times, epochs[hit].T, color=COLOURS[name], lw=0.6, alpha=0.4)
                right.plot([], [], color=COLOURS[name], label=f"{name} ({hit.sum()})")
        right.set_title(f"{label}: flagged {shown.sum()}", loc="left", fontsize=10)
        right.legend(frameon=False, fontsize=8)
        left.set_ylabel(f"{label} ({unit})")
        if len(epochs):
            low, high = (
                np.percentile(epochs.min(1), 5),
                np.percentile(epochs.max(1), 95),
            )
            left.set_ylim(low - 0.05 * (high - low), high + 0.05 * (high - low))
        right.sharey(left)
        for ax in (left, right):
            ax.axvline(0, color="0.8", lw=0.8, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("time from event (s)")
    if show:
        plt.show()
    return fig
