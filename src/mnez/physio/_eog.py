"""Blinks in the VEOG and saccades in the HEOG."""

import mne
import numpy as np
import scipy.signal
import scipy.stats

SPANS = dict(veog="blink", heog="saccade")
FRONT = (
    "Fp1",
    "Fp2",
    "AF7",
    "AF3",
    "AFz",
    "AF4",
    "AF8",
    "F7",
    "F5",
    "F3",
    "F1",
    "Fz",
    "F2",
    "F4",
    "F6",
    "F8",
    "FT9",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "FC2",
    "FC4",
    "FC6",
    "FT8",
    "FT10",
)
RIGHT, LEFT = ("AF8", "F8", "FT8", "F6"), ("AF7", "F7", "FT7", "F5")
EYE_LOWPASS = 20.0
EYE_SPAN = 0.01
EYE_WINDOW = 30.0
EYE_FACTOR = 6
BLINK_FACTOR = 8
EYE_MERGE = 0.02
STEP_NEAR, STEP_FAR, STEP_FRACTION = 0.01, 0.05, 0.5


def blink_signal(x, sfreq):
    """The VEOG at 1-10 Hz (as MNE filters it for blinks), turned so that blinks point up, and the
    sign used. Blinks are large and one-sided, so the signal's skew says which way is up.
    """
    filtered = _blink_band(x, sfreq)
    sign = 1 if scipy.stats.skew(filtered) >= 0 else -1
    return sign * filtered, sign


def _blink_band(x, sfreq):
    """The VEOG at 1-10 Hz, with the filter of :func:`mne.preprocessing.find_eog_events`."""
    return mne.filter.filter_data(
        x,
        sfreq,
        1,
        10,
        None,
        "10s",
        0.5,
        0.5,
        phase="zero-double",
        fir_window="hann",
        fir_design="firwin2",
        verbose=False,
    )


def detection_view(x, sfreq, name):
    """The EOG as the detector sees it, as recorded (not flipped): 1-10 Hz for blinks, below 20 Hz for
    saccades. Returns the signal and a label for it.
    """
    if name == "veog":
        return _blink_band(x, sfreq), "1-10 Hz"
    return mne.filter.filter_data(
        x, sfreq, None, EYE_LOWPASS, verbose=False
    ), f"<{EYE_LOWPASS:.0f} Hz"


def find_blinks(x, sfreq, first_samp, side=0.15):
    """Blink peaks, and the start and end of each blink (where it crosses half its height).

    A peak counts as a blink when it stands out clearly from its 30 s around it (``BLINK_FACTOR``
    times the typical spread there). Judging each 30 s on its own keeps one large artefact from
    hiding all blinks, which can happen with MNE's threshold for the whole recording.

    A blink goes up and comes back down, so a peak is kept only if the signal before and after it
    is lower. This drops steps that filtering turns into bumps.
    """
    filtered, sign = blink_signal(x, sfreq)
    low = sign * mne.filter.filter_data(x, sfreq, None, 10, verbose=False)
    level = _per_window(filtered, sfreq, np.median)
    spread = _per_window(filtered, sfreq, scipy.stats.median_abs_deviation)
    candidates = scipy.signal.find_peaks(
        filtered, height=level + BLINK_FACTOR * spread, prominence=BLINK_FACTOR * spread
    )[0]
    width = round(side * sfreq)
    peaks, spans = [], []
    for peak in candidates:
        above = filtered > filtered[peak] / 2
        onset = peak - np.argmin(above[peak::-1]) + 1
        offset = peak + np.argmin(above[peak:])
        gap = (offset - onset) // 2
        start, end = max(onset - gap - width, 0), offset + gap
        before, after = (
            np.median(low[start : onset - gap + 1]),
            np.median(low[end : end + width + 1]),
        )
        if low[peak] - max(before, after) > abs(after - before):
            peaks.append(peak)
            spans.append((onset, offset))
    return np.array(peaks, int) + first_samp, np.array(spans, int).reshape(
        -1, 2
    ) + first_samp


def _per_window(x, sfreq, stat):
    """``stat`` of each ``EYE_WINDOW`` s piece of ``x``, repeated over that piece."""
    n = round(EYE_WINDOW * sfreq)
    return np.concatenate(
        [
            np.full(len(x[start : start + n]), stat(x[start : start + n]))
            for start in range(0, len(x), n)
        ]
    )


def blink_peaks(filtered, spans, first_samp):
    """The highest point of each blink."""
    return np.array(
        [
            first_samp + a + int(np.argmax(filtered[a : max(b, a + 1)]))
            for a, b in spans - first_samp
        ],
        int,
    )


def eye_velocity(x, sfreq):
    """The EOG below 20 Hz, and how fast it changes (over ±10 ms)."""
    low = mne.filter.filter_data(x, sfreq, None, EYE_LOWPASS, verbose=False)
    k = max(round(EYE_SPAN * sfreq), 1)
    v = np.zeros_like(low)
    v[k:-k] = (low[2 * k :] - low[: -2 * k]) * sfreq / (2 * k)
    return low, v


def fast_runs(v, sfreq, first_samp):
    """Stretches where the eyes move fast: the speed is over six times its typical spread (per 30 s),
    and stretches less than 20 ms apart are joined. The threshold of Engbert & Kliegl (2003).
    """
    sigma = _per_window(
        v, sfreq, lambda piece: np.sqrt(np.median((piece - np.median(piece)) ** 2))
    )
    edges = np.diff(np.r_[0, (np.abs(v) > EYE_FACTOR * sigma).astype(int), 0])
    onsets, offsets = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    joined = onsets[1:] - offsets[:-1] < round(EYE_MERGE * sfreq)
    onsets, offsets = onsets[np.r_[True, ~joined]], offsets[np.r_[~joined, True]]
    return np.column_stack([onsets, offsets]).astype(int).reshape(-1, 2) + first_samp


def find_vertical(x, sfreq, first_samp):
    """Spans of fast VEOG movement (blinks, vertical saccades, eye closing)."""
    return fast_runs(eye_velocity(x, sfreq)[1], sfreq, first_samp)


def find_saccades(x, sfreq, first_samp):
    """Saccades (start and end) and their direction (+1 where the HEOG goes up).

    Fast stretches of the HEOG that are steps: the level after differs from the level before by
    at least half the largest swing, so spikes that come back are left out. On frontal EEG
    channels instead of real HEOG electrodes, only the larger saccades are found.

    Threshold after Engbert & Kliegl (2003) and Engbert et al. (2015), adapted from pymovements
    (MIT, (c) 2022 The pymovements Project Authors), events/detection/microsaccades.py.
    """
    low, v = eye_velocity(x, sfreq)
    near, far = round(STEP_NEAR * sfreq), round(STEP_FAR * sfreq)
    runs = fast_runs(v, sfreq, 0)
    keep = []
    for a, b in runs:
        if a - far < 0 or b + far >= len(low):
            keep.append(False)
            continue
        before, after = (
            np.median(low[a - far : a - near]),
            np.median(low[b + near : b + far]),
        )
        keep.append(
            abs(after - before)
            >= STEP_FRACTION * np.max(np.abs(low[a - near : b + near] - before))
        )
    spans = runs[np.array(keep, bool)] if keep else np.zeros((0, 2), int)
    return spans + first_samp, saccade_direction(v, spans + first_samp, first_samp)


def saccade_direction(v, spans, first_samp):
    """+1 where the HEOG rises during the span, -1 where it falls."""
    return np.array(
        [1 if v[a : max(b, a + 1)].mean() > 0 else -1 for a, b in spans - first_samp],
        int,
    )


def overlapping(samples, spans, sfreq, window, pad):
    """The events whose ``window`` (s) touches a span, each span widened by ``pad`` s."""
    lo, hi = (round(t * sfreq) for t in window)
    pad = round(pad * sfreq)
    if len(spans) == 0 or len(samples) == 0:
        return samples[:0]
    starts, ends = spans[:, 0] - pad, spans[:, 1] + pad
    hit = [np.any((starts < s + hi) & (ends > s + lo)) for s in samples]
    return samples[np.array(hit, bool)]


def ica_weights(raw, kinds=("veog", "heog"), n_components=15):
    """Eye signals built from the frontal EEG channels, for recordings without EOG electrodes.

    A quick ICA on the frontal channels finds the component that follows the frontmost channels
    ("veog") or right minus left side channels ("heog") best. Returns the channel weights of each,
    ``{kind: {channel: weight}}``, scaled to volts so the signal goes the same way as those channels.
    """
    picks = [name for name in FRONT if name in raw.ch_names]
    front = raw.copy().pick(picks).load_data().filter(1, 30, verbose=False)
    ica = mne.preprocessing.ICA(
        n_components=min(n_components, len(picks) - 1),
        method="fastica",
        max_iter=200,
        random_state=0,
        verbose=False,
    )
    ica.fit(front.copy().resample(200, verbose=False), verbose=False)
    unmix = (
        ica.unmixing_matrix_
        @ ica.pca_components_[: ica.n_components_]
        # MNE leaves pre_whitener_ untyped; it is an array once the ICA is fitted
        / ica.pre_whitener_[:, 0]  # pyrefly: ignore[bad-index]
    )
    data = front.get_data()
    slow = lambda y: mne.filter.filter_data(
        y, raw.info["sfreq"], None, 10, verbose=False
    )
    sources = np.array([slow(source) for source in unmix @ data])
    rows = lambda names: data[[picks.index(c) for c in names if c in picks]].mean(0)
    references = dict(veog=rows(("Fp1", "Fp2")), heog=rows(RIGHT) - rows(LEFT))
    weights = {}
    for kind in kinds:
        target = slow(references[kind])
        r = np.array([np.corrcoef(source, target)[0, 1] for source in sources])
        best = int(np.argmax(np.abs(r)))
        source = sources[best] - sources[best].mean()
        scale = np.dot(source, target - target.mean()) / np.sum(source**2)
        weights[kind] = dict(zip(picks, (scale * unmix[best]).tolist()))
    return weights
