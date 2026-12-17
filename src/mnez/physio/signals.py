"""PhysioSignals: find, check, fix and save heartbeats, pulses, blinks and saccades."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Self

import mne
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .. import annotations, browser
from . import _channels, _ecg, _eog, _plotting, _ppg
from ._eog import SPANS
from ._events import LABELS, PREFIX, interval_flags, pair, selected, snap
from ._report import report as print_report
from ._report import summary

type Kind = Literal["ecg", "ppg", "veog", "heog"]
type Channel = str | tuple[str, str] | None

DEFAULTS = dict(ecg="ECG", ppg="PPG", veog="VEOG", heog="HEOG")
MIN_SHAPE, MAX_ODD_SHARE = 0.66, 0.1


class PhysioSignals:
    """Find heartbeats, pulses, blinks and saccades in the channels recorded next to the EEG.

    Set it up, then ``fit`` it to a recording. Check the result with ``report``,
    ``plot_epochs`` and ``review``, and save it with ``save``::

        physio = PhysioSignals(ecg="ECG", ppg="PPG", veog="ica", heog="ica").fit(raw)
        physio.review(raw)
        epochs = mnez.hep.create_hep_epochs(raw, physio)

    Nothing is thrown away: doubtful events are only flagged, so you decide what to drop.

    Parameters
    ----------
    ecg, ppg, veog, heog : "auto" | str | tuple | None
        The channel for each signal. "auto" takes the channel called ECG, PPG, VEOG or HEOG if
        there is one. A pair like ``("F8", "F7")`` uses the difference of the two. None skips the
        signal. For ``veog`` and ``heog``, "ica" builds the eye signal from the frontal EEG
        channels, for recordings without EOG electrodes.
    r_method : "neurokit" | "mne"
        Which R peak detector to use: NeuroKit's or MNE's. Either way, a peak right after another
        with a much flatter slope is dropped as a T wave (Pan & Tompkins, 1985).
    p_landmark : "upstroke" | "foot" | "peak"
        Which point of each pulse to use: its steepest rise, the low point before it, or its top.
    min_rr : float
        The shortest time (s) that can lie between two heartbeats; shorter gaps are flagged.
    snap : float
        Events you place by hand jump to the nearest peak within this many seconds.
    pair : bool
        Whether to link each R peak to the pulse that follows it.
    pair_window : tuple of float
        How soon and how late (s) after an R peak its pulse may come.

    Attributes
    ----------
    r_peaks_, p_peaks_ : array of int
        The R peaks and pulses, as sample numbers like in MNE's events.
    blinks_, saccades_ : array of int, shape (n, 2)
        Start and end sample of each blink and saccade.
    blink_peaks_ : array of int
        The sample where each blink is largest.
    saccade_direction_ : array of int
        +1 for a saccade where the HEOG goes up, -1 where it goes down.
    r_shape_, p_shape_ : array of float
        How much each heartbeat or pulse looks like the average one (correlation).
    r_accepted_, p_accepted_, r_marked_, p_marked_ : array of int
        Events you accepted ("R?" made "R") or flagged ("R" made "R?") in ``review``.
    r_peaks_detected_, p_peaks_detected_, blinks_detected_, saccades_detected_
        The events as ``fit`` found them, before your edits.
    vertical_ : array of int, shape (n, 2)
        Fast vertical eye movements of any kind, used to mark beats near eye activity.
    ecg_inverted_, ppg_inverted_ : bool
        Whether the signal was flipped to find the events (the browser shows it as recorded).
    channels_ : dict
        The channel actually used for each signal.
    sfreq_ : float
        The sampling rate the events were found at.
    """

    def __init__(
        self,
        ecg: Channel = "auto",
        ppg: Channel = "auto",
        veog: Channel = "auto",
        heog: Channel = "auto",
        r_method: Literal["neurokit", "mne"] = "neurokit",
        p_landmark: Literal["upstroke", "foot", "peak"] = "upstroke",
        min_rr: float = 0.3,
        snap: float = 0.01,
        pair: bool = True,
        pair_window: tuple[float, float] = (0.05, 0.6),
    ) -> None:
        self.ecg = ecg
        self.ppg = ppg
        self.veog = veog
        self.heog = heog
        self.r_method = r_method
        self.p_landmark = p_landmark
        self.min_rr = min_rr
        self.snap = snap
        self.pair = pair
        self.pair_window = pair_window

    def fit(self, raw: mne.io.BaseRaw) -> Self:
        """Find the events in ``raw``."""
        self.sfreq_ = raw.info["sfreq"]
        self.first_samp_ = raw.first_samp
        self.n_times_ = raw.n_times
        self.channels_ = {
            name: _channels.resolve(raw, getattr(self, name), default)
            for name, default in DEFAULTS.items()
        }
        kinds = [name for name in ("veog", "heog") if self.channels_[name] == "ica"]
        if kinds:
            self.channels_.update(_eog.ica_weights(raw, kinds))
        if (
            self.channels_["ecg"] is not None
            and np.ptp(_channels.data(raw, self.channels_["ecg"])) == 0
        ):
            mne.utils.warn(
                f"The ECG channel {self.channels_['ecg']} is flat; no R peaks were looked for."
            )
        elif self.channels_["ecg"] is not None:
            upright, cleaned, self.ecg_inverted_ = _ecg.prepare(
                raw, self.channels_["ecg"]
            )
            peaks = _ecg.find_r_peaks(
                raw, self.channels_["ecg"], cleaned, self.r_method
            )
            peaks = _ecg.drop_t_waves(cleaned, peaks, self.first_samp_, self.sfreq_)
            self.r_peaks_ = snap(upright, peaks, self.first_samp_, self._half())
            self.r_peaks_detected_ = self.r_peaks_.copy()
            self.r_shape_ = _ecg.beat_shape(
                cleaned, self.r_peaks_, self.first_samp_, self.sfreq_
            )
            self.r_accepted_, self.r_marked_ = np.zeros(0, int), np.zeros(0, int)
            odd = np.mean(self.r_shape_ < MIN_SHAPE)
            if odd > MAX_ODD_SHARE:
                mne.utils.warn(
                    f"{odd:.0%} of the R peaks in {self.channels_['ecg']} do not look like the average "
                    f"beat (correlation under {MIN_SHAPE}). Take a close look at "
                    f"physio.plot_epochs(raw, kinds='ecg'), which shows the flagged beats apart "
                    f"from the rest."
                )
        if self.channels_["ppg"] is not None:
            cleaned, self.ppg_inverted_ = _ppg.prepare(raw, self.channels_["ppg"])
            peaks = _ppg.find_pulses(cleaned, self.sfreq_, self.first_samp_)
            self.p_peaks_ = _ppg.landmarks(
                cleaned, peaks, self.first_samp_, self.sfreq_, self.p_landmark
            )
            self.p_peaks_detected_ = self.p_peaks_.copy()
            self.p_shape_ = _ppg.pulse_shape(
                cleaned, self.p_peaks_, self.first_samp_, self.sfreq_
            )
            self.p_accepted_, self.p_marked_ = np.zeros(0, int), np.zeros(0, int)
        if self.channels_["veog"] is not None:
            veog = _channels.data(raw, self.channels_["veog"])
            self.blink_peaks_, self.blinks_ = _eog.find_blinks(
                veog, self.sfreq_, self.first_samp_
            )
            self.blinks_detected_ = self.blinks_.copy()
            self.vertical_ = _eog.find_vertical(veog, self.sfreq_, self.first_samp_)
        if self.channels_["heog"] is not None:
            self.saccades_, self.saccade_direction_ = _eog.find_saccades(
                _channels.data(raw, self.channels_["heog"]),
                self.sfreq_,
                self.first_samp_,
            )
            self.saccades_detected_ = self.saccades_.copy()
        return self

    def _half(self):
        return round(self.snap * self.sfreq_)

    def _kinds(self):
        return [
            kind for kind, prefix in PREFIX.items() if hasattr(self, f"{prefix}_peaks_")
        ]

    def _spans(self):
        return [kind for kind, name in SPANS.items() if hasattr(self, f"{name}s_")]

    def _samples(self, kind, raw=None):
        """Event samples of ``kind``, at the sampling rate of ``raw`` if given."""
        samples = self._peaks(kind)
        return (
            samples
            if raw is None
            else np.round(samples * raw.info["sfreq"] / self.sfreq_).astype(int)
        )

    def _peaks(self, kind):
        if kind == "veog":
            return self.blink_peaks_
        if kind == "heog":
            return self.saccades_[:, 0]
        return getattr(self, f"{PREFIX[kind]}_peaks_")

    @property
    def r_times_(self) -> np.ndarray:
        """R peak times (s), as in ``raw.times``."""
        return (self.r_peaks_ - self.first_samp_) / self.sfreq_

    @property
    def p_times_(self) -> np.ndarray:
        """Pulse times (s), as in ``raw.times``."""
        return (self.p_peaks_ - self.first_samp_) / self.sfreq_

    @property
    def rr_(self) -> np.ndarray:
        """Time between R peaks (s)."""
        return np.diff(self.r_peaks_) / self.sfreq_

    @property
    def pairs_(self) -> np.ndarray:
        """For each R peak, the index of its pulse in ``p_peaks_``; -1 if it has none."""
        lo, hi = (round(s * self.sfreq_) for s in self.pair_window)
        return pair(self.r_peaks_, self.p_peaks_, lo, hi)

    @property
    def rp_delay_(self) -> np.ndarray:
        """Time (s) from each R peak to its pulse; NaN if it has none."""
        pairs = self.pairs_
        return np.where(
            pairs >= 0, (self.p_peaks_[pairs] - self.r_peaks_) / self.sfreq_, np.nan
        )

    def quality(
        self,
        window: int = 9,
        long: float = 1.6,
        short: float = 0.6,
        min_shape: float = MIN_SHAPE,
        epoch: tuple[float, float] = (-0.2, 0.6),
    ) -> dict[str, dict[str, Any]]:
        """How good the events are: which heartbeats and pulses look doubtful, and why.

        For R peaks and pulses, an event is flagged as

        - ``missed``: the gap after it is much longer than the gaps around it (``long`` times their
          median over ``window`` events), so an event in between was probably missed;
        - ``extra``: the gap is much shorter (``short`` times), so it is probably not a real event;
        - ``too_close``: the gap is shorter than ``min_rr``;
        - ``odd_shape``: it doesn't look like the average event (correlation under ``min_shape``);
        - ``marked``: you flagged it in ``review``.

        Events you accepted in ``review`` are never flagged. ``flagged`` lists them all. With a PPG,
        ``no_pulse`` / ``no_r`` are R peaks without a pulse and pulses without an R peak. With eye
        channels, ``veog`` / ``heog`` are events within ``epoch`` of a blink or a saccade. For blinks
        and saccades you get their number, rate and median duration.

        Returns a dict with one entry per signal ("ecg", "ppg", "veog", "heog").
        """
        paired = self.pair and len(self._kinds()) == 2
        minutes = self.n_times_ / self.sfreq_ / 60
        result: dict[str, dict[str, Any]] = {}
        for kind in self._kinds():
            samples = self._peaks(kind)
            checks = interval_flags(
                samples, self.sfreq_, self.min_rr, window, long, short
            )
            checks["odd_shape"] = samples[
                getattr(self, f"{PREFIX[kind]}_shape_") < min_shape
            ]
            accepted = getattr(self, f"{PREFIX[kind]}_accepted_", np.zeros(0, int))
            checks = {
                check: np.setdiff1d(flagged, accepted)
                for check, flagged in checks.items()
            }
            checks["marked"] = np.intersect1d(
                getattr(self, f"{PREFIX[kind]}_marked_", np.zeros(0, int)), samples
            )
            flagged = np.unique(np.concatenate(list(checks.values())))
            rate = (
                60 / np.median(np.diff(samples) / self.sfreq_)
                if len(samples) > 1
                else np.nan
            )
            result[kind] = dict(
                n=len(samples),
                rate=float(rate),
                **checks,
                flagged=flagged,
                fraction_flagged=len(flagged) / max(len(samples), 1),
            )
            eyes = {}
            if "veog" in self._spans():
                eyes["veog"] = _eog.overlapping(
                    samples,
                    np.vstack([self.blinks_, self.vertical_]),
                    self.sfreq_,
                    epoch,
                    0.0,
                )
            if "heog" in self._spans():
                eyes["heog"] = _eog.overlapping(
                    samples, self.saccades_, self.sfreq_, epoch, 0.0
                )
            if eyes:
                result[kind].update(eyes)
                result[kind]["fraction_eye_free"] = 1 - len(
                    np.unique(np.concatenate(list(eyes.values())))
                ) / max(len(samples), 1)
        if paired:
            pairs = self.pairs_
            result["ecg"]["no_pulse"] = np.setdiff1d(
                self.r_peaks_[pairs < 0], self.r_accepted_
            )
            result["ppg"]["no_r"] = np.setdiff1d(
                np.delete(self.p_peaks_, pairs[pairs >= 0]), self.p_accepted_
            )
            for kind, unpaired in (("ecg", "no_pulse"), ("ppg", "no_r")):
                result[kind]["fraction_paired"] = 1 - len(result[kind][unpaired]) / max(
                    result[kind]["n"], 1
                )
        for eye in self._spans():
            spans = getattr(self, f"{SPANS[eye]}s_")
            result[eye] = dict(
                n=len(spans),
                rate=float(len(spans) / minutes),
                duration=float(np.median(spans[:, 1] - spans[:, 0]) / self.sfreq_)
                if len(spans)
                else np.nan,
            )
            if eye == "heog":
                result[eye]["rising"] = int(np.sum(self.saccade_direction_ > 0))
                result[eye]["falling"] = int(np.sum(self.saccade_direction_ < 0))
        return result

    def get_events(
        self, raw: mne.io.BaseRaw | None = None, event_id: int = 999, kind: Kind = "ecg"
    ) -> np.ndarray:
        """The events as an MNE events array, e.g., for :class:`mne.Epochs`.

        ``kind`` is "ecg" (R peaks), "ppg" (pulses), "veog" (blink peaks) or "heog" (saccade starts).
        Give ``raw`` if it was resampled or cropped since ``fit``, so the events still line up.
        """
        samples = self._samples(kind, raw)
        if raw is not None:
            samples = samples[(samples >= raw.first_samp) & (samples <= raw.last_samp)]
        return np.column_stack(
            [samples, np.zeros(len(samples), int), np.full(len(samples), event_id)]
        )

    def get_metadata(
        self,
        kind: Literal["ecg", "ppg"] = "ecg",
        epoch: tuple[float, float] = (-0.2, 0.6),
    ) -> pd.DataFrame:
        """One row per R peak ("ecg") or pulse ("ppg"), for ``epochs.metadata``.

        The columns say when the event happened (``time``), the gaps before and after it, whether it
        is flagged and by which check (see ``quality``), whether you accepted or placed it by hand,
        and, where available, its pulse (``paired``, ``pulse_delay``) and any eye activity within
        ``epoch`` (``eye``: "none", "VEOG", "HEOG" or "both"). Then, e.g.,
        ``epochs["not flagged and eye == 'none'"]`` keeps the clean beats.
        """
        import pandas as pd

        if kind not in PREFIX:
            raise ValueError(
                f'kind must be "ecg" (R peaks) or "ppg" (pulses), got {kind!r}'
            )
        samples = self._peaks(kind)
        q = self.quality(epoch=epoch)[kind]
        intervals = np.diff(samples) / self.sfreq_
        table = dict(
            time=(samples - self.first_samp_) / self.sfreq_,
            interval_before=np.r_[np.nan, intervals],
            interval_after=np.r_[intervals, np.nan],
        )
        table["flagged"] = np.isin(samples, q["flagged"])
        for check in ("missed", "extra", "too_close", "odd_shape", "marked"):
            table[check] = np.isin(samples, q[check])
        table["accepted"] = np.isin(samples, getattr(self, f"{PREFIX[kind]}_accepted_"))
        table["edited"] = ~np.isin(
            samples, getattr(self, f"{PREFIX[kind]}_peaks_detected_")
        )
        if "fraction_paired" in q:
            table["paired"] = ~np.isin(
                samples, q["no_pulse" if kind == "ecg" else "no_r"]
            )
            if kind == "ecg":
                table["pulse_delay"] = self.rp_delay_
        if "fraction_eye_free" in q:
            veog, heog = (
                np.isin(samples, q.get("veog", [])),
                np.isin(samples, q.get("heog", [])),
            )
            table["eye"] = np.select(
                [veog & heog, veog, heog], ["both", "VEOG", "HEOG"], "none"
            )
        return pd.DataFrame(table)

    def to_annotations(self) -> mne.Annotations:
        """The events as MNE annotations: "R" and "P" for R peaks and pulses, "blink" and "saccade" spans."""
        marks = mne.Annotations([], [], [])
        for kind in self._kinds():
            marks.append(
                (self._peaks(kind) - self.first_samp_) / self.sfreq_,
                1 / self.sfreq_,
                LABELS[kind],
            )
        for eye in self._spans():
            spans = getattr(self, f"{SPANS[eye]}s_")
            marks.append(
                (spans[:, 0] - self.first_samp_) / self.sfreq_,
                (spans[:, 1] - spans[:, 0]) / self.sfreq_,
                SPANS[eye],
            )
        return marks

    def _shown(
        self, raw, kinds=None, conditions=None, spans=None, detection_signals=False
    ):
        kinds = kinds or self._kinds() + self._spans()
        quality = self.quality()
        events = {}
        for kind in self._kinds():
            if kind not in kinds:
                continue
            q = quality[kind]
            peaks = self._peaks(kind)
            events[LABELS[kind]] = (
                peaks[_within(peaks, spans)],
                np.concatenate(
                    [q["flagged"], q.get("no_pulse", []), q.get("no_r", [])]
                ),
            )
        eyes = {name: self.channels_[name] for name in ("veog", "heog")}
        shown = _channels.add_proxies(raw.copy(), eyes)
        if conditions is not None:
            keep = np.isin(shown.annotations.description, conditions)
            shown.set_annotations(shown.annotations[keep])
        if detection_signals and self.channels_["ecg"] is not None and "ecg" in kinds:
            _, cleaned, inverted = _ecg.prepare(raw, self.channels_["ecg"])
            name = f"{_channels.label(self.channels_['ecg'])} cleaned"
            shown = _channels.add_signals(
                shown, {name: -cleaned if inverted else cleaned}, "ecg"
            )
        if detection_signals:
            views = {}
            for name, spec in eyes.items():
                if spec is not None and name in kinds:
                    view, suffix = _eog.detection_view(
                        _channels.data(raw, spec), self.sfreq_, name
                    )
                    views[f"{_channels.proxy_label(name, spec)} {suffix}"] = view
            shown = _channels.add_signals(shown, views)
        annotations.add_events(shown, events)
        eye_spans = {}
        for eye in self._spans():
            if eye in kinds:
                found = getattr(self, f"{SPANS[eye]}s_")
                eye_spans[SPANS[eye]] = found[_within(found[:, 0], spans)]
        return annotations.add_spans(shown, eye_spans)

    def review(
        self,
        raw: mne.io.BaseRaw,
        kinds: Kind | Sequence[Kind] | None = None,
        conditions: Sequence[str] | None = None,
        start: float | None = None,
        duration: float = 5.0,
        detection_signals: bool = False,
        **kwargs: Any,
    ) -> Self:
        """Open the recording in the browser to check and fix the events.

        Press "a" to edit. Drag an event to move it, right-click it to delete it, or drag on empty
        space to add one. Ctrl + drag moves a span instead of resizing it. Middle-click an "R" to
        flag it as doubtful ("R?"), or middle-click an "R?" to accept it. Close the window when you
        are done: your changes are kept, and moved or added R peaks and pulses jump to the nearest
        peak.

        ``raw`` must be the recording you fitted. ``conditions`` shows only parts of it, e.g.,
        ``["rest", "task"]``: only their events are shown, the rest is shaded as "outside" and left
        as it was, and other annotations, e.g., triggers, are hidden. ``kinds`` shows and changes only
        some events and their channels, e.g., ``"ecg"`` for the ECG and its R peaks alone. ``detection_signals=True``
        adds the signals the detectors look at: the cleaned ECG and the filtered eye signals. Other options go to ``raw.plot``.
        """
        if raw.info["sfreq"] != self.sfreq_ or raw.first_samp != self.first_samp_:
            raise ValueError(
                "review needs the recording the events were found in, not resampled or cropped; "
                "use conditions=... to look at parts of it"
            )
        spans = None if conditions is None else annotations.get_spans(raw, conditions)
        chosen = selected(kinds, self._kinds() + self._spans())
        shown = self._shown(raw, chosen, conditions, spans, detection_signals)
        if spans is not None:
            outside = np.column_stack(
                [np.r_[raw.first_samp, spans[:, 1]], np.r_[spans[:, 0], raw.last_samp]]
            )
            annotations.add_spans(
                shown, {"outside": outside[outside[:, 1] > outside[:, 0]]}
            )
            start = (
                (spans[0, 0] - raw.first_samp) / self.sfreq_ if start is None else start
            )
        first = []
        for name in ("ecg", "ppg", "veog", "heog"):
            spec = self.channels_[name]
            if spec is not None and name in chosen:
                label = (
                    _channels.label(spec)
                    if name in ("ecg", "ppg")
                    else _channels.proxy_label(name, spec)
                )
                first += [label] + [
                    ch for ch in shown.ch_names if ch.startswith(f"{label} ")
                ]
        if kinds is not None:
            kwargs.setdefault("order", [shown.ch_names.index(name) for name in first])
            kwargs.setdefault("n_channels", len(first))
        before = {
            kind: annotations.read_flags(shown, LABELS[kind])
            for kind in self._kinds()
            if kind in chosen
        }
        was_enabled = [feature.is_enabled() for feature in browser.FEATURES]
        browser.enable()
        try:
            browser.browse(
                shown,
                first=first,
                block=True,
                start=start or 0.0,
                duration=duration,
                **kwargs,
            )
        finally:
            for feature, enabled in zip(browser.FEATURES, was_enabled):
                if not enabled:
                    feature.disable()
        for kind, shown_before in before.items():
            samples, flagged = annotations.read_flags(shown, LABELS[kind])
            edited = _within(samples, spans)
            self._read_hand_flags(
                kind, shown_before, (samples[edited], flagged[edited])
            )
        if "ecg" in before:
            upright, cleaned, _ = _ecg.prepare(raw, self.channels_["ecg"])
            self.r_peaks_ = _merge(
                self.r_peaks_, self._read(shown, "ecg", upright), spans
            )
            self.r_shape_ = _ecg.beat_shape(
                cleaned, self.r_peaks_, self.first_samp_, self.sfreq_
            )
        if "ppg" in before:
            cleaned, _ = _ppg.prepare(raw, self.channels_["ppg"])
            self.p_peaks_ = _merge(
                self.p_peaks_,
                self._read(
                    shown, "ppg", _ppg.landmark_signal(cleaned, self.p_landmark)
                ),
                spans,
            )
            self.p_shape_ = _ppg.pulse_shape(
                cleaned, self.p_peaks_, self.first_samp_, self.sfreq_
            )
        if "veog" in chosen:
            self.blinks_ = _merge(
                self.blinks_, annotations.read_spans(shown, "blink"), spans
            )
            filtered, _ = _eog.blink_signal(
                _channels.data(raw, self.channels_["veog"]), self.sfreq_
            )
            self.blink_peaks_ = _eog.blink_peaks(
                filtered, self.blinks_, self.first_samp_
            )
        if "heog" in chosen:
            self.saccades_ = _merge(
                self.saccades_, annotations.read_spans(shown, "saccade"), spans
            )
            velocity = _eog.eye_velocity(
                _channels.data(raw, self.channels_["heog"]), self.sfreq_
            )[1]
            self.saccade_direction_ = _eog.saccade_direction(
                velocity, self.saccades_, self.first_samp_
            )
        return self

    def _read_hand_flags(self, kind, before, after):
        """Beats you switched in the browser: "R?" to "R" accepted, "R" to "R?" flagged."""
        shown = dict(zip(*before))
        accepted, marked = (
            set(getattr(self, f"{PREFIX[kind]}_accepted_")),
            set(getattr(self, f"{PREFIX[kind]}_marked_")),
        )
        for sample, flagged in zip(*after):
            if sample in shown and shown[sample] != flagged:
                (marked if flagged else accepted).add(sample)
                (accepted if flagged else marked).discard(sample)
        setattr(self, f"{PREFIX[kind]}_accepted_", np.array(sorted(accepted), int))
        setattr(self, f"{PREFIX[kind]}_marked_", np.array(sorted(marked), int))

    def _read(self, shown, kind, signal):
        placed = annotations.read_events(shown, LABELS[kind])
        kept = np.isin(placed, self._peaks(kind))
        return np.union1d(
            placed[kept], snap(signal, placed[~kept], self.first_samp_, self._half())
        )

    def save(self, fname: str | Path, overwrite: bool = False) -> None:
        """Save the settings and all events, edits included, to a JSON file; read it with :func:`read_physio`."""
        fname = Path(fname)
        if fname.exists() and not overwrite:
            raise FileExistsError(f"{fname} exists, use overwrite=True")
        listed = lambda spec: list(spec) if isinstance(spec, tuple) else spec
        state = dict(
            settings=dict(
                ecg=listed(self.ecg),
                ppg=listed(self.ppg),
                veog=listed(self.veog),
                heog=listed(self.heog),
                r_method=self.r_method,
                p_landmark=self.p_landmark,
                min_rr=self.min_rr,
                snap=self.snap,
                pair=self.pair,
                pair_window=list(self.pair_window),
            ),
            channels={name: listed(spec) for name, spec in self.channels_.items()},
            sfreq=float(self.sfreq_),
            first_samp=int(self.first_samp_),
            n_times=int(self.n_times_),
        )
        for name in ("ecg_inverted", "ppg_inverted"):
            if hasattr(self, f"{name}_"):
                state[name] = bool(getattr(self, f"{name}_"))
        for kind in self._kinds():
            for name in ("peaks", "peaks_detected", "shape", "accepted", "marked"):
                state[f"{PREFIX[kind]}_{name}"] = getattr(
                    self, f"{PREFIX[kind]}_{name}_"
                ).tolist()
        for name in (
            "blinks",
            "blinks_detected",
            "blink_peaks",
            "vertical",
            "saccades",
            "saccades_detected",
            "saccade_direction",
        ):
            if hasattr(self, f"{name}_"):
                state[name] = getattr(self, f"{name}_").tolist()
        fname.write_text(json.dumps(state, indent=1))

    def find_ica_components(
        self,
        ica: mne.preprocessing.ICA,
        raw: mne.io.BaseRaw,
        kinds: Literal["veog", "heog"]
        | Sequence[Literal["veog", "heog"]]
        | None = None,
        n_components: int = 1,
        tmin: float = -0.5,
        tmax: float = 0.5,
    ) -> dict[str, tuple[list[int], np.ndarray]]:
        """Find the ICA components of the blinks ("veog") and the saccades ("heog").

        Uses MNE's :meth:`~mne.preprocessing.ICA.find_bads_eog` around the blinks and saccades found
        here, and picks the ``n_components`` best for each. Filter ``raw`` to 1-10 Hz first, like
        the data MNE scores against, or slow drifts can pick the wrong component.

        Returns ``{"veog": (indices, scores), "heog": ...}`` and also stores the indices in
        ``ica.labels_["VEOG"]`` and ``ica.labels_["HEOG"]``, so ``ica.exclude = ica.labels_["VEOG"]``.
        """
        chosen = selected(kinds, self._spans())
        names = {
            kind: _channels.proxy_label(kind, self.channels_[kind]) for kind in chosen
        }
        missing = {
            kind: self.channels_[kind]
            for kind in chosen
            if names[kind] not in raw.ch_names
        }
        if missing:
            raw = _channels.add_proxies(raw.copy().load_data(), missing)
        events = []
        for code, kind in enumerate(chosen, 1):
            samples = self._peaks(kind)
            samples = samples[
                (samples + tmin * self.sfreq_ >= raw.first_samp)
                & (samples + tmax * self.sfreq_ <= raw.last_samp)
            ]
            events.append(
                np.column_stack(
                    [samples, np.zeros_like(samples), np.full_like(samples, code)]
                )
            )
        events = np.concatenate(events)
        events = events[np.argsort(events[:, 0], kind="stable")]
        epochs = mne.Epochs(
            raw,
            events,
            dict(zip(chosen, range(1, len(chosen) + 1))),
            tmin,
            tmax,
            baseline=None,
            # MNE's hints leave out lists for picks, which its docs allow, and allow
            # ch_names to be None, which it is not once the ICA is fitted
            picks=[*ica.ch_names, *names.values()],  # pyrefly: ignore[bad-argument-type, not-iterable]
            preload=True,
            event_repeated="drop",
            verbose=False,
        )
        found: dict[str, tuple[list[int], np.ndarray]] = {}
        for kind in chosen:
            _, scores = ica.find_bads_eog(
                epochs[kind], ch_name=names[kind], verbose=False
            )
            scores = np.asarray(scores).ravel()
            indices = [int(k) for k in np.argsort(-np.abs(scores))[:n_components]]
            ica.labels_[kind.upper()] = indices
            found[kind] = (indices, scores)
        return found

    def plot_intervals(
        self, kinds: Kind | Sequence[Kind] | None = None, show: bool = True
    ) -> Figure:
        """Plot the time between heartbeats (and between pulses) over the recording, flagged ones marked."""
        return _plotting.intervals(self, kinds, show)

    def plot_epochs(
        self,
        raw: mne.io.BaseRaw,
        kinds: Kind | Sequence[Kind] | None = None,
        tmin: float = -0.3,
        tmax: float = 0.6,
        show: bool = True,
    ) -> Figure:
        """Plot each signal around its events: every event on the left, the flagged ones on the right.

        Handy to see whether the detection worked: the events should look alike.
        """
        return _plotting.epochs(self, raw, tmin, tmax, kinds, show)

    def report(self) -> None:
        """Print a short summary: how many events, how many flagged and why, and what you edited."""
        print_report(self)

    def __repr__(self):
        return summary(self)


def read_physio(fname: str | Path) -> PhysioSignals:
    """Read a ``PhysioSignals`` saved with ``save``."""
    state = json.loads(Path(fname).read_text())
    spec = lambda value: tuple(value) if isinstance(value, list) else value
    settings: dict[str, Any] = {
        name: spec(value) for name, value in state["settings"].items()
    }
    settings["pair_window"] = tuple(state["settings"]["pair_window"])
    physio = PhysioSignals(**settings)
    physio.sfreq_, physio.first_samp_, physio.n_times_ = (
        state["sfreq"],
        state["first_samp"],
        state["n_times"],
    )
    physio.channels_ = {name: spec(value) for name, value in state["channels"].items()}
    for name in ("ecg_inverted", "ppg_inverted"):
        if name in state:
            setattr(physio, f"{name}_", state[name])
    for kind in ("r", "p"):
        if f"{kind}_peaks" in state:
            setattr(physio, f"{kind}_peaks_", np.array(state[f"{kind}_peaks"], int))
            setattr(
                physio,
                f"{kind}_peaks_detected_",
                np.array(state[f"{kind}_peaks_detected"], int),
            )
            setattr(physio, f"{kind}_shape_", np.array(state[f"{kind}_shape"], float))
            for name in ("accepted", "marked"):
                setattr(
                    physio,
                    f"{kind}_{name}_",
                    np.array(state.get(f"{kind}_{name}", []), int),
                )
    for name in (
        "blinks",
        "blinks_detected",
        "vertical",
        "saccades",
        "saccades_detected",
    ):
        if name in state:
            setattr(physio, f"{name}_", np.array(state[name], int).reshape(-1, 2))
    for name in ("blink_peaks", "saccade_direction"):
        if name in state:
            setattr(physio, f"{name}_", np.array(state[name], int))
    return physio


def _within(samples, spans):
    """Whether each sample falls in one of the ``spans``; all True without spans."""
    if spans is None:
        return np.ones(len(samples), bool)
    spans = spans[np.argsort(spans[:, 0])]
    reach = np.maximum.accumulate(spans[:, 1])
    k = np.searchsorted(spans[:, 0], samples, side="right") - 1
    return (k >= 0) & (samples <= reach[np.maximum(k, 0)])


def _merge(old, new, spans):
    """The ``new`` events inside the ``spans`` and the ``old`` events outside them, in order."""
    onset = lambda events: events if events.ndim == 1 else events[:, 0]
    merged = np.concatenate(
        [old[~_within(onset(old), spans)], new[_within(onset(new), spans)]]
    )
    return merged[np.argsort(onset(merged), kind="stable")]
