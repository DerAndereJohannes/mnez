import mne
import numpy as np
import pandas as pd
import pytest

import mnez


def test_create_hep_epochs(raw, physio):
    resampled = raw.copy().resample(250)
    epochs = mnez.hep.create_hep_epochs(resampled, physio, tmax=0.4)
    assert len(epochs.metadata) == len(epochs.events)
    assert epochs.baseline is None
    np.testing.assert_allclose(
        epochs.metadata.time,
        (epochs.events[:, 0] - resampled.first_samp) / 250,
        atol=0.004,
    )


def _with_conditions(raw):
    onset = np.array([5, 25, 40]) + raw.first_time
    spans = mne.Annotations(
        onset,
        [15, 10, 15],
        ["rest", "task", "task"],
        orig_time=raw.annotations.orig_time,
    )
    return raw.copy().set_annotations(spans)


def test_conditions(raw, physio):
    shown = _with_conditions(raw)
    epochs = mnez.hep.create_hep_epochs(
        shown, physio, conditions=["rest", "task"], preload=True
    )
    assert epochs.event_id == {"rest/R": 1, "task/R": 2}
    times = epochs.metadata.time
    assert len(epochs["R"]) == len(epochs)
    assert times[epochs.events[:, 2] == 1].between(5, 20).all()
    assert (
        times[epochs.events[:, 2] == 2].between(25, 35)
        | times[epochs.events[:, 2] == 2].between(40, 55)
    ).all()
    assert len(epochs["rest"]) + len(epochs["task"]) == len(epochs)
    assert len(epochs.events) < len(mnez.hep.create_hep_epochs(raw, physio).events)
    with pytest.raises(ValueError, match="no annotation"):
        mnez.hep.create_hep_epochs(shown, physio, conditions=["sleep"])


def test_surrogates(raw, physio):
    shown = _with_conditions(raw)
    surrogates, ci = mnez.hep.make_surrogate_events(
        shown, physio, n=20, conditions=["rest", "task"], seed=0
    )
    again, _ = mnez.hep.make_surrogate_events(
        shown, physio, n=20, conditions=["rest", "task"], seed=0
    )
    assert len(surrogates) == 20
    np.testing.assert_array_equal(surrogates[0], again[0])
    for events in surrogates:
        assert np.all(np.diff(events[:, 0]) > 0)
        assert set(events[:, 2]) == {1, 2}
        assert raw.first_samp <= events[0, 0] and events[-1, 0] <= raw.last_samp
    assert ci(np.random.default_rng(0).normal(size=(50, 10))).shape == (2, 10)


@pytest.mark.parametrize(
    "function", [mnez.hep.create_hep_epochs, mnez.hep.make_surrogate_events]
)
def test_wrong_kind(raw, physio, function):
    with pytest.raises(ValueError, match="kind"):
        function(raw, physio, kind="eog")


def test_create_epochs(raw, physio):
    shown = _with_conditions(raw)
    blinks = physio.blink_peaks_
    metadata = pd.DataFrame(dict(blink=np.arange(len(blinks))))
    epochs = mnez.epochs.create_epochs(
        shown,
        blinks,
        event_id="blink",
        conditions=["rest", "task"],
        metadata=metadata,
        preload=True,
    )
    assert set(epochs.event_id) <= {"rest/blink", "task/blink"}
    assert len(epochs["blink"]) == len(epochs) == len(epochs.metadata)
    times = (blinks[epochs.metadata.blink] - raw.first_samp) / raw.info["sfreq"]
    rest = epochs.events[:, 2] == epochs.event_id["rest/blink"]
    in_rest = (times >= 5) & (times <= 20)
    assert in_rest[rest].all() and not in_rest[~rest].any()
    whole = mnez.epochs.create_epochs(raw, blinks, event_id="blink")
    assert whole.event_id == {"blink": 1} and len(whole.events) == len(blinks)


def test_create_epochs_with_several_stimuli(raw):
    shown = _with_conditions(raw)
    samples = raw.first_samp + (np.arange(2, 58, 2) * raw.info["sfreq"]).astype(int)
    codes = np.resize([1, 2, 3, 4], len(samples))
    events = np.column_stack([samples, np.zeros(len(samples), int), codes])
    event_id = {"A": 1, "B": 2, "C": 3, "D": 4}
    epochs = mnez.epochs.create_epochs(
        shown, events, event_id=event_id, conditions=["rest", "task"], preload=True
    )
    times = (epochs.events[:, 0] - raw.first_samp) / raw.info["sfreq"]
    assert set(epochs.event_id) == {
        f"{p}/{s}" for p in ("rest", "task") for s in "ABCD"
    }
    assert (
        (times[epochs["rest"].selection] >= 5) & (times[epochs["rest"].selection] <= 20)
    ).all()
    for stim, code in event_id.items():
        assert (codes[np.isin(samples, epochs[stim].events[:, 0])] == code).all()
    assert len(epochs["rest/A"]) == len(epochs["A/rest"]) > 0
    whole = mnez.epochs.create_epochs(raw, events, event_id=event_id)
    assert whole.event_id == {"A": 1, "B": 2, "C": 3, "D": 4} and len(
        whole.events
    ) == len(events)
    with pytest.raises(TypeError, match="event_id is a dict"):
        mnez.epochs.create_epochs(raw, events, event_id="A")
    with pytest.raises(TypeError, match="event_id is a name"):
        mnez.epochs.create_epochs(raw, samples, event_id=event_id)
