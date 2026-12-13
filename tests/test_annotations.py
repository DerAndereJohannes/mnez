import mne
import numpy as np
import pytest

from mnez.annotations import (
    add_events,
    add_spans,
    annotate_spans,
    get_spans,
    read_events,
    read_flags,
    read_spans,
)


def _recording(triggers):
    raw = mne.io.RawArray(
        np.zeros((2, 100 * 100)),
        mne.create_info(["A", "B"], 100.0, "eeg"),
        first_samp=250,
    )
    raw.set_meas_date(0)
    onsets, names = zip(*triggers)
    raw.set_annotations(
        mne.Annotations(
            np.array(onsets) + raw.first_time,
            0,
            [f"Stimulus/S{n:>3}" for n in names],
            orig_time=raw.info["meas_date"],
        )
    )
    return raw


def _spans(raw, name):
    match = raw.annotations.description == name
    return np.column_stack(
        [raw.annotations.onset[match], raw.annotations.duration[match]]
    ) - [raw.first_time, 0]


def test_annotate_spans():
    raw = _recording(
        [
            (1, 10),
            (2, 1),
            (12, 2),
            (20, 11),
            (30, 20),
            (31, 3),
            (36, 13),
            (40, 1),
            (45, 14),
            (50, 21),
        ]
    )
    annotate_spans(raw, "experiment", start="S 10", stop="S11")
    annotate_spans(raw, "rest", start="S  1", stop="S 2", within="experiment")
    annotate_spans(raw, "task_block", start="S 20", stop="S 21")
    annotate_spans(
        raw, "task", start=["S 3", "S 1"], stop=["S 13", "S 14"], within="task_block"
    )
    np.testing.assert_allclose(_spans(raw, "rest"), [[2, 10]])
    np.testing.assert_allclose(_spans(raw, "task"), [[31, 5], [40, 5]])


def test_annotate_spans_reused_start():
    raw = _recording([(1, 5), (5, 5), (8, 15), (20, 11), (30, 5), (35, 15)])
    with pytest.warns(RuntimeWarning, match="Skipped 1 S5 with no S11"):
        annotate_spans(raw, "experiment", start="S5", stop="S11")
    np.testing.assert_allclose(_spans(raw, "experiment"), [[1, 19]])


@pytest.mark.parametrize(
    "triggers, within, match",
    [
        ([(2, 1)], None, "No S  1 followed by S  2"),
        ([(2, 7)], None, "No S  1"),
        ([(2, 1), (12, 2)], "experiment", "no annotation 'experiment'"),
    ],
)
def test_annotate_spans_errors(triggers, within, match):
    with pytest.raises(ValueError, match=match):
        annotate_spans(
            _recording(triggers), "rest", start="S  1", stop="S  2", within=within
        )


def test_get_spans():
    raw = _recording([(1, 1), (8, 2), (20, 1), (25, 2)])
    annotate_spans(raw, "rest", start="S1", stop="S2")
    np.testing.assert_array_equal(get_spans(raw, ["rest"]), [[350, 1050], [2250, 2750]])
    with pytest.raises(ValueError, match="no annotation"):
        get_spans(raw, ["task"])


def test_events_and_spans_round_trip():
    raw = _recording([(1, 5)])
    shown = add_events(raw.copy(), {"R": (np.array([400, 700, 900]), np.array([700]))})
    assert add_spans(shown, {"blink": np.array([[500, 560]])}) is shown
    np.testing.assert_array_equal(read_events(shown, "R"), [400, 700, 900])
    np.testing.assert_array_equal(read_flags(shown, "R")[1], [False, True, False])
    np.testing.assert_array_equal(read_spans(shown, "blink"), [[500, 560]])
    assert len(raw.annotations) == 1
