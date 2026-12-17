import mne
import numpy as np
import pytest

from mnez.annotations import (
    add_events,
    add_spans,
    annotate_spans,
    crop_spans,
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
    annotate_spans(raw, "rest", start="S 99", stop="S 98")
    np.testing.assert_allclose(_spans(raw, "rest"), [[2, 10]])
    for count, expected in [(1, [[31, 5]]), (-1, [[40, 5]])]:
        annotate_spans(
            raw,
            f"task{count}",
            start=["S 3", "S 1"],
            stop=["S 13", "S 14"],
            within="task_block",
            count=count,
        )
        np.testing.assert_allclose(_spans(raw, f"task{count}"), expected)


def test_annotate_spans_reused_start():
    raw = _recording([(1, 5), (5, 5), (8, 15), (20, 11), (30, 5), (35, 15)])
    with pytest.warns(RuntimeWarning, match="Skipped 1 S5 with no S11"):
        annotate_spans(raw, "experiment", start="S5", stop="S11")
    np.testing.assert_allclose(_spans(raw, "experiment"), [[1, 19]])


def test_annotate_spans_min_duration():
    raw = _recording([(1, 1), (3, 2), (10, 1), (40, 2), (50, 1), (52, 2)])
    annotate_spans(raw, "rest", start="S1", stop="S2", min_duration=10, count=1)
    np.testing.assert_allclose(_spans(raw, "rest"), [[10, 30]])
    with pytest.raises(ValueError, match="at least 60 s"):
        annotate_spans(raw, "long", start="S1", stop="S2", min_duration=60)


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


def test_get_and_crop_spans():
    raw = _recording([(1, 1), (8, 2), (20, 1), (25, 2)])
    annotate_spans(raw, "rest", start="S1", stop="S2")
    np.testing.assert_array_equal(get_spans(raw, ["rest"]), [[350, 1050], [2250, 2750]])
    with pytest.raises(ValueError, match="no annotation"):
        get_spans(raw, ["task"])
    pieces = crop_spans(raw, ["rest"])
    assert [(p.first_samp, p.n_times) for p in pieces] == [(350, 700), (2250, 500)]
    padded = crop_spans(raw, ["rest"], pad=2)
    assert [(p.first_samp, p.n_times) for p in padded] == [(250, 1000), (2050, 900)]
    (back,) = crop_spans(padded[1], ["rest"])
    assert (back.first_samp, back.n_times) == (2250, 500)
    raw.annotations.append(
        np.array([7, 18.5]) + raw.first_time, [4, 1], ["BAD_a", "BAD_b"]
    )
    raw.apply_function(lambda x: np.arange(len(x)))
    joined = crop_spans(raw, ["rest"], pad=1, concatenate=True)
    expected = mne.concatenate_raws(crop_spans(raw, ["rest"], pad=1))
    assert joined.first_samp == expected.first_samp
    np.testing.assert_array_equal(joined.get_data(), expected.get_data())
    for key in ["onset", "duration", "description"]:
        np.testing.assert_array_equal(
            getattr(joined.annotations, key), getattr(expected.annotations, key)
        )


def test_crop_spans_without_date():
    raw = mne.io.RawArray(
        np.arange(10000.0)[None], mne.create_info(["A"], 100.0, "eeg"), first_samp=300
    )
    raw.set_annotations(mne.Annotations([10.0, 40.0], [2.0, 1.0], ["rest", "BAD_x"]))
    (piece,) = crop_spans(raw, ["rest"], pad=1)
    joined = crop_spans(raw, ["rest"], pad=1, concatenate=True)
    np.testing.assert_allclose(joined.annotations.onset, piece.annotations.onset)
    assert (piece.first_samp, piece.n_times) == (1200, 400)
    assert piece.get_data()[0, 0] == 900
    np.testing.assert_allclose(piece.annotations.onset, raw.annotations.onset[:1])


def test_events_and_spans_round_trip():
    raw = _recording([(1, 5)])
    shown = add_events(raw.copy(), {"R": (np.array([400, 700, 900]), np.array([700]))})
    assert add_spans(shown, {"blink": np.array([[500, 560]])}) is shown
    np.testing.assert_array_equal(read_events(shown, "R"), [400, 700, 900])
    np.testing.assert_array_equal(read_flags(shown, "R")[1], [False, True, False])
    np.testing.assert_array_equal(read_spans(shown, "blink"), [[500, 560]])
    assert len(raw.annotations) == 1
