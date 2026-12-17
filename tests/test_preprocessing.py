import mne
import numpy as np
import pytest

from mnez.preprocessing import (
    annotate_muscle,
    annotate_ptp,
    find_bad_channels,
    mark_bad_channels,
    set_average_reference,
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


def test_annotate_ptp():
    raw = _recording([(1, 5)])
    raw._data[0, 1050] = 5e-3
    raw._data[1, 3050] = 5e-3
    raw.info["bads"] = ["B"]
    annotate_ptp(raw, dict(eeg=1e-3), pad=0.5, l_freq=1.0)
    np.testing.assert_allclose(_spans(raw, "BAD_amplitude"), [[9.5, 2]])
    assert np.all(raw._data[0, :1000] == 0)


def test_set_average_reference():
    montage = mne.channels.make_standard_montage("colin27_1020")
    raw = mne.io.RawArray(
        np.random.default_rng(0).standard_normal((3, 1000)) * 1e-6,
        mne.create_info(["Cz", "C3", "C4"], 100.0, "eeg"),
    )
    raw.info["bads"] = ["C4"]
    with pytest.raises(ValueError, match="montage"):
        set_average_reference(raw.copy(), online="FCz")
    referenced = set_average_reference(raw, online="FCz", montage=montage)
    assert referenced is raw and raw.ch_names == ["Cz", "C3", "C4", "FCz"]
    np.testing.assert_allclose(
        raw.get_data(picks=["Cz", "C3", "FCz"]).sum(0), 0, atol=1e-18
    )
    assert (
        np.isfinite(raw.info["chs"][3]["loc"][:3]).all()
        and raw.info["chs"][3]["loc"][:3].any()
    )
    set_average_reference(raw, online="FCz")
    assert raw.ch_names.count("FCz") == 1


def test_find_bad_channels(raw):
    eeg = raw.copy().load_data().pick("eeg")
    rng = np.random.default_rng(0)
    shared = rng.standard_normal(eeg.n_times) * 20e-6
    data = shared + rng.standard_normal(eeg.get_data().shape) * 2e-6
    data[3] = 0
    data[10] *= 50
    half = eeg.n_times // 2
    data[20, half:] = rng.standard_normal(eeg.n_times - half) * 20e-6
    names = eeg.ch_names
    noisy = mne.io.RawArray(data, eeg.info, verbose=False)
    assert find_bad_channels(noisy) == sorted([names[3], names[10], names[20]])
    assert find_bad_channels(noisy, deviation=False) == sorted([names[3], names[20]])
    noisy.set_annotations(mne.Annotations([0], [eeg.times[half]], "rest"))
    assert mark_bad_channels(noisy, within="rest", sfreq=125) is noisy
    assert noisy.info["bads"] == sorted([names[3], names[10]])
    assert mark_bad_channels(noisy).info["bads"] == sorted(
        [names[3], names[10], names[20]]
    )


def test_annotate_muscle():
    rng = np.random.default_rng(0)
    sfreq = 500.0
    data = rng.standard_normal((4, int(60 * sfreq))) * 1e-6
    burst = 50e-6 * np.sin(2 * np.pi * 125 * np.arange(int(sfreq)) / sfreq)
    for start in (10, 40):
        data[:, int(start * sfreq) : int((start + 1) * sfreq)] += burst
    raw = mne.io.RawArray(data, mne.create_info(4, sfreq, "eeg"), verbose=False)
    raw.set_annotations(mne.Annotations([0], [30], "task"))
    annotate_muscle(raw, within="task", ch_type="eeg")
    muscle = raw.annotations[raw.annotations.description == "BAD_muscle"]
    assert len(muscle) == 1 and 9 < muscle.onset[0] < 11
    raw.annotations.delete(np.flatnonzero(raw.annotations.description == "BAD_muscle"))
    annotate_muscle(raw, ch_type="eeg")
    muscle = raw.annotations[raw.annotations.description == "BAD_muscle"]
    assert len(muscle) == 2 and 39 < muscle.onset[1] < 41
