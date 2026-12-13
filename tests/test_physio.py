import mne
import numpy as np
import pytest

import mnez
from mnez.physio import _eog as eog


def test_fit(physio):
    assert 50 < 60 / np.median(physio.rr_) < 100
    assert np.all(np.diff(physio.r_peaks_) > 0)
    assert np.nanmedian(physio.rp_delay_) > 0.1
    assert len(physio.blinks_) and len(physio.saccades_)


def test_events_and_metadata(physio, raw):
    events = physio.get_events(raw)
    metadata = physio.get_metadata("ecg")
    assert len(events) == len(metadata) == len(physio.r_peaks_)
    assert set(metadata.eye) <= {"none", "VEOG", "HEOG", "both"}
    assert len(physio.to_annotations()) == len(physio.r_peaks_) + len(
        physio.p_peaks_
    ) + len(physio.blinks_) + len(physio.saccades_)


def test_save_and_read(physio, tmp_path):
    physio.save(tmp_path / "physio.json")
    read = mnez.physio.read_physio(tmp_path / "physio.json")
    for name in ("r_peaks_", "p_peaks_", "blinks_", "saccades_"):
        np.testing.assert_array_equal(getattr(read, name), getattr(physio, name))
    assert read.quality()["ecg"]["n"] == physio.quality()["ecg"]["n"]


def test_ecg_without_heartbeat_warns(raw):
    noise = raw.copy().crop(0, 30)
    noise._data[noise.ch_names.index("ECG")] = np.random.default_rng(0).normal(
        0, 1e-5, noise.n_times
    )
    with pytest.warns(RuntimeWarning, match="do not look like the average beat"):
        mnez.physio.PhysioSignals(ecg="ECG", ppg=None, veog=None, heog=None).fit(noise)
    noise._data[noise.ch_names.index("ECG")] = 0.0
    with pytest.warns(RuntimeWarning, match="flat"):
        physio = mnez.physio.PhysioSignals(
            ecg="ECG", ppg=None, veog=None, heog=None
        ).fit(noise)
    assert not hasattr(physio, "r_peaks_")


def test_drop_t_waves():
    sfreq = 250
    times = np.arange(10 * sfreq) / sfreq
    signal = np.zeros_like(times)
    beats = np.arange(sfreq // 2, len(times) - sfreq, sfreq)
    for beat in beats:
        signal += np.exp(-(((times - times[beat]) / 0.01) ** 2)) + 0.8 * np.exp(
            -(((times - times[beat] - 0.3) / 0.06) ** 2)
        )
    peaks = np.sort(np.r_[beats, beats + int(0.3 * sfreq)]) + 100
    kept = mnez.physio._ecg.drop_t_waves(signal, peaks, 100, sfreq)
    np.testing.assert_array_equal(kept, beats + 100)


def test_hand_flags(physio, tmp_path):
    hand = mnez.physio.read_physio(_saved(physio, tmp_path))
    hand.r_shape_[5] = 0.0
    odd, clean = hand.r_peaks_[5], hand.r_peaks_[10]
    assert (
        odd in hand.quality()["ecg"]["odd_shape"]
        and clean not in hand.quality()["ecg"]["flagged"]
    )
    hand.r_accepted_, hand.r_marked_ = np.array([odd]), np.array([clean])
    quality = hand.quality()["ecg"]
    assert (
        odd not in quality["flagged"]
        and clean in quality["marked"]
        and clean in quality["flagged"]
    )
    metadata = hand.get_metadata("ecg").set_index(hand.r_peaks_)
    assert (
        metadata.loc[odd, "accepted"]
        and not metadata.loc[odd, "flagged"]
        and metadata.loc[clean, "marked"]
    )
    read = mnez.physio.read_physio(_saved(hand, tmp_path))
    np.testing.assert_array_equal(read.r_accepted_, [odd])
    np.testing.assert_array_equal(read.r_marked_, [clean])


def _saved(physio, tmp_path):
    fname = tmp_path / "physio.json"
    physio.save(fname, overwrite=True)
    return fname


def test_blinks_next_to_a_large_artefact():
    sfreq, rng = 500.0, np.random.default_rng(0)
    times = np.arange(int(300 * sfreq)) / sfreq
    x = 10e-6 * rng.standard_normal(len(times))
    onsets = np.arange(2.0, 298.0, 4.0)
    for onset in onsets:
        x += 300e-6 * np.exp(-0.5 * ((times - onset) / 0.05) ** 2)
    x[int(152 * sfreq) : int(152.3 * sfreq)] += 5e-3
    peaks = eog.find_blinks(x, sfreq, 0)[0] / sfreq
    assert all(np.min(np.abs(peaks - onset)) < 0.02 for onset in onsets)


def test_find_ica_components(raw, physio):
    eeg = raw.copy().pick("eeg").filter(1, 40)
    ica = mne.preprocessing.ICA(n_components=15, random_state=0).fit(
        eeg, verbose="error"
    )
    found = physio.find_ica_components(ica, raw)
    assert list(found) == ["veog", "heog"]
    for kind, (indices, scores) in found.items():
        assert len(indices) == 1 and len(scores) == 15
        assert ica.labels_[kind.upper()] == indices
        assert abs(scores[indices[0]]) == np.abs(scores).max()
    two = physio.find_ica_components(ica, raw, kinds="veog", n_components=2)
    assert (
        list(two) == ["veog"]
        and two["veog"][0][0] == found["veog"][0][0]
        and len(two["veog"][0]) == 2
    )


def test_review_conditions(physio, raw, tmp_path, monkeypatch):
    reviewed = mnez.physio.read_physio(_saved(physio, tmp_path))
    marked = raw.copy()
    marked.annotations.append(raw.first_time + 20, 15, "rest")
    shown = {}

    def delete_all(shown_raw, start, **kwargs):
        shown.update(
            start=start,
            outside=shown_raw.annotations[
                shown_raw.annotations.description == "outside"
            ],
            enabled=(mnez.browser.flags.is_enabled(), mnez.browser.drag.is_enabled()),
        )
        shown_raw.annotations.delete(
            np.isin(
                shown_raw.annotations.description,
                ["R", "R?", "P", "P?", "blink", "saccade"],
            )
        )

    monkeypatch.setattr(mnez.browser, "browse", delete_all)
    mnez.browser.drag.enable()
    reviewed.review(marked, conditions=["rest"])
    assert shown["enabled"] == (True, True)
    assert not mnez.browser.flags.is_enabled() and mnez.browser.drag.is_enabled()
    mnez.browser.disable()
    assert shown["start"] == pytest.approx(20, abs=0.01) and len(shown["outside"]) == 2
    rest = (np.array([20, 35]) * raw.info["sfreq"]).astype(int) + raw.first_samp
    outside = lambda samples: (samples < rest[0]) | (samples > rest[1])
    for name in ("r_peaks_", "p_peaks_"):
        before = getattr(physio, name)
        np.testing.assert_array_equal(getattr(reviewed, name), before[outside(before)])
    for name in ("blinks_", "saccades_"):
        before = getattr(physio, name)
        np.testing.assert_array_equal(
            getattr(reviewed, name), before[outside(before[:, 0])]
        )
    with pytest.raises(ValueError, match="no annotation"):
        reviewed.review(marked, conditions=["task"])


def test_review_needs_the_fitted_recording(physio, raw):
    with pytest.raises(ValueError, match="resampled or cropped"):
        physio.review(raw.copy().crop(10, 30))
