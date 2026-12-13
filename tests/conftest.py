import os

import matplotlib
import mne
import neurokit2 as nk
import numpy as np
import pytest

import mnez

matplotlib.use("Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
mne.set_log_level("WARNING")

CHANNELS = [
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
    "T7",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "T8",
    "TP9",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "CP6",
    "TP8",
    "TP10",
    "P7",
    "P5",
    "P3",
    "P1",
    "Pz",
    "P2",
    "P4",
    "P6",
    "P8",
    "PO7",
    "PO3",
    "POz",
    "PO4",
    "PO8",
    "O1",
    "Oz",
    "O2",
]


def simulate(duration=60.0, sfreq=250.0, seed=0):
    """A recording to test with: 63 EEG channels of noise with blinks and saccades spreading from the
    eyes, a NeuroKit ECG, and a PPG whose pulse follows each R peak by 0.25 s."""
    rng = np.random.default_rng(seed)
    n = int(duration * sfreq)
    times = np.arange(n) / sfreq
    montage = mne.channels.make_standard_montage("colin27_1020")
    pos = np.array([montage.get_positions()["ch_pos"][name] for name in CHANNELS])
    eyes = [pos[CHANNELS.index(name)] - [0, 0.02, 0.04] for name in ("Fp1", "Fp2")]
    near_eyes = sum(np.exp(-np.linalg.norm(pos - eye, axis=1) / 0.04) for eye in eyes)

    eeg = mne.filter.filter_data(
        rng.normal(0, 10e-6, (len(CHANNELS), n)), sfreq, None, 30, verbose=False
    )
    blinks = np.zeros(n)
    onsets = np.arange(2.0, duration - 1, 3.0)
    for onset in onsets + rng.uniform(-0.5, 0.5, len(onsets)):
        blinks += 150e-6 * np.exp(-0.5 * ((times - onset) / 0.05) ** 2)
    gaze = np.zeros(n)
    for start in np.arange(1.0, duration - 2, 4.0):
        side = rng.choice([-1, 1])
        gaze[int(start * sfreq) : int((start + 1.5) * sfreq)] = 60e-6 * side
    gaze = mne.filter.filter_data(gaze, sfreq, None, 20, verbose=False)
    eeg += np.outer(near_eyes, blinks) + np.outer(
        pos[:, 0] / np.abs(pos[:, 0]).max() * near_eyes, gaze
    )

    ecg = nk.ecg_simulate(
        duration=duration, sampling_rate=sfreq, heart_rate=70, random_state=seed
    )
    ecg *= 1e-3
    peaks = nk.ecg_peaks(ecg, sampling_rate=sfreq)[1]["ECG_R_Peaks"]
    after = np.arange(int(0.6 * sfreq)) / sfreq
    pulse = (after / 0.1) ** 2 * np.exp(-after / 0.05)
    ppg = np.zeros(n)
    for start in peaks + int(0.25 * sfreq):
        ppg[start : start + len(pulse)] += pulse[: n - start]
    ppg += rng.normal(0, 0.01 * ppg.max(), n)

    info = mne.create_info(
        CHANNELS + ["ECG", "PPG"], sfreq, ["eeg"] * len(CHANNELS) + ["ecg", "bio"]
    )
    raw = mne.io.RawArray(np.vstack([eeg, ecg, ppg]), info, verbose=False)
    raw.set_montage(montage)
    return raw.set_meas_date(0)


@pytest.fixture(autouse=True)
def browser_features_off():
    """Switch the browser features off after every test, also when it fails."""
    yield
    mnez.browser.disable()


@pytest.fixture(scope="session")
def raw():
    return simulate()


@pytest.fixture(scope="session")
def physio(raw):
    physio = mnez.physio.PhysioSignals(ecg="ECG", ppg="PPG", veog="ica", heog="ica")
    return physio.fit(raw)
