"""Heartbeats and blinks on EEGBCI, with a simulated ECG."""

import mne
import neurokit2 as nk
import numpy as np

import mnez

raw = mne.io.read_raw_edf(mne.datasets.eegbci.load_data(1, [3])[0], preload=True)
mne.datasets.eegbci.standardize(raw)
raw.set_montage("colin27_1005")
sfreq = raw.info["sfreq"]

# simulated ECG at 70 bpm, as one extra channel; NeuroKit gives mV, MNE wants V
ecg_mv = nk.ecg_simulate(
    duration=raw.times[-1] + 1 / sfreq,
    sampling_rate=sfreq,
    heart_rate=70,
    random_state=0,
)
ecg = mne.io.RawArray(np.array([ecg_mv]) / 1000, mne.create_info(["ECG"], sfreq, "ecg"))
raw.add_channels([ecg], force_update_info=True)

# R-peak, blink and saccade detection
physio = mnez.physio.PhysioSignals(ecg="ECG", veog="Fp1", heog=("F8", "F7")).fit(raw)
physio.report()
physio.plot_epochs(raw)

# task blocks: from each T1 / T2 to the next T0
mnez.annotations.annotate_spans(raw, "task", start=["T1", "T2"], stop=["T0", "T0"])
mnez.preprocessing.annotate_ptp(raw, dict(eeg=800e-6), l_freq=1.0)

# Simple HEP example
eeg = raw.copy().filter(1, 30, picks="eeg").set_eeg_reference("average")
epochs = mnez.hep.create_hep_epochs(eeg, physio, conditions=["task"], preload=True)
clean = epochs["not flagged and eye == 'none'"]
print(f"{len(epochs)} heartbeats during the task, {len(clean)} clean")

physio.review(raw, conditions=["task"])
