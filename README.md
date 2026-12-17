# mnez (mne-easy)

Small helpers that make [MNE-Python](https://mne.tools) easier to use. Currently this mostly consists of improvements in dealing with physiological signals, modifying annotations throughout your data and organizing pipelines over many participants.

# Installation
```bash
pip install mnez
```
# Simple Example
```python
import mnez

# import your data
raw = ...

# Run different kinds of detections on the raw data
physio = mnez.physio.PhysioSignals(ecg="ECG", veog="Fp1").fit(raw)
physio.report()

# check and fix the events in the browser
physio.review(raw)

mnez.annotations.annotate_spans(raw, "task", start="S 1", stop="S 2")
epochs = mnez.hep.create_hep_epochs(raw, physio, conditions=["task"])
```

A full example on public data: `examples/plot_physio_eegbci.py`.

# Chaining
The annotation and preprocessing functions can also be called on the recording through `raw.mnez`, so the steps read top to bottom and mix with MNE's own methods:

```python
import mne
import mnez

conditions = ["eyes closed", "eyes open", "task"]

# give minimum requirements for each condition:
# 1. They occur within the experiment triggers
# 2. They last at least 30 seconds
within = dict(within="experiment", min_duration=30)

raw = mne.io.read_raw_brainvision("sub-01.vhdr", preload=True)

raw = (
    mnez.chain(raw)
    # mark each condition from its start and stop triggers
    .mnez.annotate_spans("experiment", start="S 10", stop="S 11")
    .mnez.annotate_spans("eyes closed", start="S 1", stop="S 2", **within)
    .mnez.annotate_spans("eyes open", start="S 3", stop="S 4", **within)
    # only annotate the last task within the experiment block
    .mnez.annotate_spans("task", start="S 5", stop="S 6", within="experiment", count=-1)
    # look for muscle activity and bad channels only during the conditions
    .mnez.annotate_muscle(within=conditions, ch_type="eeg")
    .filter(0.1, 30)
    .mnez.mark_bad_channels(within=conditions)
    .mnez.annotate_ptp(dict(eeg=150e-6))
)

# only look at all of the eyes closed conditions in a single raw
eyes_closed = raw.mnez.crop_spans("eyes closed", concatenate=True)
```
