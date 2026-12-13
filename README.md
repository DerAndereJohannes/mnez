# mnez (mne easy)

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
