"""R peaks in the ECG."""

import mne
import neurokit2 as nk
import numpy as np

from . import _channels


def prepare(raw, ch_name):
    """The ECG upright (flipped if needed) and high-passed at 0.5 Hz, the same cleaned by NeuroKit,
    and whether it was flipped.
    """
    sfreq = raw.info["sfreq"]
    ecg, inverted = nk.ecg_invert(_channels.data(raw, ch_name), sampling_rate=sfreq)
    upright = nk.signal_filter(
        ecg, sampling_rate=sfreq, lowcut=0.5, method="butterworth", order=5
    )
    return upright, nk.ecg_clean(ecg, sampling_rate=sfreq, method="neurokit"), inverted


def find_r_peaks(raw, ch_name, cleaned, method):
    """R peak samples, including ``first_samp``."""
    if method == "neurokit":
        peaks = nk.ecg_peaks(
            cleaned, sampling_rate=raw.info["sfreq"], method="neurokit"
        )[1]["ECG_R_Peaks"]
        return np.asarray(peaks, int) + raw.first_samp
    if method == "mne":
        if not isinstance(ch_name, str):
            raise ValueError(
                'r_method="mne" needs the ECG as one channel, not a pair or weights'
            )
        return mne.preprocessing.find_ecg_events(
            raw, ch_name=ch_name, reject_by_annotation=False, verbose=False
        )[0][:, 0]
    raise ValueError(f'r_method must be "neurokit" or "mne", got {method!r}')


def drop_t_waves(cleaned, peaks, first_samp, sfreq, window=0.36, ratio=0.5):
    """Drop peaks that are T waves: a peak soon after the last one (within ``window`` s) with a much
    flatter slope (under ``ratio`` times its slope). This is the T-wave rule of the Pan-Tompkins
    detector, used after any detector.

    Pan, J., & Tompkins, W. J. (1985). A real-time QRS detection algorithm. IEEE Transactions on
    Biomedical Engineering, 32(3), 230-236. https://doi.org/10.1109/TBME.1985.325532
    """
    slope = np.abs(np.gradient(cleaned))
    half = round(0.04 * sfreq)
    steep = [
        slope[max(p - first_samp - half, 0) : p - first_samp + half + 1].max()
        for p in peaks
    ]
    keep = [0] if len(peaks) else []
    for i in range(1, len(peaks)):
        if (
            peaks[i] - peaks[keep[-1]] >= window * sfreq
            or steep[i] >= ratio * steep[keep[-1]]
        ):
            keep.append(i)
    if len(keep) < len(peaks):
        mne.utils.logger.info(f"Dropped {len(peaks) - len(keep)} R peaks as T waves.")
    return np.asarray(peaks)[keep]


def beat_shape(cleaned, peaks, first_samp, sfreq):
    """Correlation of each beat with the average beat."""
    peaks = peaks - first_samp
    return nk.ecg_quality(
        cleaned, rpeaks=peaks, sampling_rate=sfreq, method="templatematch"
    )[peaks]
