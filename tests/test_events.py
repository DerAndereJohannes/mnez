import numpy as np

from mnez.physio._events import interval_flags, pair, snap


def test_interval_flags():
    samples = np.array([0, 100, 200, 400, 500, 520, 600, 700, 800, 900])
    flags = interval_flags(samples, sfreq=100, min_interval=0.3)
    assert flags["missed"].tolist() == [200]
    assert flags["extra"].tolist() == [500]
    assert flags["too_close"].tolist() == [500]


def test_snap():
    signal = np.zeros(100)
    signal[[20, 60]] = 1
    assert snap(signal, [1018, 1063], first_samp=1000, half=5).tolist() == [1020, 1060]


def test_pair():
    r_peaks = np.array([0, 100, 200])
    pulses = np.array([30, 230])
    assert pair(r_peaks, pulses, lo=5, hi=60).tolist() == [0, -1, 1]
