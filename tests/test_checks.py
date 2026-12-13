import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest

from mnez import checks

SET_1 = [
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "FC5",
    "FC1",
    "FC2",
    "FC6",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "TP9",
    "CP5",
    "CP1",
    "CP2",
    "CP6",
    "TP10",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "PO9",
    "O1",
    "Oz",
    "O2",
    "PO10",
]
SET_2 = [
    "AF7",
    "AF3",
    "AF4",
    "AF8",
    "F5",
    "F1",
    "F2",
    "F6",
    "FT9",
    "FT7",
    "FC3",
    "FC4",
    "FT8",
    "FT10",
    "C5",
    "C1",
    "C2",
    "C6",
    "TP7",
    "CP3",
    "CPz",
    "CP4",
    "TP8",
    "P5",
    "P1",
    "P2",
    "P6",
    "PO7",
    "PO3",
    "POz",
    "PO4",
    "PO8",
]


def _bvef(path, numbers):
    """A .bvef with ``numbers`` mapping each electrode name to its hardware channel, plus an unnumbered REF."""
    electrodes = "".join(
        f"<Electrode><Name>{name}</Name><Theta>0</Theta><Phi>0</Phi><Radius>1</Radius><Number>{number}</Number></Electrode>"
        for name, number in numbers.items()
    )
    path.write_text(
        f'<?xml version="1.0" encoding="UTF-8"?><Electrodes defaults="false"><Electrode><Name>REF</Name>'
        f"<Theta>23</Theta><Phi>90</Phi><Radius>1</Radius></Electrode>{electrodes}</Electrodes>"
    )
    return path


@pytest.fixture(scope="module")
def cap(tmp_path_factory):
    return _bvef(
        tmp_path_factory.mktemp("cap") / "AC-64.bvef",
        {name: k for k, name in enumerate(SET_1 + SET_2, 1)},
    )


@pytest.fixture(scope="module")
def eyes_open(raw, physio):
    return raw, physio.blink_peaks_


def test_simulated_blink(raw):
    field = mne.EvokedArray(np.zeros((63, 1)), raw.copy().pick("eeg").info)
    values = dict(zip(field.ch_names, checks._simulated(field).data[:, 0]))
    assert values["Fp1"] > values["Fz"] > values["Cz"] > values["Oz"]
    assert values["Fp1"] == pytest.approx(values["Fp2"], rel=0.1)
    field.info["bads"] = ["Fp1"]
    assert "Fp1" not in checks._simulated(field).ch_names
    with pytest.raises(ValueError, match="Fp1"):
        checks._simulated(field.copy().drop_channels(["Fp1"]))


def test_exchanged_sets(cap, tmp_path):
    renames = checks._exchanged_sets(cap)
    rename = renames["channels 1-32 <-> channels 33-64"]
    assert list(renames) == ["channels 1-32 <-> channels 33-64"]
    assert (
        rename["Fp1"] == "AF7"
        and rename["AF7"] == "Fp1"
        and rename["PO10"] == "PO8"
        and len(rename) == 64
    )
    gaps = checks._exchanged_sets(
        _bvef(tmp_path / "gaps.bvef", {"A": 1, "B": 2, "C": 33, "D": 65, "E": 66})
    )
    assert gaps == {
        "channels 1-32 <-> channels 33-64": {"A": "C", "C": "A"},
        "channels 1-32 <-> channels 65-96": {"A": "D", "B": "E", "D": "A", "E": "B"},
        "channels 33-64 <-> channels 65-96": {"C": "D", "D": "C"},
    }


def test_check_blink_wiring(eyes_open, cap):
    raw, blinks = eyes_open
    shuffled = {
        "shuffled": dict(
            zip(
                raw.ch_names[:63],
                np.random.default_rng(0).permutation(raw.ch_names[:63]),
            )
        )
    }
    r = checks.check_blink_wiring(raw, blinks, shuffled, cap=cap)
    assert r["as recorded"] > 0.8
    assert (
        r["channels 1-32 <-> channels 33-64"] < r["as recorded"] - 0.1
        and r["shuffled"] < 0.5
    )
    bad = raw.copy()
    bad.info["bads"] = ["Oz", "Fp1"]
    bad.set_annotations(
        mne.Annotations(
            blinks / raw.info["sfreq"] - 0.5,
            1.0,
            "BAD_blink",
            orig_time=raw.annotations.orig_time,
        )
    )
    assert checks.check_blink_wiring(bad, blinks)["as recorded"] > 0.8
    plt.close(checks.plot_blink_wiring(raw, blinks, cap=cap, show=False))
