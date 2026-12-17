import mne
import numpy as np
import pytest

import mnez


@pytest.fixture
def raw():
    raw = mne.io.RawArray(
        np.random.default_rng(0).standard_normal((2, 1000)) * 1e-6,
        mne.create_info(["A", "B"], 100.0, "eeg"),
        verbose=False,
    )
    raw.set_annotations(mne.Annotations([1, 5], 0, ["S1", "S2"]))
    return raw


def test_chaining(raw):
    spans = raw.mnez.annotate_spans("rest", "S1", "S2").mnez.get_spans("rest")
    np.testing.assert_array_equal(spans, [[100, 500]])
    assert "annotate_spans" in dir(raw.mnez)
    with pytest.raises(AttributeError, match="no attribute 'filter'"):
        raw.mnez.filter(1.0, None)


def test_chain(raw):
    assert mnez.chain(raw) is raw
    chained = (
        mnez.chain(raw)
        .mnez.annotate_spans("rest", "S1", "S2")
        .filter(1.0, None, verbose=False)
        .mnez.set_average_reference()
        .mnez.annotate_ptp(dict(eeg=1.0))
    )
    assert chained is raw
    assert raw.info["custom_ref_applied"]


def test_methods_match_their_functions(raw):
    methods = {
        name: value
        for name, value in vars(mnez.Methods).items()
        if isinstance(value, mnez._Method)
    }
    assert len(methods) == 14
    for name, method in methods.items():
        assert method.function.__name__ == name
        assert getattr(raw.mnez, name).__doc__ == method.function.__doc__
