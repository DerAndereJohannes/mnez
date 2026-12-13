import mne
import numpy as np
import pytest

from mnez.pipeline import Participant, find_participants


def test_participants(tmp_path):
    raw = mne.io.RawArray(
        np.zeros((2, 1000)), mne.create_info(["A", "B"], 100.0, "eeg")
    )
    for name in ["001A_raw.fif", "002B_raw.fif", "002B2_raw.fif", "003A_raw.fif"]:
        raw.save(tmp_path / name)

    class Study(Participant):
        cache = tmp_path / "cache"

        @property
        def group(self):
            return "B" if "B" in self.path.name else "A"

    with pytest.raises(ValueError, match="2 found twice: 002B2_raw.fif, 002B_raw.fif"):
        find_participants(Study, tmp_path.glob("*.fif"))
    paths = [path for path in tmp_path.glob("*.fif") if "B2" not in path.name]
    participants = find_participants(Study, paths, include=[1, 2])
    assert list(participants) == [1, 2]
    assert participants[2].group == "B"
    assert participants[1].file("physio") == tmp_path / "cache" / "sub-001-physio.json"
    assert repr(participants[1]) == "Study(1: no cache files)"

    Study.cache.mkdir()
    mne.Annotations([1.0], [2.0], ["rest"]).save(participants[1].file("annot"))
    participants[1].file("bads").write_text("B\n")
    assert list(participants[1].files) == ["annot", "bads"]
    loaded = participants[1].raw()
    assert loaded.info["bads"] == ["B"]
    assert list(loaded.annotations.description) == ["rest"]
    assert loaded.info["subject_info"]["id"] == 1
    assert participants[1].raw(cached=False).info["bads"] == []

    epochs = mne.make_fixed_length_epochs(loaded, duration=1.0, preload=True)
    epochs.save(participants[1].file("epo"))
    assert participants[1].file("epo").name == "sub-001-epo.fif"
    np.testing.assert_allclose(
        participants[1].read("epo").get_data(), epochs.get_data()
    )


def test_participant_variants(tmp_path):
    class Study(Participant):
        cache = tmp_path

    participant = Study(1, tmp_path / "001.vhdr")
    assert participant.file("physio", desc="clean").name == "sub-001-clean-physio.json"
    participant.file("bads").write_text("A\n")
    participant.file("bads", desc="strict").write_text("A\nB\n")
    assert list(participant.files) == ["bads", "strict-bads"]
    assert participant.read("bads", desc="strict") == ["A", "B"]
