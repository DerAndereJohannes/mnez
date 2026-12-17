import os

import mne
import numpy as np
import pytest
from threadpoolctl import threadpool_info

from mnez.pipeline import Participant, find_participants, parse_args, run, variants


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

    mne.Annotations([1.0], [2.0], ["rest"]).save(participants[1].file("annot"))
    participants[1].file("bads").write_text("B\n")
    assert list(participants[1].files) == ["annot", "bads"]
    loaded = participants[1].raw()
    assert loaded.info["bads"] == ["B"]
    assert list(loaded.annotations.description) == ["rest"]
    assert loaded.info["subject_info"]["id"] == 1
    assert participants[1].raw(cached=False).info["bads"] == []
    assert participants[1].raw(verbose=False).info["bads"] == ["B"]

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
    Study.cache = tmp_path / "new" / "cache"
    assert participant.file("physio", desc="clean").name == "sub-001-clean-physio.json"
    assert Study.cache.is_dir()
    participant.file("bads").write_text("A\n")
    participant.file("bads", desc="strict").write_text("A\nB\n")
    assert list(participant.files) == ["bads", "strict-bads"]
    assert participant.read("bads", desc="strict") == ["A", "B"]


@pytest.fixture
def participants(tmp_path):
    class Study(Participant):
        cache = tmp_path

    return {i: Study(i, tmp_path / f"{i:03d}.vhdr") for i in [1, 2, 3]}


def save_bads(participant, desc=None):
    if participant.id == 3:
        raise ValueError("no recording")
    participant.file("bads", desc).write_text("A\n")
    return max([pool["num_threads"] for pool in threadpool_info()], default=1)


def test_run_skips(participants, capsys):
    participants[1].file("annot").write_text("")
    participants[2].file("annot").write_text("")
    participants[2].file("bads").write_text("A\n")
    assert run(save_bads, participants, needs=["annot"], makes=["bads"]).keys() == {1}
    assert (
        "save_bads: 1 to do (1 already done, 1 missing input)"
        in capsys.readouterr().out
    )
    results = run(
        save_bads, participants, needs=[("annot", None)], makes=["bads"], recompute=True
    )
    assert results.keys() == {1, 2}


def test_run_failures(participants, capfd):
    results = run(save_bads, participants, n_jobs=2)
    assert isinstance(results[3], ValueError)
    assert all(results[i] <= os.cpu_count() // 2 for i in [1, 2])
    out = capfd.readouterr().out
    assert "[error] save_bads participant 3: ValueError: no recording (after" in out
    assert (
        'in save_bads: raise ValueError("no recording")\n        full traceback at the end'
        in out
    )
    assert "[error] save_bads participant 3, full traceback:\nTraceback" in out
    assert out.strip().endswith("[info] save_bads: 2 done, 1 failed (participant 3)")


def save_variant(participant, desc, size, strict):
    participant.file("bads", desc).write_text(f"{size} {strict}")
    return desc


def test_variants(participants):
    options = variants(
        size={"small": 1, "big": 2}, strict={"loose": False, "strict": True}
    )
    assert options == {
        "small_loose": {"size": 1, "strict": False},
        "small_strict": {"size": 1, "strict": True},
        "big_loose": {"size": 2, "strict": False},
        "big_strict": {"size": 2, "strict": True},
    }
    participants[1].file("bads", "big_strict").write_text("done")
    results = run(
        save_variant,
        [participants[1], participants[2]],
        makes=["bads"],
        variants=options,
    )
    assert results["small_loose"] == {1: "small_loose", 2: "small_loose"}
    assert results["big_strict"] == {2: "big_strict"}
    assert participants[2].file("bads", "big_loose").read_text() == "2 False"


def test_parse_args(participants, capsys):
    args = parse_args(participants, [])
    assert args.participants == list(participants.values())
    assert (args.recompute, args.n_jobs) == (False, 1)
    args = parse_args(participants, ["3", "1", "--recompute", "--jobs", "2"])
    assert args.participants == [participants[3], participants[1]]
    assert (args.recompute, args.n_jobs) == (True, 2)

    participants[1].file("physio").write_text("{}")
    participants[1].file("bads", "strict").write_text("A")
    participants[1].file("bads", "loose").write_text("A")
    with pytest.raises(SystemExit):
        parse_args(participants, ["1", "2", "--status"])
    assert capsys.readouterr().out.splitlines() == [
        "sub-001: bads ×2, physio",
        "sub-002: nothing saved",
        "bads 1/2, physio 1/2",
    ]
