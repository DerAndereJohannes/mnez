"""Pipelines over many participants: each participant's recording and saved files."""

import re
from dataclasses import dataclass
from pathlib import Path

import mne

from .physio import read_physio


def _read_lines(fname):
    return Path(fname).read_text().split()


KINDS = {
    "annot": (".fif", mne.read_annotations),
    "bads": (".txt", _read_lines),
    "ica": (".fif", mne.preprocessing.read_ica),
    "epo": (".fif", mne.read_epochs),
    "ave": (".fif", mne.read_evokeds),
    "tfr": (".h5", mne.time_frequency.read_tfrs),
    "physio": (".json", read_physio),
}


@dataclass(frozen=True)
class Participant:
    """One participant: their recording, and the files your pipeline saves for them.

    Make a subclass for your study that says where to save files and how to load the recording,
    then find all participants with :func:`find_participants`::

        class Participant(mnez.pipeline.Participant):
            cache = Path("cache")

            def raw(self, cached=True, preload=False):
                raw = super().raw(cached, preload)
                raw.set_montage("standard_1020")
                return raw

        PARTICIPANTS = find_participants(Participant, Path("data").glob("*.vhdr"))
        raw = PARTICIPANTS[1].raw()
        physio = PARTICIPANTS[1].read("physio")

    Saved files are named by participant and kind, e.g., ``cache/sub-001-physio.json``; a variant
    gets a ``desc`` in between, e.g., ``sub-001-clean-ave.fif``. ``kinds`` (by default
    ``KINDS``) lists the kinds and how to read each.
    """

    id: int
    path: Path

    cache = Path("cache")
    kinds = KINDS

    def __repr__(self):
        return f"{type(self).__name__}({self.id}: {', '.join(self.files) or 'no cache files'})"

    @classmethod
    def id_of(cls, path):
        """The participant number in a file name: its first number, e.g., 1 in ``001A.vhdr``."""
        number = re.search(r"\d+", Path(path).name)
        if number is None:
            raise ValueError(f"No number in the file name {Path(path).name!r}")
        return int(number.group())

    def file(self, kind, desc=None):
        """Where the file of ``kind`` goes, e.g., ``cache/sub-001-ave.fif``, whether it exists yet or not.
        ``desc`` names a variant, e.g., ``desc="clean"`` gives ``cache/sub-001-clean-ave.fif``.
        """
        variant = f"{desc}-" if desc else ""
        return (
            Path(self.cache) / f"sub-{self.id:03d}-{variant}{kind}{self.kinds[kind][0]}"
        )

    @property
    def files(self):
        """The saved files that exist, by kind, e.g., ``{"physio": ..., "clean-ave": ...}``."""
        prefix = f"sub-{self.id:03d}-"
        found = {}
        for path in sorted(Path(self.cache).glob(f"{prefix}*")):
            rest = path.name[len(prefix) :]
            for kind, (extension, _) in self.kinds.items():
                if rest == f"{kind}{extension}" or rest.endswith(f"-{kind}{extension}"):
                    found[rest[: -len(extension)]] = path
        return found

    def read(self, kind, desc=None):
        """Read a saved file, e.g., ``participant.read("physio")`` or ``read("ave", desc="clean")``."""
        return self.kinds[kind][1](self.file(kind, desc))

    def raw(self, cached=True, preload=False):
        """The recording. With ``cached``, the saved annotations ("annot") and bad channels ("bads") are
        applied.
        """
        raw = mne.io.read_raw(self.path, preload=preload)
        raw.info["subject_info"] = dict(id=self.id)
        if cached and "annot" in self.files:
            raw.set_annotations(self.read("annot"))
        if cached and "bads" in self.files:
            raw.info["bads"] = self.read("bads")
        return raw


def find_participants(participant, paths, include=None):
    """All participants of the recordings in ``paths``, by number, e.g.,
    ``find_participants(Participant, Path("data").glob("*.vhdr"))``.

    The number is the first number in each file name. ``include`` keeps only these numbers. Two
    files with the same number raise an error.
    """
    participants = {}
    for path in sorted(Path(path) for path in paths):
        id_ = participant.id_of(path)
        if include is not None and id_ not in include:
            continue
        if id_ in participants:
            raise ValueError(
                f"Participant {id_} found twice: {participants[id_].path.name}, {path.name}"
            )
        participants[id_] = participant(id_, path)
    return dict(sorted(participants.items()))
