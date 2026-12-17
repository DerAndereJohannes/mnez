"""Pipelines over many participants: each participant's recording and saved files."""

import argparse
import itertools
import os
import re
import sys
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable, Container, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mne
import psutil
from joblib import Parallel, delayed, effective_n_jobs
from threadpoolctl import threadpool_limits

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

            def raw(self, cached=True, preload=False, **kwargs):
                raw = super().raw(cached, preload, **kwargs)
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

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.id}: {', '.join(self.files) or 'no cache files'})"

    @classmethod
    def id_of(cls, path: str | Path) -> int:
        """The participant number in a file name: its first number, e.g., 1 in ``001A.vhdr``."""
        number = re.search(r"\d+", Path(path).name)
        if number is None:
            raise ValueError(f"No number in the file name {Path(path).name!r}")
        return int(number.group())

    def file(self, kind: str, desc: str | None = None) -> Path:
        """Where the file of ``kind`` goes, e.g., ``cache/sub-001-ave.fif``, whether it exists yet or not.
        ``desc`` names a variant, e.g., ``desc="clean"`` gives ``cache/sub-001-clean-ave.fif``.
        """
        Path(self.cache).mkdir(parents=True, exist_ok=True)
        variant = f"{desc}-" if desc else ""
        return (
            Path(self.cache) / f"sub-{self.id:03d}-{variant}{kind}{self.kinds[kind][0]}"
        )

    @property
    def files(self) -> dict[str, Path]:
        """The saved files that exist, by kind, e.g., ``{"physio": ..., "clean-ave": ...}``."""
        prefix = f"sub-{self.id:03d}-"
        found = {}
        for path in sorted(Path(self.cache).glob(f"{prefix}*")):
            rest = path.name[len(prefix) :]
            for kind, (extension, _) in self.kinds.items():
                if rest == f"{kind}{extension}" or rest.endswith(f"-{kind}{extension}"):
                    found[rest[: -len(extension)]] = path
        return found

    def read(self, kind: str, desc: str | None = None) -> Any:
        """Read a saved file, e.g., ``participant.read("physio")`` or ``read("ave", desc="clean")``."""
        return self.kinds[kind][1](self.file(kind, desc))

    def raw(
        self, cached: bool = True, preload: bool = False, **kwargs: Any
    ) -> mne.io.BaseRaw:
        """The recording. With ``cached``, the saved annotations ("annot") and bad channels ("bads") are
        applied. Other options go to :func:`mne.io.read_raw`, e.g., ``eog=["HEOG"]``.
        """
        raw = mne.io.read_raw(self.path, preload=preload, **kwargs)
        raw.info["subject_info"] = dict(id=self.id)
        if cached and "annot" in self.files:
            raw.set_annotations(self.read("annot"))
        if cached and "bads" in self.files:
            raw.info["bads"] = self.read("bads")
        return raw


def find_participants[P: Participant](
    participant: type[P],
    paths: Iterable[str | Path],
    include: Container[int] | None = None,
) -> dict[int, P]:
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


def _report(level, text):
    """Print ``text`` after a coloured ``[info]``, ``[skip]`` or ``[error]``."""
    colour = {"info": 32, "skip": 33, "error": 31}[level]
    tag = f"[\033[1;{colour}m{level}\033[0m]" if sys.stdout.isatty() else f"[{level}]"
    print(f"{tag} {text}", flush=True)


def parse_args(
    participants: Mapping[int, Participant], argv: list[str] | None = None
) -> argparse.Namespace:
    """The participants and options typed after the script, e.g., ``step.py 2 3 --jobs 4``, for :func:`run`."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "participants", nargs="*", type=int, help="e.g., 2 3 (default: all)"
    )
    parser.add_argument("--recompute", action="store_true", help="redo saved files")
    parser.add_argument(
        "--jobs", dest="n_jobs", type=int, default=1, help="participants at once"
    )
    parser.add_argument(
        "--status", action="store_true", help="show saved files and stop"
    )
    args = parser.parse_args(argv)
    args.participants = [participants[i] for i in args.participants] or list(
        participants.values()
    )
    if args.status:
        having = Counter()
        for participant in args.participants:
            kinds = Counter(name.rsplit("-", 1)[-1] for name in participant.files)
            having.update(kinds.keys())
            saved = [kind + (f" ×{n}" if n > 1 else "") for kind, n in kinds.items()]
            print(f"sub-{participant.id:03d}: {', '.join(saved) or 'nothing saved'}")
        if having:
            n = len(args.participants)
            print(", ".join(f"{kind} {k}/{n}" for kind, k in having.items()))
        sys.exit()
    return args


def variants(**options: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every combination of named options, e.g., ``variants(min_rr={"rr-none": None, "rr-500ms": 0.5})``."""
    combinations = {}
    for names in itertools.product(*options.values()):
        values = [options[key][name] for key, name in zip(options, names)]
        combinations["_".join(names)] = dict(zip(options, values))
    return combinations


def run(
    function: Callable[..., Any],
    participants: Iterable[Participant] | Mapping[int, Participant],
    needs: Iterable[str | tuple[str, str]] = (),
    makes: Iterable[str] = (),
    variants: dict[str, dict[str, Any]] | None = None,
    recompute: bool = False,
    n_jobs: int = 1,
    **kwargs: Any,
) -> dict[Any, Any]:
    """Call ``function(participant, **kwargs)`` for each participant.

    Skips participants missing a file in ``needs``, e.g., ``["physio", ("ica", "clean")]``, or
    already having every file in ``makes``. With ``variants`` (see :func:`variants`), runs each
    one, passing its name as ``desc`` and saving ``makes`` under it. ``n_jobs`` runs participants
    at once, sharing the CPU cores. Returns ``{id: result or error}``, by variant name if given.
    """
    if isinstance(participants, Mapping):
        participants = participants.values()
    wanted = [[name] if isinstance(name, str) else name for name in needs]
    step = function.__name__

    todo, n_done, n_missing = [], 0, 0
    for participant in participants:
        missing = [participant.file(*name) for name in wanted]
        missing = [fname.name for fname in missing if not fname.exists()]
        if missing:
            n_missing += 1
            _report(
                "skip",
                f"{step} participant {participant.id}: missing {', '.join(missing)}",
            )
            continue
        for desc, values in (variants or {None: {}}).items():
            made = [participant.file(kind, desc) for kind in makes]
            if recompute or not made or not all(fname.exists() for fname in made):
                todo.append((participant, desc, values))
            else:
                n_done += 1
    _report(
        "info",
        f"{step}: {len(todo)} to do ({n_done} already done, {n_missing} missing input)",
    )

    n_jobs = min(effective_n_jobs(n_jobs), max(len(todo), 1))
    script = getattr(sys.modules["__main__"], "__file__", None) or "<dynamic-code>"
    n_threads = max(1, (os.cpu_count() or 1) // n_jobs) if n_jobs > 1 else None

    def call(participant, desc, values):
        name = f"{step} participant {participant.id}" + (f" {desc}" if desc else "")
        if desc is not None:
            values = {"desc": desc, **values}
        _report("info", f"{name}: started")
        start = time.perf_counter()
        peak = [0]
        finished = threading.Event()

        def watch_memory():
            process = psutil.Process()
            while not finished.wait(0.05):
                peak[0] = max(peak[0], process.memory_info().rss)

        threading.Thread(target=watch_memory, daemon=True).start()
        try:
            with threadpool_limits(n_threads):
                result = function(participant, **kwargs, **values)
        except Exception as error:  # noqa: BLE001
            result = error
        finished.set()
        took = f"{time.perf_counter() - start:.1f} s, peak {peak[0] / 1e9:.1f} GB"
        if not isinstance(result, Exception):
            _report("info", f"{name}: done in {took}")
            return result
        frames = traceback.StackSummary.from_list(
            [
                traceback.FrameSummary(
                    script if f.filename == "<dynamic-code>" else f.filename,
                    f.lineno,
                    f.name,
                )
                for f in traceback.extract_tb(result.__traceback__)[1:]
            ]
        )
        problem = f"{type(result).__name__}: {result}"
        result.trace = (  # pyrefly: ignore[missing-attribute]
            f"Traceback (most recent call last):\n{''.join(frames.format())}{problem}"
        )
        last = frames[-1]
        _report(
            "error",
            f"{name}: {problem} (after {took})\n"
            f"        at {Path(last.filename).name}:{last.lineno} in {last.name}: {last.line}\n"
            f"        full traceback at the end",
        )
        return result

    outcomes = Parallel(n_jobs)(delayed(call)(*task) for task in todo)
    results = {desc: {} for desc in variants or [None]}
    failed = {}
    for (participant, desc, _), outcome in zip(todo, outcomes):
        results[desc][participant.id] = outcome
        if isinstance(outcome, Exception):
            failed[f"{participant.id}" + (f" {desc}" if desc else "")] = outcome
    for label, error in failed.items():
        _report("error", f"{step} participant {label}, full traceback:")
        print(f"{error.trace}\n")  # pyrefly: ignore[missing-attribute]
    if todo:
        _report(
            "info",
            f"{step}: {len(todo) - len(failed)} done, {len(failed)} failed"
            + (f" (participant {', '.join(failed)})" if failed else ""),
        )
    return results if variants else results[None]
