"""Check from the blinks that the electrodes were plugged in where the montage says.

A blink is largest over the forehead and fades towards the back of the head. If two sets of
electrodes were plugged into each other's sockets, the recorded blinks no longer look like
that::

    mnez.checks.check_blink_wiring(raw, physio.blink_peaks_, cap=mnez.caps.Cap.CAC_64)
    # {"as recorded": 0.31, "channels 1-32 <-> channels 33-64": 0.93}
"""

from itertools import combinations

import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.figure import Figure

from . import caps


def check_blink_wiring(
    raw: mne.io.BaseRaw,
    events: np.ndarray,
    renames: dict[str, dict[str, str]] | None = None,
    cap: caps.Cap | str | None = None,
) -> dict[str, float]:
    """How much the recorded blinks look like a blink, as recorded and with the electrodes swapped.

    ``events`` are the blink peaks, e.g., ``physio.blink_peaks_``; ``raw`` needs a montage.
    ``cap`` tries every two electrode sets of the cap swapped. ``renames`` adds your own swaps,
    e.g., ``{"Fp1 <-> O1": {"Fp1": "O1", "O1": "Fp1"}}``.

    Returns how well each version matches a simulated blink (correlation), e.g.,
    ``{"as recorded": 0.31, "channels 1-32 <-> channels 33-64": 0.93}``. The highest wins.
    """
    return {
        name: _r(field) for name, field in _fields(raw, events, renames, cap).items()
    }


def plot_blink_wiring(
    raw: mne.io.BaseRaw,
    events: np.ndarray,
    renames: dict[str, dict[str, str]] | None = None,
    cap: caps.Cap | str | None = None,
    show: bool = True,
) -> Figure:
    """Plot the simulated blink next to the recorded blinks, as recorded and swapped."""
    fields = _fields(raw, events, renames, cap)
    template = _simulated(fields["as recorded"])
    fig, axes = plt.subplots(
        1, len(fields) + 1, figsize=(3 * (len(fields) + 1), 3.2), layout="constrained"
    )
    mne.viz.plot_topomap(template.data[:, 0], template.info, axes=axes[0], show=False)
    axes[0].set_title("simulated blink")
    for ax, (name, field) in zip(axes[1:], fields.items()):
        good = field.copy().pick("eeg", exclude="bads")
        mne.viz.plot_topomap(good.data[:, 0], good.info, axes=ax, show=False)
        ax.set_title(f"{name}\nr = {_r(field):.2f}")
    if show:
        plt.show()
    return fig


def _exchanged_sets(cap):
    """Renamings for every two electrode sets of ``cap`` swapped, socket by socket."""
    sets = caps.get_sets(cap)
    renames = {}
    for a, b in combinations(sets, 2):
        pairs = [(old, new) for old, new in zip(sets[a], sets[b]) if old and new]
        renames[f"{a} <-> {b}"] = dict(pairs) | {new: old for old, new in pairs}
    return renames


def _fields(raw, events, renames, cap):
    """The blinks at their peak (average reference), as recorded and after each renaming, each
    channel placed at its new name.
    """
    events = np.asarray(events)
    if events.ndim == 1:
        events = np.column_stack([events, np.zeros_like(events), np.ones_like(events)])
    epochs = mne.Epochs(
        raw,
        events,
        tmin=-0.4,
        tmax=0.1,
        baseline=(-0.4, -0.25),
        picks="eeg",
        reject_by_annotation=False,
        verbose="error",
    )
    field = epochs.average().set_eeg_reference("average", verbose="error").crop(0, 0)
    montage = field.get_montage()
    fields = {"as recorded": field}
    for name, rename in (
        (_exchanged_sets(cap) if cap is not None else {}) | (renames or {})
    ).items():
        rename = {
            old: new
            for old, new in rename.items()
            if old in field.ch_names and new in field.ch_names
        }
        fields[name] = (
            field.copy().rename_channels(rename, verbose="error").set_montage(montage)
        )
    return fields


def _simulated(field):
    """A simulated blink at the good channels of ``field``: each eye an upward dipole 4 cm below and
    2 cm behind Fp1 and Fp2, its potential p · r / |r|³ at each electrode, average reference.
    """
    positions = {ch["ch_name"]: ch["loc"][:3] for ch in field.info["chs"]}
    missing = {"Fp1", "Fp2"} - set(positions)
    if missing:
        raise ValueError(
            f"The blink is placed under Fp1 and Fp2, but there is no {sorted(missing)}"
        )
    good = field.copy().pick("eeg", exclude="bads")
    pos = np.array([positions[name] for name in good.ch_names])
    potential = np.zeros(len(pos))
    for eye in ("Fp1", "Fp2"):
        r = pos - (positions[eye] - [0, 0.02, 0.04])
        potential += r[:, 2] / np.linalg.norm(r, axis=1) ** 3
    one_time_point = (potential - potential.mean()).reshape(-1, 1)
    return mne.EvokedArray(one_time_point, good.info)


def _r(field):
    good = field.copy().pick("eeg", exclude="bads")
    return np.corrcoef(good.data[:, 0], _simulated(field).data[:, 0])[0, 1]
