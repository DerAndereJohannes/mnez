"""What a channel setting means: "auto", a channel name, a pair of channels, or channel weights."""

import mne
import numpy as np


def resolve(raw, spec, default):
    """The channel to use: for "auto" the ``default`` if ``raw`` has it (else None), otherwise ``spec``."""
    if isinstance(spec, str) and spec == "auto":
        return default if default in raw.ch_names else None
    return tuple(spec) if isinstance(spec, (list, tuple)) else spec


def data(raw, spec):
    """The signal: the channel, the first minus the second of a pair, or the weighted sum."""
    if isinstance(spec, dict):
        return np.array(list(spec.values())) @ raw.get_data(picks=list(spec))
    if isinstance(spec, tuple):
        first, second = raw.get_data(picks=list(spec))
        return first - second
    return raw.get_data(picks=spec)[0]


def label(spec):
    """The name to show: the channel, "first-second" for a pair, "ICA" for weights."""
    if isinstance(spec, dict):
        return "ICA"
    return "-".join(spec) if isinstance(spec, tuple) else spec


def add_proxies(raw, specs):
    """Add the eye signals that are not their own VEOG / HEOG channel to ``raw`` as extra channels,
    named e.g., "VEOG (Fp1)" or "HEOG (F8-F7)".
    """
    proxies = {
        proxy_label(name, spec): spec
        for name, spec in specs.items()
        if spec is not None and proxy_label(name, spec) != spec
    }
    return add_signals(raw, {label: data(raw, spec) for label, spec in proxies.items()})


def add_signals(raw, signals, ch_type="eog"):
    """Add each signal in ``signals`` ({name: data}) to ``raw`` as an extra channel of ``ch_type``."""
    if signals:
        info = mne.create_info(list(signals), raw.info["sfreq"], ch_type)
        extra = mne.io.RawArray(
            np.array(list(signals.values())),
            info,
            first_samp=raw.first_samp,
            verbose=False,
        )
        extra.set_meas_date(raw.info["meas_date"])
        raw.add_channels([extra], force_update_info=True)
    return raw


def proxy_label(name, spec):
    """The name to show for an eye signal: the channel itself if it is called VEOG / HEOG, else e.g., "VEOG (Fp1)"."""
    return spec if spec == name.upper() else f"{name.upper()} ({label(spec)})"
