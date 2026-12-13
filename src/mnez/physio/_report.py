"""Text summaries of the events: the report and the one-line summary."""

import numpy as np

from ._eog import SPANS
from ._events import PREFIX


def edits(detected, current):
    """How many events were removed and added by hand."""
    if detected.ndim == 2:
        detected, current = (
            {tuple(row) for row in detected},
            {tuple(row) for row in current},
        )
        return len(detected - current), len(current - detected)
    return len(np.setdiff1d(detected, current)), len(np.setdiff1d(current, detected))


def report(physio):
    """Print the events, why they were flagged, your edits, the pairing and the eye events."""
    quality = physio.quality()
    rows = {}
    for kind, label in (("ecg", "R peaks"), ("ppg", "Pulses")):
        if kind not in quality:
            continue
        q = quality[kind]
        rows[label] = (
            f"{q['n']}, {q['rate']:.0f} bpm, {len(q['flagged'])} flagged ({q['fraction_flagged']:.1%})"
        )
        rows[f"{label} flagged by check"] = ", ".join(
            f"{name.replace('_', ' ')} {len(q[name])}"
            for name in ("missed", "extra", "too_close", "odd_shape", "marked")
        )
        accepted = len(getattr(physio, f"{PREFIX[kind]}_accepted_", []))
        if accepted:
            rows[f"{label} accepted by hand"] = str(accepted)
        removed, added = edits(
            getattr(physio, f"{PREFIX[kind]}_peaks_detected_"), physio._peaks(kind)
        )
        if removed or added:
            rows[f"{label} by hand"] = f"{removed} removed, {added} added"
        if "fraction_eye_free" in q:
            veog, heog = (
                q.get("veog", np.array([], int)),
                q.get("heog", np.array([], int)),
            )
            both = np.intersect1d(veog, heog)
            parts = [
                f"VEOG {len(np.setdiff1d(veog, heog))}",
                f"HEOG {len(np.setdiff1d(heog, veog))}",
                f"both {len(both)}",
            ]
            rows[f"{label} with eye activity"] = (
                f"{', '.join(parts)} ({q['fraction_eye_free']:.1%} eye-free)"
            )
    if "fraction_paired" in quality.get("ecg", {}):
        delay = physio.rp_delay_ * 1e3
        rows["Paired"] = (
            f"{quality['ecg']['fraction_paired']:.1%} of R peaks, {quality['ppg']['fraction_paired']:.1%} of pulses"
        )
        rows["R to pulse (ms)"] = (
            f"{np.nanmedian(delay):.0f} "
            f"(5-95%: {np.nanpercentile(delay, 5):.0f}-{np.nanpercentile(delay, 95):.0f})"
        )
    for eye, label in (("veog", "Blinks"), ("heog", "Saccades")):
        if eye not in quality:
            continue
        q = quality[eye]
        rows[label] = (
            f"{q['n']}, {q['rate']:.1f} per min, median {q['duration'] * 1e3:.0f} ms"
        )
        if eye == "heog":
            rows[label] += f" ({q['rising']} rising, {q['falling']} falling)"
        removed, added = edits(
            getattr(physio, f"{SPANS[eye]}s_detected_"),
            getattr(physio, f"{SPANS[eye]}s_"),
        )
        if removed or added:
            rows[f"{label} by hand"] = f"{removed} removed, {added} added"
    print("PhysioSignals report" if rows else "PhysioSignals report: not fitted")
    for label, value in rows.items():
        print(f"  {label:28} : {value}")


def summary(physio):
    """A one-line summary, shown when you print a ``PhysioSignals``."""
    if not physio._kinds() and not physio._spans():
        return "<PhysioSignals | not fitted>"
    quality = physio.quality()
    parts = []
    for kind, label in (("ecg", "R peaks"), ("ppg", "pulses")):
        if kind not in quality:
            continue
        q = quality[kind]
        removed, added = edits(
            getattr(physio, f"{PREFIX[kind]}_peaks_detected_"), physio._peaks(kind)
        )
        by_hand = (
            f", {removed} removed and {added} added by hand" if removed or added else ""
        )
        parts.append(
            f"{q['n']} {label}, {q['rate']:.0f} bpm, {len(q['flagged'])} flagged ({q['fraction_flagged']:.0%}){by_hand}"
        )
    if "fraction_paired" in quality.get("ecg", {}):
        parts.append(
            f"{quality['ecg']['fraction_paired']:.0%} paired, R to pulse {np.nanmedian(physio.rp_delay_) * 1e3:.0f} ms"
        )
    eyes = [f"{quality[eye]['n']} {SPANS[eye]}s" for eye in physio._spans()]
    if eyes:
        parts.append(", ".join(eyes))
    return f"<PhysioSignals | {' | '.join(parts)}>"
