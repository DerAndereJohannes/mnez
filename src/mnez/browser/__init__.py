"""Extra features for the MNE Qt browser, off until you switch them on, e.g., at the top of a
script::

    mnez.browser.enable()          # all of them
    mnez.browser.drag.enable()     # just one

- ``flags``: middle-click an annotation to switch it between "x" and "x?".
- ``drag``: Ctrl + drag on an annotation's edge moves the whole annotation.

They change private parts of mne-qt-browser, so a new release of it may break them.
These alterations to mne-qt-browser were mainly written by Claude Opus 5.5.
"""

from . import drag, flags
from ._layout import browse

FEATURES = (flags, drag)


def enable() -> None:
    """Switch on every feature."""
    for feature in FEATURES:
        feature.enable()


def disable() -> None:
    """Switch off every feature."""
    for feature in FEATURES:
        feature.disable()


__all__ = ["browse", "disable", "drag", "enable", "flags"]
