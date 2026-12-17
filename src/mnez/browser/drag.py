"""Ctrl + drag on an annotation's edge moves the whole annotation instead of resizing it.

One-sample annotations, like R peaks, are all edge, so otherwise you can only resize them.
"""

_original = None


def enable() -> None:
    """Switch Ctrl + drag on."""
    global _original
    if _original is not None:
        return
    from mne_qt_browser._graphic_items import AnnotRegion
    from pyqtgraph import InfiniteLine
    from qtpy.QtCore import Qt

    original = InfiniteLine.mouseDragEvent

    def drag(line, event):
        region = line.parentItem()
        if isinstance(region, AnnotRegion) and (
            getattr(line, "_moves_region", False)
            or (event.isStart() and event.modifiers() & Qt.ControlModifier)
        ):
            line._moves_region = not event.isFinish()
            event.currentItem = region
            region.mouseDragEvent(event)
        else:
            original(line, event)

    InfiniteLine.mouseDragEvent = drag
    _original = original


def disable() -> None:
    """Switch Ctrl + drag off: dragging an edge resizes again."""
    global _original
    if _original is None:
        return
    from pyqtgraph import InfiniteLine

    InfiniteLine.mouseDragEvent = _original
    _original = None


def is_enabled() -> bool:
    return _original is not None
