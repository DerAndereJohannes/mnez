"""Middle-click an annotation to flag it: "x" becomes "x?", and "x?" becomes "x" again."""

import numpy as np

FLAG_COLOURS = ("#ff7f0e", "#9467bd")

_original = None


def enable() -> None:
    """Switch the middle click on; a new "x?" gets its own colour, and hidden labels stay hidden."""
    global _original
    if _original is not None:
        return
    from mne_qt_browser._graphic_items import AnnotRegion
    from qtpy.QtCore import Qt

    original = AnnotRegion.mouseClickEvent

    def click(region, event):
        if not (region.mne.annotation_mode and event.button() == Qt.MiddleButton):
            return original(region, event)
        old = region.description
        _rename(region, old[:-1] if old.endswith("?") else f"{old}?")
        event.accept()

    AnnotRegion.mouseClickEvent = click
    _original = original


def disable() -> None:
    """Switch the middle click back to how mne-qt-browser does it."""
    global _original
    if _original is None:
        return
    from mne_qt_browser._graphic_items import AnnotRegion

    AnnotRegion.mouseClickEvent = _original
    _original = None


def is_enabled() -> bool:
    return _original is not None


def _rename(region, new):
    """Rename this one annotation. The browser's own rename finds it by its start time alone, so of
    two annotations that start on the same sample it can rename the wrong one, and it shows every
    hidden label again; this finds it by start time and label, and leaves the rest alone.
    """
    from mne.annotations import _sync_onset

    mne_state, old = region.mne, region.description
    annotations = mne_state.inst.annotations
    onset = _sync_onset(mne_state.inst, region.getRegion()[0], inverse=True)
    annotations.description[
        np.flatnonzero((annotations.onset == onset) & (annotations.description == old))[
            0
        ]
    ] = new
    region.update_description(new)
    colours = mne_state.annotation_segment_colors
    if new not in colours:
        colours[new] = next(colour for colour in FLAG_COLOURS if colour != colours[old])
    mne_state.visible_annotations.setdefault(new, True)
    if new not in mne_state.new_annotation_labels:
        mne_state.new_annotation_labels.append(new)
    region.update_color(all_channels=not region.single_channel_annots)
    mne_state.fig_annotation._update_description_cmbx()
    bar = mne_state.overview_bar
    rect = bar.annotations_rect_dict.pop(onset, None)
    if rect is not None:
        bar.scene().removeItem(rect["rect"])
    region.weakmain()._update_regions_visible()
