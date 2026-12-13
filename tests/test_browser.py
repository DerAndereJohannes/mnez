import mne
import numpy as np
import pytest

import mnez


def test_flags(physio, raw):
    pytest.importorskip("mne_qt_browser")
    from mne_qt_browser._graphic_items import AnnotRegion
    from qtpy.QtCore import Qt

    class Click:
        accepted = False

        def button(self):
            return Qt.MiddleButton

        def modifiers(self):
            return Qt.NoModifier

        def accept(self):
            self.accepted = True

    original = AnnotRegion.mouseClickEvent
    shown = physio._shown(raw.copy().crop(0, 20))
    shown.annotations.description[shown.annotations.description == "R?"] = "R"
    before = mnez.annotations.read_flags(shown, "R")
    mnez.browser.flags.enable()
    with mne.viz.use_browser_backend("qt"):
        fig = shown.plot(show=False, block=False)
        fig._toggle_annotation_fig()
        region = next(r for r in fig.mne.regions if r.description in ("R", "R?"))
        flagged = region.description == "R?"
        colours = dict(fig.mne.annotation_segment_colors)
        region.mouseClickEvent(Click())
        assert region.description == ("R" if flagged else "R?")
        region.mouseClickEvent(Click())
        assert region.description == ("R?" if flagged else "R")
        region.mouseClickEvent(Click())
        assert fig.mne.annotation_segment_colors["R"] == colours["R"]
        assert fig.mne.annotation_segment_colors["R?"] != colours["R"]
        from mne_qt_browser._colors import _get_color

        annotations = shown.annotations
        for onset, rect in fig.mne.overview_bar.annotations_rect_dict.items():
            description = annotations.description[
                np.flatnonzero(annotations.onset == onset)[0]
            ]
            painted = rect["rect"].brush().color().name()
            assert (
                painted
                == _get_color(
                    fig.mne.annotation_segment_colors[description], fig.mne.dark
                ).name()
            )
        fig.close()
    mnez.browser.flags.disable()
    after = mnez.annotations.read_flags(shown, "R")
    assert np.sum(before[1] != after[1]) == 1
    assert AnnotRegion.mouseClickEvent is original


def _middle_click():
    from qtpy.QtCore import Qt

    class Click:
        def button(self):
            return Qt.MiddleButton

        def modifiers(self):
            return Qt.NoModifier

        def accept(self):
            pass

    return Click()


def test_flags_keep_hidden_descriptions_hidden(physio, raw):
    pytest.importorskip("mne_qt_browser")
    shown = physio._shown(raw.copy().crop(0, 20))
    shown.annotations.description[shown.annotations.description == "R?"] = "R"
    mnez.browser.flags.enable()
    with mne.viz.use_browser_backend("qt"):
        fig = shown.plot(show=False, block=False, duration=20)
        fig._toggle_annotation_fig()
        regions = [r for r in fig.mne.regions if r.description == "R"]
        regions[0].mouseClickEvent(_middle_click())
        in_view = {id(r): r.isVisible() for r in regions[2:]}
        fig.mne.visible_annotations["R?"] = False
        fig.mne.visible_annotations["blink"] = False
        fig._update_regions_visible()
        regions[1].mouseClickEvent(_middle_click())
        assert (
            not fig.mne.visible_annotations["R?"]
            and not fig.mne.visible_annotations["blink"]
        )
        assert not any(
            r.isVisible() for r in fig.mne.regions if r.description in ("R?", "blink")
        )
        assert {id(r): r.isVisible() for r in regions[2:]} == in_view and any(
            in_view.values()
        )
        fig.close()
    mnez.browser.flags.disable()


def test_flags_rename_the_clicked_annotation(physio, raw):
    pytest.importorskip("mne_qt_browser")
    shown = physio._shown(raw.copy().crop(0, 20))
    onset = shown.annotations.onset[shown.annotations.description == "R"][3]
    shown.annotations.append(onset, 0.1, "blink")
    mnez.browser.flags.enable()
    with mne.viz.use_browser_backend("qt"):
        fig = shown.plot(show=False, block=False, duration=20)
        fig._toggle_annotation_fig()
        blink = next(
            r
            for r in fig.mne.regions
            if r.description == "blink"
            and np.isclose(r.getRegion()[0], onset - raw.first_time)
        )
        blink.mouseClickEvent(_middle_click())
        fig.close()
    mnez.browser.flags.disable()
    assert sorted(shown.annotations.description[shown.annotations.onset == onset]) == [
        "R",
        "blink?",
    ]
    assert (
        len(mnez.annotations.read_spans(shown, "blink"))
        == np.isin(shown.annotations.description, ["blink", "blink?"]).sum()
    )


def test_drag(physio, raw):
    pytest.importorskip("mne_qt_browser")
    from pyqtgraph import InfiniteLine, Point
    from qtpy.QtCore import Qt

    class Drag:
        def __init__(self, down, now, ctrl, start, finish):
            (
                self.down,
                self.now,
                self.ctrl,
                self.start,
                self.finish,
                self.currentItem,
            ) = down, now, ctrl, start, finish, None

        def isStart(self):
            return self.start

        def isFinish(self):
            return self.finish

        def modifiers(self):
            return Qt.ControlModifier if self.ctrl else Qt.NoModifier

        def button(self):
            return Qt.LeftButton

        def buttonDownPos(self):
            return self.down

        def pos(self):
            return self.now

        def accept(self):
            pass

    original = InfiniteLine.mouseDragEvent
    shown = physio._shown(raw.copy().crop(0, 20))
    mnez.browser.drag.enable()
    with mne.viz.use_browser_backend("qt"):
        fig = shown.plot(show=False, block=False)
        fig._toggle_annotation_fig()
        region = next(r for r in fig.mne.regions if r.description == "blink")
        before = region.getRegion()
        for start, finish in ((True, False), (False, False), (False, True)):
            region.lines[0].mouseDragEvent(
                Drag(Point(0, 0), Point(0.5, 0), True, start, finish)
            )
        after = region.getRegion()
        np.testing.assert_allclose(np.subtract(after, before), [0.5, 0.5], atol=1e-6)
        line = region.lines[1]
        down, now = (
            line.mapFromParent(line.pos()),
            line.mapFromParent(line.pos() + Point(0.5, 0)),
        )
        for start, finish in ((True, False), (False, False), (False, True)):
            line.mouseDragEvent(Drag(down, now, False, start, finish))
        assert region.getRegion()[1] - region.getRegion()[0] > after[1] - after[0] + 0.4
        fig.close()
    mnez.browser.drag.disable()
    assert InfiniteLine.mouseDragEvent is original


def test_enable_and_disable():
    pytest.importorskip("mne_qt_browser")
    from mne_qt_browser._graphic_items import AnnotRegion
    from pyqtgraph import InfiniteLine

    click, drag = AnnotRegion.mouseClickEvent, InfiniteLine.mouseDragEvent
    assert not mnez.browser.flags.is_enabled() and not mnez.browser.drag.is_enabled()
    mnez.browser.enable()
    patched = AnnotRegion.mouseClickEvent
    mnez.browser.enable()
    assert (
        AnnotRegion.mouseClickEvent is patched
        and patched is not click
        and InfiniteLine.mouseDragEvent is not drag
    )
    mnez.browser.disable()
    assert AnnotRegion.mouseClickEvent is click and InfiniteLine.mouseDragEvent is drag
    mnez.browser.flags.enable()
    assert mnez.browser.flags.is_enabled() and not mnez.browser.drag.is_enabled()
    mnez.browser.disable()
    assert AnnotRegion.mouseClickEvent is click
