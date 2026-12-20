from dataclasses import dataclass, field
from types import SimpleNamespace
import pytest
from magicgui.widgets import Slider

import numpy as np
import pandas as pd
from napari._vispy.camera import VispyCamera
from napari.components import ViewerModel
from napari.layers import Image as ImageLayer
from qtpy.QtCore import QPoint, QPointF, Qt
from qtpy.QtGui import QWheelEvent
from qtpy.QtWidgets import QAbstractSpinBox, QMessageBox, QSlider
from skimage.io import imsave
from vispy.scene import ViewBox

import trackin._interaction as _interaction
import trackin._layers as _layers
import trackin._loading as _loading
import trackin._navigation as _navigation
import trackin.core.io as core_io
import trackin._widget as widget
from trackin.core.detection import Detection, Detections
from trackin.core.problem import TrackingProblem
from trackin.core.scoring import LinkingParams, candidate_links
from trackin.core.session import Session
from trackin.core.trackers import available_trackers
from trackin.core.trackers.viterbi import ViterbiTracker
from trackin._settings import TrackingSettings, confirm_slow_tracker
from trackin.core.io import (
    check_and_add_displ_cols, generate_upd_track_filename, read_detections_csv, write_leftover_file,
)
from trackin.plugin_state import PluginState
from trackin._viewer_setup import initialize_viewer
from trackin._tests.stand_in_widget import stand_in_widget
from trackin._tests.test_gaps import solve


# two cells over three frames
DETECTIONS_CSV = "tframe,y,x\n0,10,10\n0,30,10\n1,10,12\n1,30,12\n2,10,14\n2,30,14\n"


def write_dataset(folder, detections_csv, n_frames):
    """Write n_frames blank images (0.png, 1.png, ...) into folder/images and
    the detections file (CSV text) into folder; return the images folder and
    the detections file."""
    images_folder = folder / "images"
    images_folder.mkdir()
    for frame in range(n_frames):
        imsave(images_folder / f"{frame}.png", np.zeros((40, 40), dtype=np.uint8), check_contrast=False)
    detections_file = folder / "detections.csv"
    detections_file.write_text(detections_csv)
    return images_folder, detections_file


def load_dataset(folder, detections_csv, n_frames):
    """A stand-in widget, with napari's viewer without a window, that has
    loaded the dataset written into folder through the real
    open_images_folder and open_detections, as the app does."""
    images_folder, detections_file = write_dataset(folder, detections_csv, n_frames)
    w = stand_in_widget(ViewerModel())
    _loading.open_images_folder(w, str(images_folder))
    _loading.open_detections(w, str(detections_file))
    return w


def click(w, button=1, modifiers=(), at=None):
    """Clicks at a point (y, x) on the image as napari does: each mouse
    handler of the detections layer gets the click, in order."""
    layer = w.viewer.layers["detections"]
    event = SimpleNamespace(button=button, modifiers=list(modifiers), position=at, handled=False)
    for callback in layer.mouse_drag_callbacks:
        callback(layer, event)
    return event


def read_lines(path):
    """The lines of a text file."""
    return path.read_text().splitlines()


@pytest.fixture
def dataset(tmp_path):
    """The standard small dataset written into the test's folder."""
    return write_dataset(tmp_path, DETECTIONS_CSV, n_frames=3)


@pytest.fixture
def loaded_widget(tmp_path):
    """A stand-in widget with the standard small dataset loaded."""
    return load_dataset(tmp_path, DETECTIONS_CSV, n_frames=3)


def test_check_and_add_displ_cols_adds_missing_columns():
    df = pd.DataFrame({"tframe": [0, 1], "y": [1, 2], "x": [3, 4]})
    result = check_and_add_displ_cols(df)
    assert (result["displ_x"] == 0).all()
    assert (result["displ_y"] == 0).all()


def test_check_and_add_displ_cols_preserves_existing_columns():
    df = pd.DataFrame(
        {"tframe": [0], "y": [1], "x": [3], "displ_x": [5], "displ_y": [7]}
    )
    result = check_and_add_displ_cols(df)
    assert result["displ_x"].tolist() == [5]
    assert result["displ_y"].tolist() == [7]


def test_session_from_dataframe_keeps_empty_frames():
    # 5 images; the CSV has no detections in frame 2 and none after frame 3
    df = pd.DataFrame(
        {
            "tframe": [0, 1, 1, 3],
            "y": [10, 20, 21, 30],
            "x": [11, 22, 23, 33],
            "displ_y": [0, 0, 0, 0],
            "displ_x": [0, 0, 0, 0],
        }
    )
    data = Session.from_dataframe(df, n_frames=5).detections

    assert data.n_frames == 5  # one entry per image
    assert data.frame(0) == [Detection(10, 11)]
    assert data.frame(1) == [Detection(20, 22), Detection(21, 23)]
    assert data.frame(2) == []  # empty frame stays empty instead of shifting
    assert data.frame(3) == [Detection(30, 33)]
    assert data.frame(4) == []


def test_check_image_numbering_accepts_consecutive_names():
    assert core_io.check_image_numbering(["2.png", "0.png", "1.png"]) is None


def test_check_image_numbering_rejects_missing_frame():
    """One missing image: name the frame and say how to fix it."""
    message = core_io.check_image_numbering(["0.png", "1.png", "3.png"])
    assert "There is no image for frame 2." in message
    assert "Add the missing images, or renumber the images" in message
    assert core_io.IMAGE_NAMING_RULE in message


def test_check_image_numbering_rejects_several_missing_frames():
    """Many missing images: give the total and list only the first 10."""
    message = core_io.check_image_numbering(["0.png", "100.png"])
    assert "There is no image for 99 frames: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, and 89 more." in message


def test_check_image_numbering_rejects_not_starting_at_zero():
    """A folder numbered 1, 2, 3, ... is told it must start at 0, rather
    than that frame 0 is missing."""
    message = core_io.check_image_numbering(["1.png", "2.png", "3.png"])
    assert "The images are numbered from 1, but must start at 0." in message
    assert "no image for frame" not in message


def test_check_image_numbering_rejects_duplicates():
    """Name the files that share a frame number."""
    message = core_io.check_image_numbering(["0.png", "1.png", "01.png"])
    assert "More than one image has frame number 1: 01.png, 1.png." in message
    assert "Keep one image per frame number." in message


def test_check_image_numbering_rejects_several_duplicates():
    message = core_io.check_image_numbering(["0.png", "1.png", "01.png", "2.png", "02.png"])
    assert "same frame number: 1 (01.png, 1.png), 2 (02.png, 2.png)." in message


def test_check_image_numbering_rejects_names_without_number():
    """Name the files and suggest the new name for the first one."""
    message = core_io.check_image_numbering(["0.png", "frame_1.png"])
    assert "not named with only a frame number: frame_1.png." in message
    assert "e.g. frame_1.png → 1.png." in message


def test_check_image_numbering_rejects_empty_folder():
    """An empty folder (or one with only other files) lists the supported
    formats instead of the naming rule."""
    message = core_io.check_image_numbering([])
    assert "No images found in this folder." in message
    assert "png" in message
    assert core_io.IMAGE_NAMING_RULE not in message


def test_format_list_shortens_long_lists():
    assert core_io.format_list([1, 2, 3]) == "1, 2, 3"
    assert core_io.format_list(range(12)) == "0, 1, 2, 3, 4, 5, 6, 7, 8, 9, and 2 more"


def test_check_detection_frames_rejects_frames_after_last_image():
    df = pd.DataFrame({"tframe": [0, 1, 3, 3, 4], "y": [1] * 5, "x": [1] * 5})
    message = core_io.check_detection_frames(df, n_images=3)
    assert "3 detection(s) are in frame(s) 3, 4" in message
    assert "only images for frames 0 to 2" in message
    assert "every tframe must be between 0 and 2" in message


def test_check_detection_frames_rejects_negative_frames():
    df = pd.DataFrame({"tframe": [-1, 0], "y": [1, 1], "x": [1, 1]})
    message = core_io.check_detection_frames(df, n_images=3)
    assert "1 detection(s) are in frame(s) -1" in message


def test_check_detection_frames_accepts_when_all_frames_have_images():
    df = pd.DataFrame({"tframe": [0, 2], "y": [1, 1], "x": [1, 1]})
    assert core_io.check_detection_frames(df, n_images=3) is None


def test_one_layer_shows_the_images_from_loading_them_on(dataset):
    """Loading the images adds one layer, with the line around it; loading
    the detections and changing the frame update it and add no other."""
    images_folder, detections_file = dataset
    w = stand_in_widget(ViewerModel())

    _loading.open_images_folder(w, str(images_folder))
    assert [layer.name for layer in w.viewer.layers] == ["Image"]
    image_layer = w.viewer.layers["Image"]
    assert image_layer.bounding_box.visible

    _loading.open_detections(w, str(detections_file))
    w.navigator.next_image()
    assert [layer for layer in w.viewer.layers if isinstance(layer, ImageLayer)] == [image_layer]
    assert image_layer.data is w.state.images[1]


def test_loading_detections_fits_the_image_to_the_window_again(dataset):
    """Loading detections, the first time and again, shows the whole image as
    after loading the images; changing the frame keeps the zoom and position."""
    images_folder, detections_file = dataset
    w = stand_in_widget(ViewerModel())
    camera = w.viewer.camera
    _loading.open_images_folder(w, str(images_folder))
    zoom, center = camera.zoom, camera.center

    for _ in range(2):
        camera.zoom, camera.center = zoom * 0.6, (0, 5, 7)
        _loading.open_detections(w, str(detections_file))
        assert camera.zoom == pytest.approx(zoom)
        assert camera.center == pytest.approx(center)

    camera.zoom, camera.center = zoom * 3, (0, 5, 7)
    w.navigator.next_image()
    assert camera.zoom == pytest.approx(zoom * 3)
    assert camera.center == pytest.approx((0, 5, 7))


def test_images_are_shown_as_loaded_with_a_white_line_around(loaded_widget):
    """The images are shown exactly as in their files, so a detection's
    position is the same pixel on the screen; a white line drawn by napari
    around the image shows where it ends."""
    assert loaded_widget.state.images[0].shape == (40, 40)  # as written by write_dataset
    frame_line = loaded_widget.viewer.layers["Image"].bounding_box
    assert frame_line.visible
    assert frame_line.line_color == pytest.approx([1, 1, 1, 1])  # white


def test_write_leftover_file(tmp_path):
    data = Detections([
        [Detection(10, 20, 1, -1), Detection(50, 60, active=False)],  # frame 0: one real, one deleted
        [Detection(30, 40, 0, 2)],  # frame 1: one real
    ])
    write_leftover_file(tmp_path / "out.csv", data)

    lines = (tmp_path / "out.csv").read_text().splitlines()

    # Header row
    assert lines[0] == "tframe,y,x,displ_y,displ_x"
    # Deleted (inactive) detection excluded, only the two real ones written
    assert len(lines) == 3
    # Real detections written with correct tframe,y,x,displ_y,displ_x values
    assert lines[1] == "0,10,20,1,-1"
    assert lines[2] == "1,30,40,0,2"


def test_write_leftover_file_empty_data_writes_header_only(tmp_path):
    write_leftover_file(tmp_path / "out.csv", Detections())

    lines = (tmp_path / "out.csv").read_text().splitlines()

    assert lines == ["tframe,y,x,displ_y,displ_x"]


def test_generate_upd_track_filename_normal_path():
    result = generate_upd_track_filename(
        "/home/user/data/tracks.csv", "20250101_120000"
    )
    assert result == "with_new_tracks_added_tracks_20250101_120000.csv"


def test_generate_upd_track_filename_windows_style_path():
    result = generate_upd_track_filename(
        "C:\\Users\\test\\my_tracks.csv", "20250101_120000"
    )
    assert result == "with_new_tracks_added_my_tracks_20250101_120000.csv"


def test_generate_upd_track_filename_multiple_dots_in_filename():
    result = generate_upd_track_filename(
        "/home/user/data/my.tracks.v2.csv", "20250101_120000"
    )
    assert result == "with_new_tracks_added_my.tracks.v2_20250101_120000.csv"


class _FakeViewer:
    """Minimal stand-in for a napari viewer -- clear_detections_and_tracks()
    only needs `layers` to support `in`, and the text on the image."""

    def __init__(self):
        self.layers = {}
        self.text_overlay = SimpleNamespace(visible=False)


def test_refresh_stats_shows_the_counts_only_when_detections_are_loaded(qapp):
    """The widget's Detections and Connections counts are hidden while no
    detections are loaded, and show the session's numbers once they are."""
    parent = widget.QWidget()  # never shown, so the labels open no window
    stand_in = SimpleNamespace(state=PluginState(),
                               dets_label=widget.QLabel(parent), conns_label=widget.QLabel(parent),
                               refresh_solver_controls=lambda: None)

    widget.TrackinWidget.refresh_stats(stand_in)
    assert stand_in.dets_label.isHidden() and stand_in.conns_label.isHidden()

    stand_in.state.session = Session(TrackingProblem(Detections([[Detection(10, 10)], [Detection(12, 12)]])))
    counts = stand_in.state.session.stats()

    widget.TrackinWidget.refresh_stats(stand_in)
    assert not stand_in.dets_label.isHidden() and not stand_in.conns_label.isHidden()
    assert stand_in.dets_label.text() == f"Detections: {counts['detections']}"
    assert stand_in.conns_label.text() == f"Connections: {counts['connections']}"


def test_clear_detections_and_tracks_resets_plugin_state_and_ui():
    w = stand_in_widget(_FakeViewer())
    # the widget's counts are refreshed by its refresh_stats
    refreshed = []
    w.refresh_stats = lambda: refreshed.append(True)

    # the Session Files panel as after a prior load
    w.session_files.show_paths("/old/images", "/old/cells.csv", "/old/upd.csv", "/old/session.csv", "/old/tracks.csv", "/old/combined.csv")

    # Seed state as if a full session (images, detections, and a loaded
    # track file) had already happened for the *previous* dataset
    w.state.session = Session(TrackingProblem(Detections([[Detection(1, 2, prior_track=7)]], has_prior_tracks=True)))
    w.state.session.tracker.propose_track()  # build any cached state before the edit
    w.state.track = [0]
    w.state.max_prior_track_id = 7
    w.state.session.accepted = [[0], [0], [0]]  # three tracks accepted before
    w.state.session_file = "track_session_old_20250101_000000.csv"
    w.state.leftover_file = "upd_old_20250101_000000.csv"
    w.state.detections_file = "/old/cells.csv"
    w.state.track_file = "/old/tracks.csv"
    w.state.combined_file = "with_new_tracks_added_old_20250101_000000.csv"
    w.state.combined_extra_columns = ["label"]
    w.state.output_folder = "/old/dataset"
    w.state.n_detections_shown = 42
    w.state.n_connections_shown = 99

    w.clear_detections_and_tracks()

    assert w.state.session.detections.n_frames == 0
    assert w.state.track == []
    assert w.state.session.detections.has_prior_tracks is False
    assert w.state.max_prior_track_id is None
    assert w.state.session.tracker._graph is None  # a fresh session
    assert w.state.session.accepted == []
    assert w.state.session_file == ''
    assert w.state.leftover_file == ''
    assert w.state.combined_file == ''
    assert w.state.combined_extra_columns == []
    assert w.state.output_folder == ''
    assert w.state.n_detections_shown is None
    assert w.state.n_connections_shown is None

    assert w.state.detections_file == ''
    assert w.state.track_file == ''

    # There is no graph left, so the widget's counts are refreshed to hide them
    assert len(refreshed) == 1

    # The Session Files panel should disappear entirely (not just
    # collapse) -- there's nothing left in it to show until a new CSV
    # is loaded.
    panel = w.session_files
    assert panel.isHidden()
    assert panel.content.isHidden()
    assert panel.header.text() == "▸ Session Files"


def test_delete_detection_d_key_no_op_when_track_is_empty_list():
    """Right after images are reloaded (before a new CSV is loaded),
    the track is [] -- the 'D' key path indexed into it with
    curr_track[current_frame] unconditionally, an IndexError
    crash on an empty list."""
    w = stand_in_widget()
    w.state.track = []
    _interaction.delete_detection(w, None, use_key=True)  # must not raise


def test_delete_det_by_key_writes_updated_detections_file(tmp_path):
    """Deleting a detection via the 'D' key marked it as removed in
    the session's detections but never persisted that to the leftover file --
    unlike adding a detection, which already did via the same function."""
    w = load_dataset(tmp_path, "tframe,y,x\n0,10,20\n0,30,40\n", n_frames=1)
    assert w.state.track == [0]  # detection 0 is on the track
    _interaction.delete_detection(w, w.viewer.layers["detections"], use_key=True)  # D

    lines = (tmp_path / w.state.leftover_file).read_text().splitlines()
    assert lines[0] == "tframe,y,x,displ_y,displ_x"
    assert lines[1] == "0,30,40,0,0"  # the deleted detection is excluded


def test_delete_det_by_key_shows_new_track_from_frame_0(tmp_path):
    """Deleting a detection of the current track (D, or right-click on it)
    proposes a new track, which can differ in earlier frames too, so the
    view goes back to frame 0, as after accepting or saving a segment."""
    w = load_dataset(tmp_path, "tframe,y,x\n0,10,20\n1,12,22\n1,30,40\n", n_frames=2)
    w.state.track = [0, 0]
    # the view and the slider are on frame 1
    w.navigator.slider.value = 1
    assert w.state.current_frame == 1

    _interaction.delete_detection(w, w.viewer.layers["detections"], use_key=True)  # D

    assert w.state.current_frame == 0
    assert w.navigator.slider.value == 0


def test_each_widget_has_its_own_navigator():
    """Two widgets each get their own Frame slider, arrow-key timers and
    held-key flags, so moving or holding a key in one leaves the other alone."""
    w1, w2 = stand_in_widget(), stand_in_widget()
    assert w1.navigator.slider is not w2.navigator.slider
    assert w1.navigator.right_timer is not w2.navigator.right_timer

    w1.navigator.slider.max = 5
    assert w2.navigator.slider.max == 0

    w1.navigator.right_key_held = True
    _navigation.start_timer(w1.navigator.right_timer)
    try:
        assert w2.navigator.right_key_held is False
        assert not w2.navigator.right_timer.isActive()
    finally:
        _navigation.stop_timer(w1.navigator.right_timer)


def _two_widgets_on_one_viewer():
    """Two stand-in widgets, each with its own state, set up one after the
    other on the same napari viewer (without a window), as when Trackin is
    opened a second time."""
    viewer = ViewerModel()
    w1, w2 = stand_in_widget(viewer), stand_in_widget(viewer)
    w1.state, w2.state = PluginState(), PluginState()
    initialize_viewer(w1)
    initialize_viewer(w2)  # used to fail: keybinding Right already used
    return viewer, w1, w2


def test_opening_a_second_widget_on_the_same_viewer_works():
    """Setting up a second widget on the same viewer gives it the keys and
    replaces the first widget's zoom handler instead of adding another."""
    viewer, w1, w2 = _two_widgets_on_one_viewer()
    right = next(f for k, f in viewer.keymap.items() if str(k) == "Right")
    assert right == w2.navigator.handle_right
    wheel_handlers = [f for f in viewer.mouse_wheel_callbacks if f.__name__ == "on_mouse_wheel_zoom"]
    assert len(wheel_handlers) == 1


def scroll(qapp, target, delta):
    """Scrolls over a Qt widget, up for a positive delta (120 is one notch of
    a mouse wheel)."""
    position = QPointF(1, 1)
    qapp.sendEvent(target, QWheelEvent(position, position, QPoint(0, 0), QPoint(0, delta),
                                       Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))


@pytest.mark.parametrize("control", [QSlider, QAbstractSpinBox])
def test_scrolling_over_the_frame_slider_or_its_number_changes_the_frame(loaded_widget, qapp, control):
    """Each scroll step over the Frame slider, or over the number next to it,
    moves one frame, however large the step; the image, the slider and the
    number then show the same frame."""
    w = loaded_widget
    slider = w.navigator.slider
    [target] = slider.native.findChildren(control)
    [number] = slider.native.findChildren(QAbstractSpinBox)

    for delta, frame in [(-120, 1), (-600, 2), (120, 1)]:
        scroll(qapp, target, delta)
        assert w.state.current_frame == frame
        assert slider.value == frame
        assert number.text() == str(frame)


@pytest.mark.parametrize("control", [QSlider, QAbstractSpinBox])
def test_scrolling_over_the_linking_distance_or_its_number_changes_the_setting(qapp, control):
    """Scrolling over the linking distance's slider, or over the number next
    to it, changes the setting, and the number shows the new setting."""
    changed = []
    settings = TrackingSettings(on_change=changed.append, on_apply=None, on_auto_resolve=None, on_resolve=None)
    slider = next(c for c in settings.controls if c.name == "max_distance")
    [target] = slider.native.findChildren(control)
    [number] = slider.native.findChildren(QAbstractSpinBox)
    for delta in (120, -240):
        before = slider.value
        scroll(qapp, target, delta)
        assert (slider.value > before) == (delta > 0) and slider.value != before
        assert settings.selection()[1].max_distance == slider.value
        assert number.text() == str(slider.value)
    assert changed == ["max_distance", "max_distance"]


def test_zoom_is_kept_within_the_newest_widgets_limits():
    """The zoom limits come from the state of the widget set up on the
    viewer, not from another widget's state."""
    viewer, w1, w2 = _two_widgets_on_one_viewer()
    w1.state.min_zoom, w1.state.max_zoom = 0.01, 100
    w2.state.min_zoom, w2.state.max_zoom = 1, 2
    viewer.camera.zoom = 10
    assert viewer.camera.zoom == 2


@pytest.mark.parametrize("scale, limit", [(-0.1, 0.5), (0.1, 30)])
def test_pinching_stops_at_the_zoom_limits(qapp, scale, limit):
    """Pinching out or in stops at the zoom limit, in the image drawn too,
    and pinching on at the limit does not move the image."""
    viewer = ViewerModel()
    w = stand_in_widget(viewer)
    initialize_viewer(w)
    w.state.min_zoom, w.state.max_zoom = 0.5, 30
    # napari's camera that draws the image, in a box of 800 x 600 without a window
    box = ViewBox()
    box.size = (800, 600)
    drawn = VispyCamera(box, viewer.camera, viewer.dims)
    viewer.camera.center, viewer.camera.zoom = (0, 300, 400), 1
    viewer.mouse_over_canvas = True
    viewer.cursor.position = (50, 60)

    def pinch(times):
        for _ in range(times):
            box.camera.zoom(1 - scale, (60, 50))  # as vispy does, around the mouse (x, y)
            drawn.on_draw(None)
            qapp.processEvents()

    pinch(40)
    assert drawn.zoom == pytest.approx(limit)
    center = viewer.camera.center
    pinch(20)
    assert drawn.zoom == pytest.approx(limit)
    assert viewer.camera.center == pytest.approx(center)


def test_delete_det_by_mouse_writes_updated_detections_file(tmp_path):
    """Same bug as the 'D' key path, via right-click deletion instead."""
    w = load_dataset(tmp_path, "tframe,y,x\n0,10,20\n0,30,40\n", n_frames=1)
    event = click(w, button=2, at=(30, 40))  # right-click on detection 1

    lines = (tmp_path / w.state.leftover_file).read_text().splitlines()
    assert lines[0] == "tframe,y,x,displ_y,displ_x"
    assert lines[1] == "0,10,20,0,0"  # the deleted detection (index 1) is excluded
    assert event.handled is True


def test_update_file_paths_display_auto_expands_session_files_panel(tmp_path, loaded_widget):
    """A newly added file (e.g. from "Add Track File") should be immediately
    visible, not hidden behind a collapsed header the user has to think to
    open -- update_file_paths_display() must expand the panel whenever it
    actually updates a row's content."""
    w = loaded_widget
    w.session_files.hide_all()  # the panel hidden and closed, as before a detections file is loaded

    w.update_file_paths_display()

    panel = w.session_files
    assert not panel.isHidden()
    assert not panel.content.isHidden()
    assert panel.header.text() == "▾ Session Files"
    assert panel.leftover_path_field.full_path == str(tmp_path / w.state.leftover_file)
    assert panel.combined_row.isHidden()  # no track file added


def test_session_files_panel_shows_and_hides_its_rows(qapp):
    """The Session Files panel shows the loaded images folder and detections
    file and the leftover and session files; the track file and the combined
    file only when there is a track file; and hides everything again when
    there are no files."""
    panel = widget.SessionFilesPanel()
    assert panel.isHidden()

    panel.show_paths("/data/images", "/data/cells.csv", "/data/upd.csv", "/data/session.csv")
    assert not panel.isHidden() and not panel.content.isHidden()
    assert panel.images_path_field.full_path == "/data/images"
    assert panel.detections_path_field.full_path == "/data/cells.csv"
    assert panel.leftover_path_field.full_path == "/data/upd.csv"
    assert panel.session_path_field.full_path == "/data/session.csv"
    assert panel.track_file_path_field.isHidden() and panel.combined_row.isHidden()

    panel.show_paths("/data/images", "/data/cells.csv", "/data/upd.csv", "/data/session.csv",
                     "/data/tracks.csv", "/data/combined.csv")
    assert not panel.track_file_path_field.isHidden() and not panel.combined_row.isHidden()
    assert panel.track_file_path_field.full_path == "/data/tracks.csv"
    assert panel.combined_path_field.full_path == "/data/combined.csv"
    # a row shows the file's name, and the full path on hover
    panel.combined_path_field.resize(400, 20)
    panel.combined_path_field.set_path("/data/combined.csv")
    assert panel.combined_path_field.text() == "combined.csv"
    assert panel.combined_path_field.toolTip() == "/data/combined.csv"

    panel.header.click()  # closes the panel's rows
    assert panel.content.isHidden() and panel.header.text() == "▸ Session Files"
    panel.header.click()  # and opens them again
    assert not panel.content.isHidden() and panel.header.text() == "▾ Session Files"

    panel.hide_all()
    assert panel.isHidden()


def test_update_image_draws_detections_of_file_without_track_no(tmp_path):
    """Detections from a file without a track_no column must be drawn.
    A Detection always has prior_track as its 5th value, which made
    drawing fail for such files ("4 columns passed, passed data had 5")."""
    w = load_dataset(tmp_path, "tframe,y,x\n0,10,10\n0,15,5\n", n_frames=1)
    w.state.track = [0]

    _layers.update_image(w)

    assert len(w.viewer.layers["detections"].data) == 2


def test_update_image_hides_deleted_detections(tmp_path):
    """A deleted detection keeps its position in the session's detections (active=False), but
    is not drawn: only active detections are, and point_indices says which
    detection each drawn point is."""
    w = load_dataset(tmp_path, "tframe,y,x\n0,10,10\n0,15,5\n", n_frames=1)
    w.state.session.delete_detection(0, 1)  # the second detection, as D or right-click do
    w.state.track = [0]

    _layers.update_image(w)

    points = w.viewer.layers["detections"].data.tolist()
    assert points == [[10, 10]]
    assert w.state.point_indices == [0]


def test_update_image_clears_points_on_frame_without_detections(tmp_path):
    """Moving from a frame with detections to a frame without any must
    clear the points from the screen. Before, nothing was redrawn for an
    empty frame, so the previous frame's points (and the yellow track
    marker) stayed visible on it.

    Uses napari's viewer without a window (ViewerModel), which has the same
    layers but draws nothing, so the test also runs on machines without
    graphics support."""
    # frame 0 has one detection, which is on the current track; frame 1 has none
    w = load_dataset(tmp_path, "tframe,y,x\n0,10,10\n", n_frames=2)
    w.state.track = [0, -1]

    w.state.current_frame = 0
    _layers.update_image(w)
    assert len(w.viewer.layers["detections"].data) == 1
    assert len(w.viewer.layers["track_point"].data) == 1

    w.state.current_frame = 1
    _layers.update_image(w)
    assert len(w.viewer.layers["detections"].data) == 0
    assert len(w.viewer.layers["track_point"].data) == 0


def test_track_lines_are_drawn_again_after_being_emptied(tmp_path):
    """The track lines layer is emptied when a track has fewer than two
    points (and when new detections are loaded). napari then takes shapes
    put into it for polygons, which two points don't draw, so the next
    track's lines were invisible. They must be lines again."""
    w = load_dataset(tmp_path, "tframe,y,x\n0,10,10\n1,20,20\n2,30,25\n", n_frames=3)

    w.state.track = [0, 0, 0]   # a track over 3 frames: 2 lines
    _layers.update_image(w)
    w.state.track = [0, -1, -1]  # a single point: no lines, layer emptied
    _layers.update_image(w)
    assert len(w.viewer.layers["track_lines"].data) == 0
    w.state.track = [0, 0, 0]   # a track over 3 frames again
    _layers.update_image(w)

    assert w.viewer.layers["track_lines"].shape_type == ["line", "line"]


def test_list_image_files_ignores_other_files(tmp_path):
    """Only image files count as frames. Other files in the folder, such as
    macOS's hidden .DS_Store or a notes.txt, must be ignored -- otherwise
    they would be reported as images not named with a frame number."""
    for name in ["0.png", "1.TIF", ".DS_Store", "notes.txt"]:
        (tmp_path / name).write_bytes(b"")
    assert sorted(core_io.list_image_files(str(tmp_path))) == ["0.png", "1.TIF"]


def _open_dataset(w):
    """What is open in the widget w: its images, image file names, session
    (with its detections), track and session file name."""
    return (w.state.images, list(w.state.image_files), w.state.session,
            w.state.session.detections, list(w.state.track), w.state.session_file)


def _record_critical_messages(monkeypatch):
    """Replace the error dialog with one that records its title and text,
    so a test can check the message without anyone clicking OK."""
    messages = []
    monkeypatch.setattr(
        _loading.QMessageBox, "critical",
        lambda parent, title, text: messages.append((title, text)),
    )
    return messages


def _assert_open_dataset_untouched(w, before):
    """The dataset noted down by _open_dataset is still loaded as it was.
    An unchanged session file name means no new session was started, so accepted
    tracks would still be saved to the open dataset's session file."""
    images, image_files, session, detections, track, session_file = before
    assert w.state.images is images
    assert w.state.image_files == image_files
    assert w.state.session is session
    assert w.state.session.detections is detections
    assert w.state.track == track
    assert w.state.session_file == session_file


def test_choose_folder_refuses_missing_image_and_keeps_open_dataset(tmp_path, monkeypatch, loaded_widget):
    """Load Images on a folder with 0.png, 1.png and 3.png (no 2.png) must
    show the "Images Not Loaded" error naming frame 2, and leave the dataset
    that was already open exactly as it was. The image names are checked
    before anything is read, so the (empty) files never need to be opened."""
    w = loaded_widget
    before = _open_dataset(w)
    folder = tmp_path / "new_images"
    folder.mkdir()
    for name in ["0.png", "1.png", "3.png"]:
        (folder / name).write_bytes(b"")
    messages = _record_critical_messages(monkeypatch)
    # the folder dialog picks the test folder instead of asking the user
    monkeypatch.setattr(
        _loading.QFileDialog, "getExistingDirectory", lambda *args: str(folder)
    )

    _loading.choose_folder(w)

    assert len(messages) == 1
    title, text = messages[0]
    assert title == "Images Not Loaded"
    assert "There is no image for frame 2." in text
    _assert_open_dataset_untouched(w, before)


def test_choose_folder_refuses_unreadable_image_and_keeps_open_dataset(tmp_path, monkeypatch, loaded_widget):
    """Load Images on a correctly numbered folder where one file is not a
    valid image (1.png) must refuse the folder -- every later image would
    otherwise shift one frame -- and leave the dataset that was already
    open exactly as it was."""
    w = loaded_widget
    before = _open_dataset(w)
    folder = tmp_path / "new_images"
    folder.mkdir()
    imsave(str(folder / "0.png"), np.zeros((5, 5), dtype=np.uint8))
    (folder / "1.png").write_bytes(b"not an image")
    messages = _record_critical_messages(monkeypatch)
    # the folder dialog picks the test folder instead of asking the user
    monkeypatch.setattr(
        _loading.QFileDialog, "getExistingDirectory", lambda *args: str(folder)
    )

    _loading.choose_folder(w)

    # one message for all unreadable images, naming them
    assert len(messages) == 1
    title, text = messages[0]
    assert title == "Images Not Loaded"
    assert "These images could not be opened: 1.png." in text
    _assert_open_dataset_untouched(w, before)


def test_load_detections_refuses_detections_without_image_and_keeps_open_dataset(tmp_path, monkeypatch):
    """With 2 images loaded (frames 0 and 1), Load Detections on a CSV with
    a detection in frame 5 must show the "Detections Not Loaded" error with
    that frame and the allowed range, and leave the detections and track
    that were already loaded exactly as they were."""
    w = load_dataset(tmp_path, "tframe,y,x\n0,10,10\n1,10,12\n", n_frames=2)  # frames 0 and 1
    before = _open_dataset(w)
    csv_path = tmp_path / "new_detections.csv"
    csv_path.write_text("tframe,y,x\n0,10,10\n1,20,20\n5,30,30\n")
    messages = _record_critical_messages(monkeypatch)
    # the file dialog picks the test CSV instead of asking the user
    monkeypatch.setattr(
        _loading.QFileDialog, "getOpenFileName", lambda *args: (str(csv_path), "")
    )

    _loading.load_detections(w)

    assert len(messages) == 1
    title, text = messages[0]
    assert title == "Detections Not Loaded"
    assert "1 detection(s) are in frame(s) 5" in text
    assert "only images for frames 0 to 1" in text
    _assert_open_dataset_untouched(w, before)


# --- Extra columns of the detections file (e.g. label, area) ---------------

def test_read_detections_csv_keeps_extra_columns_as_they_are(tmp_path):
    """Only the tracking columns are converted to whole numbers. Extra
    columns keep their values: before, every column was converted, so a
    text column (e.g. a label name) made loading crash."""
    csv_path = tmp_path / "detections.csv"
    csv_path.write_text("tframe,y,x,label,area\n0,10.7,20,cell_A,350.5\n")

    df = core_io.read_detections_csv(str(csv_path))

    assert df["y"].tolist() == [10]  # tracking column: whole number, as before
    assert df["label"].tolist() == ["cell_A"]  # text kept
    assert df["area"].tolist() == [350.5]  # decimals kept


def test_session_from_dataframe_stores_extra_values():
    """Each detection's extra values are stored in the detection itself
    (its `extra`), and the session knows the extra columns' names. The
    positions stay whole numbers even though the extra columns hold text and
    decimals. Without a track_no column, there are no prior tracks."""
    df = pd.DataFrame(
        {
            "tframe": [0, 2],
            "y": [10, 30],
            "x": [20, 40],
            "displ_y": [0, 0],
            "displ_x": [0, 0],
            "label": ["cell_A", "cell_B"],
            "area": [350.5, 410.0],
        }
    )

    session = Session.from_dataframe(df, n_frames=3)
    data = session.detections

    assert data.extra_columns == ["label", "area"]
    assert data.has_prior_tracks is False
    assert data.frame(0) == [Detection(10, 20, extra=("cell_A", 350.5))]
    assert type(data[(0, 0)].y) is int  # not turned into a decimal or text
    assert data.frame(1) == []  # empty frame
    assert data.frame(2) == [Detection(30, 40, extra=("cell_B", 410.0))]


def test_write_leftover_file_writes_extra_columns(tmp_path):
    """The leftover file has the extra columns after the standard ones. A
    value containing a comma is put in quotes so it stays one cell, a missing
    value is left blank, and a deleted detection is still left out."""
    data = Detections([
        # frame 0: one real, one deleted
        [Detection(10, 20, extra=(7, "cell_A")), Detection(50, 60, active=False, extra=(8, "x, y"))],
        [Detection(30, 40, extra=(9, float("nan")))],
    ], extra_columns=["label", "note"])

    write_leftover_file(tmp_path / "out.csv", data)

    lines = (tmp_path / "out.csv").read_text().splitlines()
    assert lines == [
        "tframe,y,x,displ_y,displ_x,label,note",
        "0,10,20,0,0,7,cell_A",
        "1,30,40,0,0,9,",
    ]


def test_write_leftover_file_keeps_earlier_track_numbers(tmp_path):
    """If the detections file had track numbers from an earlier run, the
    leftover file keeps them in track_no, before the extra columns. It is
    empty for a detection added by hand, which has no earlier track."""
    data = Detections([
        [Detection(10, 20, prior_track=7, extra=("A",)), Detection(50, 60, added=True, extra=(-1,))],
        [Detection(30, 40, prior_track=7, active=False, extra=("B",))],
    ], has_prior_tracks=True, extra_columns=["label"])

    write_leftover_file(tmp_path / "out.csv", data)

    assert (tmp_path / "out.csv").read_text().splitlines() == [
        "tframe,y,x,displ_y,displ_x,track_no,label",
        "0,10,20,0,0,7,A",
        "0,50,60,0,0,,-1",
    ]


def test_leftover_file_with_empty_track_numbers_can_be_loaded(tmp_path):
    """A leftover file in which some track_no are empty is read back with
    the same track numbers, and None for the empty ones. Two detections
    without a number don't count as one earlier track."""
    data = Detections([
        [Detection(10, 20, prior_track=7), Detection(50, 60, added=True)],
        [Detection(90, 20, prior_track=7), Detection(130, 60, added=True)],
    ], has_prior_tracks=True)
    write_leftover_file(tmp_path / "out.csv", data)

    session = Session.from_dataframe(read_detections_csv(tmp_path / "out.csv"))

    loaded = session.detections
    assert [[d.prior_track for d in loaded.frame(t)] for t in range(2)] == [[7, None], [7, None]]
    # both pairs are 80 px apart, too far for a link unless the earlier
    # track has it
    links = candidate_links(session.problem, LinkingParams())
    assert [(link.source, link.target) for link in links] == [((0, 0), (1, 0))]
    # saving it again gives the same file
    write_leftover_file(tmp_path / "again.csv", loaded)
    assert (tmp_path / "again.csv").read_text() == (tmp_path / "out.csv").read_text()


def test_accept_track_writes_extra_columns(tmp_path):
    """Accepting a track writes its detections' extra values into the
    session file (after track_no), and the plugin then writes the remaining
    detections' extra values into the leftover file. A value containing a
    comma is put in quotes."""
    w = stand_in_widget()
    w.state.session = Session(TrackingProblem(Detections([
        [Detection(10, 10, extra=(7, "cell_A")), Detection(50, 50, extra=(8, "x, y"))],
        [Detection(12, 12, extra=(9, float("nan")))],
    ], extra_columns=["label", "note"])))
    w.state.session.tracker.propose_track()  # build any cached state before the edit
    w.state.track = [0, 0]  # first detection of frame 0, then of frame 1
    w.state.max_prior_track_id = None
    w.state.output_folder = str(tmp_path)
    w.state.session_file = "session.csv"
    w.state.leftover_file = "leftover.csv"

    w.state.session.accept_track(w.state.track)
    _interaction.save_accepted_track(w)
    _interaction.save_leftover_file(w)

    assert (tmp_path / "session.csv").read_text().splitlines() == [
        "tframe,y,x,displ_y,displ_x,track_no,label,note",
        "0,10,10,0,0,1,7,cell_A",
        "1,12,12,0,0,1,9,",
    ]
    assert (tmp_path / "leftover.csv").read_text().splitlines() == [
        "tframe,y,x,displ_y,displ_x,label,note",
        '0,50,50,0,0,8,"x, y"',
    ]


def test_add_detection_gets_no_value_in_extra_columns(tmp_path):
    """A detection added by shift-clicking didn't come from the detections
    file, so it gets -1 (NO_VALUE) in every extra column, in memory and in
    the leftover file."""
    w = load_dataset(tmp_path, "tframe,y,x,label\n0,10,10,7\n1,20,20,8\n", n_frames=2)

    click(w, modifiers=["Shift"], at=(30, 30))

    added = w.state.session.detections[(0, 1)]
    assert added.extra == (-1,)
    assert added.added is True
    assert read_lines(tmp_path / w.state.leftover_file) == [
        "tframe,y,x,displ_y,displ_x,label",
        "0,10,10,0,0,7",
        "0,30,30,0,0,-1",
        "1,20,20,0,0,8",
    ]


def test_load_track_file_combined_file_has_extra_columns(tmp_path, monkeypatch):
    """Add Track File writes a combined file whose header includes the
    detections file's extra columns, so tracks accepted later line up with
    it. Rows from the loaded track file (which has no extra columns) get -1
    (NO_VALUE) there, and this session's accepted tracks keep their extra
    values exactly as the session has them."""
    track_file = tmp_path / "previous_tracks.csv"
    track_file.write_text("tframe,y,x,displ_y,displ_x,track_no\n0,5,5,0,0,3\n")

    w = load_dataset(tmp_path, "tframe,y,x,label,note\n0,10,10,7,cell_A\n", n_frames=1)
    # one track accepted in this session (detection 0 of frame 0)
    w.state.session.accept_track([0])
    messages = _record_critical_messages(monkeypatch)
    # the file dialog picks the test track file instead of asking the user
    monkeypatch.setattr(
        _loading.QFileDialog, "getOpenFileName", lambda *args: (str(track_file), "")
    )

    _loading.load_track_file(w)

    assert messages == []
    combined = (tmp_path / w.state.combined_file).read_text().splitlines()
    assert combined == [
        "tframe,y,x,displ_y,displ_x,track_no,label,note",
        "0,5,5,0,0,3,-1,-1",  # from the loaded track file: no extra values
        "0,10,10,0,0,4,7,cell_A",  # this session's track, renumbered after 3
    ]


def test_load_track_file_accepts_track_file_with_its_own_extra_columns(tmp_path, monkeypatch):
    """A track file may have extra columns after the standard ones, e.g. a
    session file from an earlier sitting. The combined file gets the extra
    columns of both files, each once and the track file's first. Where a
    file doesn't have a column, its rows get -1 there: the track file has no
    "note", this session has no "quality"."""
    track_file = tmp_path / "previous_tracks.csv"
    track_file.write_text(
        "tframe,y,x,displ_y,displ_x,track_no,label,quality\n"
        "0,5,5,0,0,3,4,good\n"
    )

    w = load_dataset(tmp_path, "tframe,y,x,label,note\n0,10,10,7,cell_A\n", n_frames=1)
    # one track accepted in this session (detection 0 of frame 0)
    w.state.session.accept_track([0])
    messages = _record_critical_messages(monkeypatch)
    # the file dialog picks the test track file instead of asking the user
    monkeypatch.setattr(
        _loading.QFileDialog, "getOpenFileName", lambda *args: (str(track_file), "")
    )

    _loading.load_track_file(w)

    assert messages == []
    assert w.state.combined_extra_columns == ["label", "quality", "note"]
    combined = (tmp_path / w.state.combined_file).read_text().splitlines()
    assert combined == [
        "tframe,y,x,displ_y,displ_x,track_no,label,quality,note",
        "0,5,5,0,0,3,4,good,-1",  # from the track file: no "note"
        "0,10,10,0,0,4,7,-1,cell_A",  # from this session: no "quality"
    ]


def test_load_track_file_refuses_file_not_starting_with_standard_columns(tmp_path, monkeypatch, loaded_widget):
    """A track file that doesn't start with the standard columns, in order,
    is refused with a message saying what it should start with. The combined
    file that was in use (name and track numbering) stays as it was, so
    tracks accepted later still go to the right file."""
    track_file = tmp_path / "not_a_track_file.csv"
    track_file.write_text("label,tframe,y,x\n7,0,5,5\n")

    w = loaded_widget
    # a track file was added earlier: its combined file is in use
    w.state.combined_file = "with_new_tracks_added_in_use.csv"
    w.state.max_prior_track_id = 3
    messages = _record_critical_messages(monkeypatch)
    # the file dialog picks the test file instead of asking the user
    monkeypatch.setattr(
        _loading.QFileDialog, "getOpenFileName", lambda *args: (str(track_file), "")
    )

    _loading.load_track_file(w)

    assert len(messages) == 1
    title, text = messages[0]
    assert title == "Track File Not Loaded"
    assert "must start with these columns, in this order: tframe, y, x, displ_y, displ_x, track_no" in text
    assert "It starts with: label, tframe, y, x." in text
    assert w.state.combined_file == "with_new_tracks_added_in_use.csv"
    assert w.state.max_prior_track_id == 3


def test_accept_track_writes_combined_file_in_its_column_order(tmp_path):
    """After Add Track File, an accepted track is appended to the combined
    file in that file's column order. Here the combined file has a column
    ("quality") that only the loaded track file had, so the new rows get -1
    there; the session file keeps only the detections file's columns."""
    (tmp_path / "combined.csv").write_text(
        "tframe,y,x,displ_y,displ_x,track_no,label,quality,note\n"
        "0,5,5,0,0,3,4,good,-1\n"
    )
    w = stand_in_widget()
    w.state.session = Session(TrackingProblem(Detections(
        [[Detection(10, 10, extra=(7, "cell_A"))], [Detection(12, 12, extra=(8, "cell_A"))]],
        extra_columns=["label", "note"])))
    w.state.session.tracker.propose_track()  # build any cached state before the edit
    w.state.combined_extra_columns = ["label", "quality", "note"]
    w.state.track = [0, 0]
    w.state.max_prior_track_id = 3
    w.state.output_folder = str(tmp_path)
    w.state.session_file = "session.csv"
    w.state.leftover_file = "leftover.csv"
    w.state.combined_file = "combined.csv"

    w.state.session.accept_track(w.state.track)
    _interaction.save_accepted_track(w)

    assert (tmp_path / "combined.csv").read_text().splitlines() == [
        "tframe,y,x,displ_y,displ_x,track_no,label,quality,note",
        "0,5,5,0,0,3,4,good,-1",
        "0,10,10,0,0,4,7,-1,cell_A",  # track 4 = 3 + this session's track 1
        "1,12,12,0,0,4,8,-1,cell_A",
    ]
    assert (tmp_path / "session.csv").read_text().splitlines()[0] == (
        "tframe,y,x,displ_y,displ_x,track_no,label,note"
    )


def test_load_detections_shows_error_for_unreadable_file_and_keeps_open_dataset(tmp_path, monkeypatch, loaded_widget):
    """Load Detections on a CSV that can't be read -- here line 3 has 4
    values but the header only 3 columns, as happens with a decimal comma
    (2,5 instead of 2.5) -- must show the "Detections Not Loaded" error with
    the reason, and leave the dataset that was already open as it was.
    Before, the error only appeared in the terminal and nothing in the app."""
    w = loaded_widget
    before = _open_dataset(w)
    csv_path = tmp_path / "new_detections.csv"
    csv_path.write_text("tframe,y,x\n0,10,10\n0,2,5,20\n")
    messages = _record_critical_messages(monkeypatch)
    # the file dialog picks the test CSV instead of asking the user
    monkeypatch.setattr(
        _loading.QFileDialog, "getOpenFileName", lambda *args: (str(csv_path), "")
    )

    _loading.load_detections(w)

    assert len(messages) == 1
    title, text = messages[0]
    assert title == "Detections Not Loaded"
    assert text.startswith("The detections file could not be read:")
    assert "Expected 3 fields in line 3, saw 4" in text
    _assert_open_dataset_untouched(w, before)


def test_read_detections_csv_refuses_extra_value_on_first_line(tmp_path):
    """When only the first line after the header has one value too many,
    pandas gives no error but shifts all columns one place to the left (the
    y values end up in tframe), so the detections would be read wrongly.
    This must raise an error instead, which Load Detections shows."""
    csv_path = tmp_path / "detections.csv"
    csv_path.write_text("tframe,y,x\n0,10,2,5\n1,20,20\n")

    with pytest.raises(ValueError, match="Line 2 has more values than the header has columns"):
        core_io.read_detections_csv(str(csv_path))


def test_read_detections_csv_refuses_file_without_required_columns(tmp_path):
    """A detections file must have the columns tframe, y and x. Without one
    of them, the error names the missing column and the columns the file
    has. Before, loading failed later with an error only in the terminal."""
    csv_path = tmp_path / "detections.csv"
    csv_path.write_text("frame,y,x\n0,10,10\n")

    with pytest.raises(ValueError) as error:
        core_io.read_detections_csv(str(csv_path))

    assert "must have the columns tframe, y and x, but it has no tframe" in str(error.value)
    assert "Its columns are: frame, y, x." in str(error.value)


def test_read_detections_csv_refuses_file_separated_by_semicolons(tmp_path):
    """A file separated by semicolons is read as one single column, so it
    is refused by the same check. The column name in the message shows the
    semicolons."""
    csv_path = tmp_path / "detections.csv"
    csv_path.write_text("tframe;y;x\n0;10;10\n")

    with pytest.raises(ValueError) as error:
        core_io.read_detections_csv(str(csv_path))

    assert "but it has no tframe, y, x" in str(error.value)
    assert "Its columns are: tframe;y;x." in str(error.value)


def test_click_changes_the_edited_track_not_the_proposal(loaded_widget):
    """The track being edited is a copy of the session's proposal: left-
    clicking a detection changes that copy (which W, Shift-Z, X and accept
    are given), while the session's proposal stays as the session made it."""
    w = loaded_widget
    proposal = list(w.state.session.proposal)
    other = 1 - w.state.track[0]  # the frame's other detection

    click(w, at=(10 if other == 0 else 30, 10))

    assert w.state.track[0] == other
    assert w.state.session.proposal == proposal


def test_left_click_selects_detection_and_advances(loaded_widget):
    """Left-clicking a detection puts it on the track and moves on to the
    next frame."""
    state = loaded_widget.state
    other = 1 - state.track[0]
    y = 10 if other == 0 else 30
    click(loaded_widget, at=(y, 10))  # on the centre of the other detection

    assert state.current_frame == 1
    assert state.track[0] == other


def test_right_click_deletes_detection_without_reproposing(loaded_widget, tmp_path):
    """Right-clicking a detection that is not on the track deletes it: the
    track stays as it is, the detection is no longer drawn, and the leftover
    file loses it."""
    state = loaded_widget.state
    track = list(state.track)
    other = 1 - track[0]
    y = 10 if other == 0 else 30
    event = click(loaded_widget, button=2, at=(y, 10))  # on the centre of the other detection

    assert event.handled
    assert state.track == track
    assert not state.session.detections[(0, other)].active
    assert len(loaded_widget.viewer.layers["detections"].data) == 1
    assert len(read_lines(tmp_path / state.leftover_file)) == 1 + 5


def test_d_key_deletes_track_detection_and_reproposes(loaded_widget):
    """D deletes the track's detection in this frame and a new track is
    proposed, without it."""
    state = loaded_widget.state
    t0_idx = state.track[0]
    _interaction.delete_detection(loaded_widget, loaded_widget.viewer.layers["detections"], use_key=True)
    assert not state.session.detections[(0, t0_idx)].active
    assert state.track is not None and state.track[0] != t0_idx


@pytest.mark.parametrize("press", [
    lambda w: _interaction.delete_detection(w, w.viewer.layers["detections"], use_key=True),
    _interaction.unassign_detection,
], ids=["D", "U"])
def test_d_and_u_say_so_when_the_track_has_a_gap_in_this_frame(loaded_widget, monkeypatch, press):
    """D and U in a frame where the track has no detection show a message in
    napari, and change nothing."""
    w = loaded_widget
    shown = []
    monkeypatch.setattr(_interaction, "show_info", shown.append)
    w.state.track[0] = -1
    track = list(w.state.track)

    press(w)

    assert shown == ["The track has no detection in this frame."]
    assert w.state.track == track
    assert all(d.active for d in w.state.session.detections.frame(0))


def test_shift_click_adds_detection(loaded_widget, tmp_path):
    """Shift-click adds a detection where it is clicked: it is drawn and
    written to the leftover file, and the same click does not also put it
    on the track."""
    state = loaded_widget.state
    click(loaded_widget, modifiers=["Shift"], at=(20.0, 25.0))

    assert state.current_frame == 0  # the same click must not select and advance
    assert len(state.session.detections.frame(0)) == 3
    assert len(loaded_widget.viewer.layers["detections"].data) == 3
    assert "0,20,25,0,0" in read_lines(tmp_path / state.leftover_file)


def test_session_from_dataframe_with_track_no_has_prior_tracks():
    """A table with a track_no column comes from an earlier tracking run:
    the session notes that it has prior tracks, keeps each detection's
    earlier track number (prior_track), and track_no is not an extra column."""
    df = pd.DataFrame({"tframe": [0, 1], "y": [10, 12], "x": [20, 22],
                       "displ_y": [0, 0], "displ_x": [0, 0], "track_no": [7, 7]})

    session = Session.from_dataframe(df, n_frames=2)

    assert session.detections.has_prior_tracks is True
    assert session.detections[(0, 0)].prior_track == 7
    assert session.detections.extra_columns == []


def test_accept_and_delete_segment_write_the_leftover_file(tmp_path):
    """The session no longer writes files itself: after Shift-Q and Shift-Z,
    the plugin writes the leftover file, which then holds only the
    detections that are still available."""
    w = load_dataset(tmp_path, "tframe,y,x\n0,10,10\n0,50,50\n1,12,12\n1,52,52\n", n_frames=2)
    leftover = tmp_path / w.state.leftover_file

    w.state.track = [0, 0]
    _interaction.acceptTrack(w)  # Shift-Q
    assert leftover.read_text().splitlines() == ["tframe,y,x,displ_y,displ_x", "0,50,50,0,0", "1,52,52,0,0"]

    w.state.track = [1, 1]
    w.state.current_frame = 1
    _interaction.deleteSegment(w)  # Shift-Z
    assert leftover.read_text().splitlines() == ["tframe,y,x,displ_y,displ_x"]


def test_after_the_last_track_is_accepted_no_track_is_drawn(tmp_path):
    """Once the last track is accepted, nothing is proposed: the accepted
    detection and the yellow track point are no longer drawn."""
    w = load_dataset(tmp_path, "tframe,y,x\n0,10,10\n", n_frames=1)
    assert w.state.track == [0]
    assert len(w.viewer.layers["track_point"].data) == 1

    _interaction.acceptTrack(w)  # Shift-Q
    assert w.state.track is None
    assert len(w.viewer.layers["track_point"].data) == 0
    assert len(w.viewer.layers["detections"].data) == 0  # the accepted detection is not drawn


def test_save_segment_refreshes_the_counts(tmp_path):
    """W removes links (each detection of the segment keeps only its link
    to the next one), so the plugin refreshes the widget's counts after it,
    as after the other actions."""
    w = load_dataset(tmp_path, "tframe,y,x\n0,10,10\n0,50,50\n1,12,12\n1,52,52\n", n_frames=2)
    refreshed = []
    w.refresh_stats = lambda: refreshed.append(True)

    w.state.track = [0, 0]
    w.state.current_frame = 1
    _interaction.saveSegment(w)  # W

    assert refreshed


def test_u_takes_detection_off_track_and_w_fixes_across_the_gap(loaded_widget):
    """U takes frame 1's detection off the track, leaving -1; the detection
    stays available and is no longer drawn as the track's. W on frame 2 then
    fixes the link from frame 0 straight to frame 2."""
    widget = loaded_widget
    state = widget.state
    track = list(state.track)
    widget.navigator.next_image()
    _interaction.unassign_detection(widget)
    assert state.track == [track[0], -1, track[2]]
    assert state.session.detections[(1, track[1])].active  # only off the track
    assert len(widget.viewer.layers["track_point"].data) == 0

    widget.navigator.next_image()
    _interaction.saveSegment(widget)
    assert state.session.problem.fixed_links == {(0, track[0]): (2, track[2])}


def test_u_on_a_frame_without_a_track_detection_changes_nothing(loaded_widget):
    """U on a frame where the track already has no detection (-1) leaves
    the track as it is."""
    widget = loaded_widget
    widget.navigator.next_image()
    _interaction.unassign_detection(widget)
    before = list(widget.state.track)
    _interaction.unassign_detection(widget)
    assert widget.state.track == before


def test_u_key_is_bound():
    """Setting up the viewer binds U to taking the detection off the track."""
    viewer, w1, w2 = _two_widgets_on_one_viewer()
    assert any(str(k) == "U" for k in viewer.keymap)


def test_shift_r_key_resolves():
    """Setting up the viewer binds Shift+R to the widget's resolve."""
    viewer, w1, w2 = _two_widgets_on_one_viewer()
    calls = []
    w2.resolve = lambda: calls.append(1)
    shift_r = next(f for k, f in viewer.keymap.items() if str(k) == "Shift+R")
    shift_r(viewer)
    assert calls == [1]


def test_accept_writes_the_session_and_combined_files(tmp_path):
    """The session no longer writes files itself: after Shift-Q, the plugin
    appends the accepted track to the session file (numbered 1, 2, ...) and,
    once a track file has been added, to the combined file (numbered after
    that file's highest track number)."""
    w = load_dataset(tmp_path, "tframe,y,x\n0,10,10\n0,50,50\n1,12,12\n1,52,52\n", n_frames=2)
    w.state.combined_file = "combined.csv"
    w.state.max_prior_track_id = 3  # a track file with tracks 1-3 was added

    w.state.track = [0, 0]
    _interaction.acceptTrack(w)  # Shift-Q

    assert (tmp_path / w.state.session_file).read_text().splitlines() == [
        "tframe,y,x,displ_y,displ_x,track_no", "0,10,10,0,0,1", "1,12,12,0,0,1"]
    assert (tmp_path / "combined.csv").read_text().splitlines() == ["0,10,10,0,0,4", "1,12,12,0,0,4"]



def test_open_images_folder_loads_the_images(tmp_path):
    """open_images_folder loads a folder of images without a dialog: the
    images in frame order, shown from frame 0, with the slider fitted."""
    images_folder, _ = write_dataset(tmp_path, "tframe,y,x\n0,10,10\n1,10,11\n2,10,12\n", n_frames=3)
    w = stand_in_widget(ViewerModel())

    _loading.open_images_folder(w, str(images_folder))

    assert w.state.images_loaded
    assert w.state.image_files == ["0.png", "1.png", "2.png"]
    assert len(w.state.images) == 3
    assert w.state.current_frame == 0
    assert w.navigator.slider.max == 2


def test_open_detections_starts_a_tracking_session(tmp_path):
    """open_detections loads a detections file without a dialog: a new
    session with the file's detections, a proposed track, and the output
    files named after the file in its folder (the session file created
    empty)."""
    images_folder, detections_file = write_dataset(tmp_path, "tframe,y,x\n0,10,10\n1,10,11\n", n_frames=2)
    w = stand_in_widget(ViewerModel())
    _loading.open_images_folder(w, str(images_folder))

    _loading.open_detections(w, str(detections_file))

    assert w.state.csv_loaded
    detections = w.state.session.detections
    assert [len(detections.frame(t)) for t in range(detections.n_frames)] == [1, 1]
    assert w.state.track == [0, 0]
    assert w.state.output_folder == str(tmp_path)
    assert w.state.session_file.startswith("track_session_detections_")
    assert w.state.leftover_file.startswith("upd_detections_")
    assert (tmp_path / w.state.session_file).read_text() == ""


def test_open_detections_names_the_output_files_after_the_whole_file_name(tmp_path):
    """The output files are named after the detections file's whole name,
    dots included: "my.cells.csv" gives "track_session_my.cells_...".
    Before, the name was cut at its first dot, and on Windows the whole
    path ended up in the name, so loading failed."""
    images_folder, detections_file = write_dataset(tmp_path, "tframe,y,x\n0,10,10\n1,10,11\n", n_frames=2)
    detections_file = detections_file.rename(tmp_path / "my.cells.csv")
    w = stand_in_widget(ViewerModel())
    _loading.open_images_folder(w, str(images_folder))

    _loading.open_detections(w, str(detections_file))

    assert w.state.session_file.startswith("track_session_my.cells_")
    assert w.state.leftover_file.startswith("upd_my.cells_")
    assert (tmp_path / w.state.session_file).read_text() == ""


def test_open_track_file_writes_the_combined_file(tmp_path):
    """open_track_file adds a track file without a dialog: it writes the
    combined file next to the detections file, numbers new tracks after
    the file's highest track number and shows the file's path."""
    images_folder, detections_file = write_dataset(tmp_path, "tframe,y,x\n0,10,10\n1,10,11\n", n_frames=2)
    w = stand_in_widget(ViewerModel())
    _loading.open_images_folder(w, str(images_folder))
    _loading.open_detections(w, str(detections_file))
    track_file = tmp_path / "earlier_tracks.csv"
    track_file.write_text("tframe,y,x,displ_y,displ_x,track_no\n0,5,5,0,0,4\n1,6,6,0,0,4\n")

    _loading.open_track_file(w, str(track_file))

    assert w.state.max_prior_track_id == 4
    assert (tmp_path / w.state.combined_file).exists()
    assert not w.session_files.track_file_path_field.isHidden()
    assert w.session_files.images_path_field.full_path == str(images_folder)
    assert w.session_files.detections_path_field.full_path == str(detections_file)
    assert w.session_files.track_file_path_field.full_path == str(track_file)


def test_cancelled_dialogs_load_nothing(tmp_path, monkeypatch):
    """Closing a load button's dialog without choosing anything leaves the
    open dataset as it was."""
    images_folder, detections_file = write_dataset(tmp_path, "tframe,y,x\n0,10,10\n1,10,11\n", n_frames=2)
    w = stand_in_widget(ViewerModel())
    _loading.open_images_folder(w, str(images_folder))
    _loading.open_detections(w, str(detections_file))
    session, image_files = w.state.session, w.state.image_files
    monkeypatch.setattr(_loading.QFileDialog, "getExistingDirectory", lambda *args: "")
    monkeypatch.setattr(_loading.QFileDialog, "getOpenFileName", lambda *args: ("", ""))

    _loading.choose_folder(w)
    _loading.load_detections(w)
    _loading.load_track_file(w)

    assert w.state.session is session
    assert w.state.image_files == image_files
    assert w.state.combined_file == ""


def test_csv_loaded_follows_the_loaded_detections(tmp_path):
    """csv_loaded says whether detections are loaded: no before Load
    Detections, yes after it, and no again once new images clear the
    session (as a stored flag, it used to stay yes)."""
    images_folder, detections_file = write_dataset(tmp_path, DETECTIONS_CSV, n_frames=3)
    w = stand_in_widget(ViewerModel())
    assert not w.state.csv_loaded

    _loading.open_images_folder(w, str(images_folder))
    assert not w.state.csv_loaded

    _loading.open_detections(w, str(detections_file))
    assert w.state.csv_loaded

    _loading.open_images_folder(w, str(images_folder))  # new images
    assert not w.state.csv_loaded


def test_add_track_file_is_refused_after_new_images(tmp_path, monkeypatch, loaded_widget):
    """After new images are loaded, the earlier detections are gone, so Add
    Track File asks for images and detections first, opens no dialog and
    writes no combined file."""
    w = loaded_widget
    images_folder = tmp_path / "images"
    _loading.open_images_folder(w, str(images_folder))  # new images
    messages = []
    monkeypatch.setattr(_loading.QMessageBox, "information",
                        lambda parent, title, text: messages.append(title))
    dialogs = []
    monkeypatch.setattr(_loading.QFileDialog, "getOpenFileName",
                        lambda *args: dialogs.append(args) or ("", ""))

    _loading.load_track_file(w)

    assert messages == ["Load Images and Detections First."]
    assert dialogs == []
    assert w.state.combined_file == ""


# -- the tracking settings -------------------------------------------------------

# a cell at x = 100, 110, (missing), 130, 140, moving 10 px per frame
GAP_CSV = "tframe,y,x,displ_y,displ_x\n0,50,100,0,10\n1,50,110,0,10\n3,50,130,0,10\n4,50,140,0,10\n"


def gap_frames():
    """The detections of GAP_CSV, frame by frame."""
    return [[Detection(50, x, 0, 10)] for x in (100, 110)] + [[]] \
        + [[Detection(50, x, 0, 10)] for x in (130, 140)]


def load_gap_cell(w, tmp_path):
    """Load the images and GAP_CSV into the stand-in widget w."""
    images_folder, detections_file = write_dataset(tmp_path, GAP_CSV, n_frames=5)
    _loading.open_images_folder(w, str(images_folder))
    _loading.open_detections(w, str(detections_file))


def test_settings_controls_are_built_from_linking_params(qapp):
    """One control per setting, with its label, range and default: a slider
    for the linking distance (1-200 px), a number box for frames skipped
    (0-10), a choice of score, and a checkbox, ticked, for linking
    detections added by hand; they give back the default settings, and
    Apply starts off."""
    settings = TrackingSettings(on_change=lambda name: None, on_apply=lambda: None,
                                on_auto_resolve=lambda on: None, on_resolve=lambda: None)
    distance, gap, score, link_added = settings.controls
    assert (distance.name, distance.label) == ("max_distance", "Max linking distance (px)")
    assert (distance.min, distance.max, distance.value) == (1, 200, 40)
    assert (gap.name, gap.label) == ("max_gap", "Max frames skipped")
    assert (gap.min, gap.max, gap.value) == (0, 10, 0)
    assert (score.name, score.label, score.value) == ("score_func", "Score", "squared")
    assert (link_added.name, link_added.label, link_added.value) == ("link_added_detections", "Link added detections", True)
    assert settings.selection() == ("viterbi", LinkingParams())
    assert not settings.apply_button.enabled


def test_apply_is_on_only_when_loaded_settings_differ(tmp_path):
    """Apply is off before detections are loaded, and a setting chosen then
    is used when they are; after loading, Apply turns on when a setting
    differs from the one in use, and off again when it is set back."""
    w = stand_in_widget(ViewerModel())
    controls, apply = w.tracking_settings.controls, w.tracking_settings.apply_button
    controls.max_gap.value = 1
    assert not apply.enabled
    load_gap_cell(w, tmp_path)
    assert w.state.session.tracker.params.max_gap == 1
    assert not apply.enabled
    controls.max_gap.value = 0
    assert apply.enabled
    controls.max_gap.value = 1
    assert not apply.enabled


def test_apply_with_frames_skipped_bridges_a_missing_detection(tmp_path):
    """After loading the cell missing in frame 2, its track is not bridged;
    with max frames skipped 1 and Apply, it is one track with -1 in frame 2,
    shown from frame 0, and Apply is off again."""
    w = stand_in_widget(ViewerModel())
    load_gap_cell(w, tmp_path)
    assert w.state.track != [0, 0, -1, 0, 0]
    w.state.current_frame = 3
    w.tracking_settings.controls.max_gap.value = 1
    w.tracking_settings.apply_button.native.click()
    assert w.state.track == [0, 0, -1, 0, 0]
    assert w.state.current_frame == 0
    assert not w.tracking_settings.apply_button.enabled


def test_connections_show_how_many_jump_across_gaps(qapp):
    """The Connections count says how many of the connections jump over a
    frame without a detection, and says nothing when none do."""
    parent = widget.QWidget()  # never shown, so the labels open no window
    stand_in = SimpleNamespace(dets_label=widget.QLabel(parent), conns_label=widget.QLabel(parent),
                               refresh_solver_controls=lambda: None)
    for max_gap, ending in ((0, ""), (1, " (1 across gaps)")):
        stand_in.state = PluginState()
        stand_in.state.session = Session(TrackingProblem(Detections(gap_frames())), max_gap=max_gap)
        connections = stand_in.state.session.stats()["connections"]
        widget.TrackinWidget.refresh_stats(stand_in)
        assert stand_in.conns_label.text() == f"Connections: {connections}{ending}"


# Two cells 20 px apart (y = 10 and 30), moving 2 px per frame, over 3 frames
TWO_CELLS_CSV = "tframe,y,x\n0,10,10\n0,30,10\n1,10,12\n1,30,12\n2,10,14\n2,30,14\n"


@pytest.fixture
def two_cells_widget(tmp_path):
    """A stand-in widget with the images and TWO_CELLS_CSV loaded."""
    w = stand_in_widget(ViewerModel())
    images_folder, detections_file = write_dataset(tmp_path, TWO_CELLS_CSV, n_frames=3)
    _loading.open_images_folder(w, str(images_folder))
    _loading.open_detections(w, str(detections_file))
    return w


def test_tracker_panel_builds_widgets_from_params(qapp):
    """The controls are built from the settings: a slider for the linking
    distance, in whole pixels, with its label and range, whose value the settings follow, and
    which is kept when another algorithm is chosen; nothing to apply to
    before detections are loaded."""
    w = stand_in_widget(ViewerModel())
    panel = w.tracking_settings
    assert [x.name for x in panel.controls] == ["max_distance", "max_gap", "score_func", "link_added_detections"]
    slider = panel.controls.max_distance
    assert isinstance(slider, Slider)  # whole pixels only
    assert slider.label == "Max linking distance (px)"
    assert (slider.min, slider.max, slider.value) == (1.0, 200.0, 40.0)
    slider.value = 25
    panel.algorithm.value = "mincost"  # the controls are built again, with the values shown
    name, params = panel.selection()
    assert name == "mincost" and params.max_distance == 25
    assert not panel.apply_button.enabled  # nothing to apply to before detections are loaded


def test_distance_slider_previews_radius_and_applies_on_click(two_cells_widget):
    """Moving the slider draws a circle of the linking distance around the
    track's detection, which follows the slider; the distance is only used
    once Apply is clicked, which clears the circle: at 40 px each detection
    links to both detections of the next frame (8 links), at 15 px only to
    its own cell's (4 links)."""
    widget = two_cells_widget
    state, panel, layers = widget.state, widget.tracking_settings, widget.viewer.layers
    widget.navigator.next_image()
    widget.navigator.next_image()
    assert state.session.stats()["connections"] == 8  # 2 px along each cell, 20 px across
    assert not panel.apply_button.enabled
    assert _layers.LINKING_RADIUS not in layers

    panel.controls.max_distance.value = 10
    assert state.session.tracker.params.max_distance == 40  # only applied on click
    assert panel.apply_button.enabled
    d = state.session.detections[(2, state.track[2])]
    radius = layers[_layers.LINKING_RADIUS]
    assert radius.data.tolist() == [[d.y, d.x]]
    assert radius.size.tolist() == [20]
    assert layers.selection.active.name == "detections"  # clicks still reach the detections

    panel.controls.max_distance.value = 15  # the circle follows the slider
    assert radius.size.tolist() == [30]

    panel.apply_button.native.click()
    assert state.session.tracker.params.max_distance == 15
    assert state.session.stats()["connections"] == 4
    assert state.current_frame == 0
    assert not panel.apply_button.enabled
    assert len(radius.data) == 0


def test_radius_preview_follows_the_track_across_frames(two_cells_widget):
    """In another frame the circle is drawn around the track's detection
    there, and not at all in a frame where the track has none."""
    widget = two_cells_widget
    state = widget.state
    widget.tracking_settings.controls.max_distance.value = 10
    radius = widget.viewer.layers[_layers.LINKING_RADIUS]
    state.track[1] = -1

    widget.navigator.next_image()  # frame 1: the track has no detection here
    assert len(radius.data) == 0
    widget.navigator.next_image()
    d = state.session.detections[(2, state.track[2])]
    assert radius.data.tolist() == [[d.y, d.x]]


def test_radius_is_centred_on_the_predicted_position(two_cells_widget, tmp_path):
    """The circle's middle is where the detection is expected next: its
    position plus its displacement."""
    widget = two_cells_widget
    displaced = tmp_path / "displaced.csv"
    displaced.write_text("tframe,y,x,displ_y,displ_x\n0,10,10,3,4\n1,13,14,0,0\n")
    _loading.open_detections(widget, str(displaced))
    widget.tracking_settings.controls.max_distance.value = 10
    assert widget.viewer.layers[_layers.LINKING_RADIUS].data.tolist() == [[13, 14]]


def test_radius_preview_lingers_briefly_at_the_applied_value(two_cells_widget):
    """Back at the distance in use there is nothing to apply, but the circle
    stays until the timer is done."""
    widget = two_cells_widget
    panel = widget.tracking_settings
    panel.controls.max_distance.value = 20
    panel.controls.max_distance.value = 40  # back to the value in use
    radius = widget.viewer.layers[_layers.LINKING_RADIUS]
    assert len(radius.data) == 1
    assert not panel.apply_button.enabled
    widget.preview_timer.stop()  # as when its time is up
    widget.preview_timer.timeout.emit()
    assert len(radius.data) == 0
    assert len(widget.viewer.layers[_layers.NEXT_FRAME].data) == 0


def test_preview_shows_next_frame_detections_by_reachability(two_cells_widget):
    """The next frame's detections are drawn as dotted circles, in one
    color if the track's detection can be linked to them at the distance
    shown, and in another if not; a text on the image explains them until Apply."""
    widget = two_cells_widget
    state, panel = widget.state, widget.tracking_settings
    own = state.track[1]  # the same cell continues 2 px away; the other cell is 20 px away
    frame = state.session.detections.frame(1)

    def colors(*names):
        return _layers.transform_color([_layers.REACHABLE_COLOR if name == "reachable" else _layers.UNREACHABLE_COLOR
                                        for name in names for _ in _layers.RING])  # one for each dot

    panel.controls.max_distance.value = 10
    markers = widget.viewer.layers[_layers.NEXT_FRAME]
    circles = markers.data.reshape(len(frame), len(_layers.RING), 2)
    assert np.allclose(circles.mean(axis=1), [[d.y, d.x] for d in frame])
    expected = ["reachable" if i == own else "unreachable" for i in (0, 1)]
    assert np.allclose(markers.border_color, colors(*expected))
    assert np.allclose(markers.face_color, colors(*expected))
    assert widget.viewer.text_overlay.visible

    panel.controls.max_distance.value = 30  # now the other cell is within reach too
    assert np.allclose(markers.border_color, colors("reachable", "reachable"))
    assert np.allclose(markers.face_color, colors("reachable", "reachable"))

    panel.apply_button.native.click()
    assert len(markers.data) == 0
    assert not widget.viewer.text_overlay.visible


def test_next_frame_markers_hidden_in_last_frame(two_cells_widget):
    """In the last frame the circle is drawn, but there are no next
    detections to show."""
    widget = two_cells_widget
    widget.navigator.next_image()
    widget.navigator.next_image()
    widget.tracking_settings.controls.max_distance.value = 10
    layers = widget.viewer.layers
    assert len(layers[_layers.LINKING_RADIUS].data) == 1
    assert _layers.NEXT_FRAME not in layers or len(layers[_layers.NEXT_FRAME].data) == 0


def test_next_frame_markers_respect_constraints(two_cells_widget):
    """After X in frame 0 no link may leave the track's detection, so none
    of the next detections are shown as within reach."""
    widget = two_cells_widget
    _interaction.deleteAllConnections(widget)
    widget.tracking_settings.controls.max_distance.value = 25
    markers = widget.viewer.layers[_layers.NEXT_FRAME]
    assert len(markers.data) == 2 * len(_layers.RING)
    assert np.allclose(markers.border_color, _layers.transform_color([_layers.UNREACHABLE_COLOR] * len(markers.data)))


def test_switching_algorithm_keeps_fixed_segment(two_cells_widget):
    """A link fixed with W, which no tracker would choose, is kept when
    another algorithm is applied; Apply is then off again."""
    widget = two_cells_widget
    state, panel = widget.state, widget.tracking_settings
    swapped = [state.track[0], 1 - state.track[1], state.track[2]]
    state.track = list(swapped)
    state.current_frame = 1
    _interaction.saveSegment(widget)

    panel.algorithm.value = "mincost"
    assert state.session.tracker.name == "viterbi"  # only applied on click
    assert panel.apply_button.enabled
    panel.apply_button.native.click()
    assert state.session.tracker.name == "mincost"
    assert state.track[:2] == swapped[:2]
    assert not panel.apply_button.enabled


def test_failed_switch_shows_the_algorithm_still_in_use(two_cells_widget, monkeypatch):
    """If the tracker cannot be used, the drop-down and the settings go back
    to those in use, and the track being edited is kept."""
    widget = two_cells_widget
    state, panel = widget.state, widget.tracking_settings

    def fail(*args, **kwargs):
        raise RuntimeError("solver missing")

    monkeypatch.setattr(state.session, "set_tracker", fail)
    errors = []
    monkeypatch.setattr("trackin._widget.show_error", errors.append)
    track = list(state.track)
    panel.algorithm.value = "mincost"
    panel.controls.max_distance.value = 25
    panel.apply_button.native.click()
    assert errors == ["solver missing"]
    assert panel.selection() == ("viterbi", LinkingParams())
    assert state.session.tracker.name == "viterbi"
    assert state.track == track
    assert not panel.apply_button.enabled


@dataclass
class ExtraParams(LinkingParams):
    """The usual settings and one more."""
    penalty: int = field(default=3, metadata={"label": "penalty", "min": 0, "max": 9})


class ExtraTracker(ViterbiTracker):
    """Viterbi with a setting of its own."""
    name = "extra"
    label = "Extra"
    Params = ExtraParams


class MissingPackageTracker(ViterbiTracker):
    """A tracker that needs a package that is not installed."""
    name = "missing"
    label = "Missing"

    @classmethod
    def availability(cls):
        return "requires their_package"


@pytest.fixture
def more_trackers(monkeypatch):
    """Adds ExtraTracker and MissingPackageTracker to trackin's trackers."""
    trackers = {**available_trackers(), "extra": ExtraTracker, "missing": MissingPackageTracker}
    monkeypatch.setattr("trackin._settings.available_trackers", lambda: trackers)
    monkeypatch.setattr("trackin.core.trackers.registry.available_trackers", lambda: trackers)


def test_a_trackers_own_setting_is_shown_only_for_that_tracker(more_trackers, two_cells_widget):
    """Choosing a tracker with a setting of its own shows a control for it,
    at its default, and Apply uses its value; choosing another tracker
    takes the control away. The other settings keep their values."""
    state, panel = two_cells_widget.state, two_cells_widget.tracking_settings
    usual = [control.name for control in panel.controls]
    panel.controls.max_distance.value = 25
    panel.algorithm.value = "extra"
    assert [control.name for control in panel.controls] == [*usual, "penalty"]
    assert panel.controls.penalty.value == 3
    panel.controls.penalty.value = 5
    panel.apply_button.native.click()
    assert state.session.tracker.params == ExtraParams(max_distance=25, penalty=5)
    panel.algorithm.value = "viterbi"
    assert [control.name for control in panel.controls] == usual
    assert panel.selection() == ("viterbi", LinkingParams(max_distance=25))


def test_a_tracker_that_cannot_run_here_is_marked_and_refused(more_trackers, two_cells_widget, tmp_path, monkeypatch):
    """A tracker that misses a package is marked in the drop-down, with the
    reason as its tooltip. Loading detections with it shows the reason and
    keeps the dataset that is open."""
    state, panel = two_cells_widget.state, two_cells_widget.tracking_settings
    labels = [panel.algorithm.native.itemText(i) for i in range(panel.algorithm.native.count())]
    assert "Missing (unavailable)" in labels and "Extra" in labels
    panel.algorithm.value = "missing"
    assert panel.algorithm.tooltip == "requires their_package"

    shown = []
    monkeypatch.setattr(_loading.QMessageBox, "critical", lambda parent, title, text: shown.append(text))
    session = state.session
    _loading.open_detections(two_cells_widget, str(tmp_path / "detections.csv"))
    assert len(shown) == 1 and "requires their_package" in shown[0]
    assert state.session is session


def use_mincost(w):
    """Choose min-cost in the drop-down and click Apply."""
    w.tracking_settings.algorithm.value = "mincost"
    w.tracking_settings.apply_button.native.click()


def test_resolve_controls_are_shown_for_global_solvers_only(two_cells_widget):
    """The re-solve controls are hidden for Viterbi and without detections,
    and shown for min-cost, with the checkbox on and Re-solve off."""
    panel = two_cells_widget.tracking_settings
    assert panel.solver_controls.native.isHidden()  # viterbi re-proposes by itself
    use_mincost(two_cells_widget)
    assert not panel.solver_controls.native.isHidden()
    assert panel.auto_resolve.value
    assert not panel.resolve_button.enabled
    two_cells_widget.clear_detections_and_tracks()
    assert panel.solver_controls.native.isHidden()


def test_with_auto_resolve_off_edits_wait_for_resolve(two_cells_widget):
    """With the checkbox off, deleting a detection leaves the tracks
    outdated, and the widget says so; Re-solve solves again, and shows the
    new proposed track from frame 0."""
    w = two_cells_widget
    state, panel = w.state, w.tracking_settings
    use_mincost(w)
    panel.auto_resolve.value = False
    assert state.session.auto_resolve is False

    # the deleted detection's successor loses its link: that needs a re-solve
    _interaction.delete_detection(w, w.viewer.layers["detections"], use_key=True)
    assert state.session.solution_outdated
    assert panel.resolve_button.enabled
    assert panel.resolve_status.value

    state.current_frame = 1
    panel.resolve_button.native.click()
    assert not state.session.solution_outdated
    assert not panel.resolve_button.enabled
    assert not panel.resolve_status.value
    assert state.track == state.session.proposal
    assert state.current_frame == 0


def test_turning_auto_resolve_on_resolves(two_cells_widget):
    """Turning the checkbox on solves outdated tracks again; with nothing
    outdated, it keeps the track being edited."""
    w = two_cells_widget
    state, panel = w.state, w.tracking_settings
    use_mincost(w)
    panel.auto_resolve.value = False
    _interaction.delete_detection(w, w.viewer.layers["detections"], use_key=True)
    assert state.session.solution_outdated
    panel.auto_resolve.value = True
    assert not state.session.solution_outdated
    assert not panel.resolve_button.enabled

    state.track[1] = -1
    edited = list(state.track)
    panel.auto_resolve.value = False
    panel.auto_resolve.value = True
    assert state.track == edited


def test_auto_resolve_setting_is_used_when_detections_are_loaded(tmp_path):
    """The checkbox set before any detections are loaded is used when they
    are; resolve with nothing outdated does nothing."""
    w = stand_in_widget(ViewerModel())
    w.tracking_settings.auto_resolve.value = False
    w.resolve()
    load_gap_cell(w, tmp_path)
    assert w.state.session.auto_resolve is False
    track = w.state.track
    w.resolve()
    assert w.state.track is track


@pytest.fixture
def slow_warnings(monkeypatch):
    """Answers the warning before a slow MaxSAT solve with No, or with
    answers["answer"]; answers["shown"] counts how often it was shown."""
    answers = {"answer": QMessageBox.No, "shown": 0}

    def question(*args):
        answers["shown"] += 1
        return answers["answer"]

    monkeypatch.setattr("trackin._settings.QMessageBox.question", question)
    return answers


def test_only_maxsat_with_frames_skipped_warns(slow_warnings):
    """Only MaxSAT with frames skipped asks before it solves, and goes on
    only after Yes."""
    assert confirm_slow_tracker("sat", LinkingParams())
    assert confirm_slow_tracker("mincost", LinkingParams(max_gap=1))
    assert slow_warnings["shown"] == 0
    assert not confirm_slow_tracker("sat", LinkingParams(max_gap=1))
    slow_warnings["answer"] = QMessageBox.Yes
    assert confirm_slow_tracker("sat", LinkingParams(max_gap=1))
    assert slow_warnings["shown"] == 2


@pytest.mark.skipif(available_trackers()["sat"].availability() is not None, reason="needs python-sat")
def test_answering_no_to_the_maxsat_warning_changes_nothing(slow_warnings, two_cells_widget, tmp_path):
    """After No, Apply keeps the tracker in use and stays on, and loading
    keeps the dataset that is open; after Yes, MaxSAT is used."""
    w = two_cells_widget
    state, panel = w.state, w.tracking_settings
    session = state.session
    panel.algorithm.value = "sat"
    panel.controls.max_gap.value = 1
    panel.apply_button.native.click()
    assert session.tracker.name == "viterbi"
    assert panel.apply_button.enabled
    _loading.open_detections(w, str(tmp_path / "detections.csv"))
    assert state.session is session
    slow_warnings["answer"] = QMessageBox.Yes
    panel.apply_button.native.click()
    assert session.tracker.name == "sat"


def test_detections_are_loaded_with_the_chosen_algorithm(tmp_path):
    """The algorithm chosen before any detections are loaded is used when
    they are."""
    w = stand_in_widget(ViewerModel())
    w.tracking_settings.algorithm.value = "mincost"
    load_gap_cell(w, tmp_path)
    assert w.state.session.tracker.name == "mincost"
    assert not w.tracking_settings.apply_button.enabled


def test_unchanged_parameters_keep_the_edited_track(two_cells_widget):
    """Applying the settings in use changes nothing: the track as clicked
    by the user is kept."""
    widget = two_cells_widget
    state = widget.state
    state.track[1] = 1 - state.track[1]
    edited = list(state.track)
    widget.apply_settings()
    assert state.track == edited


def test_applying_max_gap_bridges_a_missing_detection(two_cells_widget, tmp_path):
    """With max frames skipped 1, the cell at y = 10, missing in frame 1,
    can be one track. The other cell's detection in frame 1 is within reach,
    so the tracker does not jump yet; once that cell's track is accepted,
    the jump is taken."""
    widget = two_cells_widget
    gap_csv = tmp_path / "gap.csv"
    gap_csv.write_text("tframe,y,x\n0,10,10\n0,30,10\n1,30,12\n2,10,14\n2,30,14\n")  # y=10 missing in frame 1
    _loading.open_detections(widget, str(gap_csv))
    state, panel = widget.state, widget.tracking_settings
    assert [0, -1, 0] not in solve(state.session.problem, max_score=40 ** 2)
    assert state.session.stats()["gap_connections"] == 0

    panel.controls.max_gap.value = 1
    assert panel.apply_button.enabled
    panel.apply_button.native.click()
    assert state.session.tracker.params.max_gap == 1
    assert [0, -1, 0] in solve(state.session.problem, max_score=40 ** 2, max_gap=1)
    # the tracker does not jump yet: the other cell's detection in frame 1 is within reach
    assert state.track == [1, 0, 1]
    assert state.session.stats()["gap_connections"] == 0

    _interaction.acceptTrack(widget)  # once it is taken, the jump is available
    assert state.track == [0, -1, 0]
    assert state.session.stats()["gap_connections"] == 1
