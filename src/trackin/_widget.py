import os
from magicgui.widgets import PushButton
from qtpy.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget
from qtpy.QtCore import QSize, Qt, QTimer
import numpy as np
from napari.utils.notifications import show_error, show_info
from .plugin_state import PluginState
from . import _loading
from ._help_dialog import show_help
from ._interaction import show_messages, use_proposed_track
from ._layers import draw_linking_preview, update_image
from ._session_files import SessionFilesPanel
from ._navigation import Navigator
from ._settings import TrackingSettings, confirm_slow_tracker
from ._viewer_setup import initialize_viewer
from .core.session import Session

# how long the linking distance stays drawn after its slider moved, in ms,
# even when the slider is back at the distance in use
PREVIEW_TIME = 1500


class ScrollArea(QScrollArea):
    """Scrolls its content up and down when it does not fit, and is always
    wide enough for it. Keys are left to the viewer's shortcuts (the arrow
    keys change the frame, not the scroll position)."""

    def __init__(self, content):
        super().__init__()
        self.setWidget(content)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setFocusPolicy(Qt.NoFocus)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

    def minimumSizeHint(self):
        width = self.widget().minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width()
        return QSize(width, super().minimumSizeHint().height())

    def sizeHint(self):
        return QSize(self.minimumSizeHint().width(), self.widget().sizeHint().height())

    def keyPressEvent(self, event):
        event.ignore()


def as_section(widget):
    """Give the widget a slightly different background, with round corners, to
    set it apart from the other sections. Returns the widget."""
    widget.setObjectName("section")
    widget.setAttribute(Qt.WA_StyledBackground)
    # .QWidget: only the plain containers inside, not the buttons and boxes
    widget.setStyleSheet("#section { background-color: rgba(128, 128, 128, 30); border-radius: 6px; }"
                         "#section .QWidget, #section QLabel, #section QCheckBox, #section QSlider"
                         " { background-color: transparent; }")
    widget.layout().setContentsMargins(10, 10, 10, 10)
    return widget


class TrackinWidget(QWidget):
    """Dock widget for the plugin interface. napari's dock-widget injection
    only introspects a widget *class's* __init__ signature for a
    napari_viewer parameter (a plain function's own .__init__ is just the
    generic one every function object inherits, so this used to be a bare
    function and never actually received the real viewer -- see
    _instantiate_dock_widget in napari's qt_main_window.py). napari
    automatically passes in the currently active viewer when this is
    instantiated as a dock widget via the Plugins menu."""

    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.state = PluginState()
        self.navigator = Navigator(self)
        initialize_viewer(self)

        # Everything is in a scroll area, so that nothing is cut off when the
        # window is small
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 20, 0)  # room on the right for the scroll bar
        layout.setSpacing(14)

        # Small round help button, opens a dialog listing keyboard/mouse shortcuts
        help_button = QPushButton("?")
        help_button.setFixedSize(24, 24)
        help_button.setToolTip("Help")
        help_button.setCursor(Qt.PointingHandCursor)
        help_button.setStyleSheet(
            "QPushButton {"
            "  background-color: #2b7de9;"
            "  color: white;"
            "  border: none;"
            "  border-radius: 12px;"
            "  font-weight: bold;"
            "}"
            "QPushButton:hover { background-color: #4a90f0; }"
            "QPushButton:pressed { background-color: #1c5fc2; }"
        )
        help_button.clicked.connect(show_help)
        layout.addWidget(help_button, alignment=Qt.AlignRight)

        # The three load buttons, each calling its function with this widget
        self.load_images_button = PushButton(text="Load Images")
        self.load_images_button.tooltip = (
            "Select a folder of image frames.\n"
            "Files must be named with numeric filenames (e.g. 0.png, 1.png, ...),\n"
            "one per frame, using a supported format: jpg, jpeg, png, tif, tiff, bmp, gif."
        )
        self.load_images_button.changed.connect(lambda: _loading.choose_folder(self))
        self.load_detections_button = PushButton(text="Load Detections")
        self.load_detections_button.tooltip = (
            "Select a CSV of detections for the loaded image frames.\n"
            "Required columns: tframe, y, x.\n"
            "Optional columns: displ_y, displ_x (default to 0 if omitted),\n"
            "and track_no (include it if these detections are already tracked).\n"
            "Any other columns (e.g. label, area) are kept and written to the\n"
            "output files; detections added by hand get -1 in them."
        )
        self.load_detections_button.changed.connect(lambda: _loading.load_detections(self))
        self.add_track_file_button = PushButton(text="Add Track File")
        self.add_track_file_button.tooltip = (
            "Select a CSV of tracks accepted in a previous session, so new tracks\n"
            "continue numbering from where that session left off.\n"
            "Must start with these columns, in this order:\n"
            "tframe, y, x, displ_y, displ_x, track_no.\n"
            "Any further columns (e.g. label, area) are kept."
        )
        self.add_track_file_button.changed.connect(lambda: _loading.load_track_file(self))
        load_row = QHBoxLayout()
        load_row.setSpacing(6)
        for button in (self.load_images_button, self.load_detections_button, self.add_track_file_button):
            load_row.addWidget(button.native)
        layout.addLayout(load_row)
        layout.addSpacing(8)

        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(PREVIEW_TIME)
        self.preview_timer.timeout.connect(lambda: draw_linking_preview(self))

        # The tracker and its settings (linking distance, frames skipped, ...),
        # used when detections are loaded, and changed later with Apply
        self.tracking_settings = TrackingSettings(on_change=self.settings_changed,
                                                  on_apply=self.apply_settings,
                                                  on_auto_resolve=self.set_auto_resolve,
                                                  on_resolve=self.resolve)
        layout.addWidget(as_section(self.tracking_settings.native))

        layout.addWidget(as_section(self.navigator.container.native))  # Add the slider widget

        # The Session Files panel with the output files' paths, hidden until a
        # detections file is loaded; update_file_paths_display() fills it in
        self.session_files = SessionFilesPanel()
        layout.addWidget(as_section(self.session_files))
        layout.addStretch()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(ScrollArea(content))

        # The Detections and Connections counts, shown once there is a graph;
        # below the scroll area, so that they are always visible
        self.dets_label = QLabel()
        self.conns_label = QLabel()
        counts_row = QHBoxLayout()
        counts_row.setContentsMargins(13, 8, 20, 12)
        counts_row.addWidget(self.dets_label)
        counts_row.addWidget(self.conns_label)
        counts_row.addStretch()
        outer.addLayout(counts_row)
        self.refresh_stats()

        # Set focus policy and initially focus the widget
        self.setFocusPolicy(Qt.StrongFocus)
        self.setFocus()
        self.viewer.window._qt_viewer.dockLayerList.setVisible(False)
        self.viewer.window._qt_viewer.dockLayerControls.setVisible(False)

    def focus(self):
        """Move keyboard focus back to the widget so shortcuts keep working."""
        self.setFocus()

    def refresh_stats(self):
        """Show the current number of detections and connections, or hide
        the counts when no detections file is loaded; and bring the re-solve
        controls up to date."""
        state = self.state
        loaded = state.csv_loaded
        if loaded:
            counts = state.session.stats()
            state.n_detections_shown = counts["detections"]
            state.n_connections_shown = counts["connections"]
            self.dets_label.setText(f"Detections: {state.n_detections_shown}")
            gaps = counts["gap_connections"]
            self.conns_label.setText(f"Connections: {state.n_connections_shown}"
                                     + (f" ({gaps} across gaps)" if gaps else ""))
        self.dets_label.setVisible(loaded)
        self.conns_label.setVisible(loaded)
        self.refresh_solver_controls()

    def refresh_solver_controls(self):
        """Show the re-solve controls if the tracker in use has them, with
        whether its tracks are outdated."""
        session = self.state.session
        deferrable = self.state.csv_loaded and session.tracker.deferrable
        self.tracking_settings.show_solver_state(deferrable, deferrable and session.solution_outdated)

    def settings_changed(self, name=None):
        """Enable Apply only when detections are loaded and the tracker and
        settings shown are valid and differ from those in use; and draw or
        clear the preview of the linking distance. `name` is the setting that
        changed, if one did."""
        if name == "max_distance":
            self.preview_timer.start()
        try:
            shown = self.tracking_settings.selection()
        except ValueError:
            shown = None
        tracker = self.state.session.tracker
        self.tracking_settings.apply_button.enabled = (
            self.state.csv_loaded and shown is not None
            and shown != (tracker.name, tracker.params))
        draw_linking_preview(self)

    def preview_params(self):
        """The settings shown, if their linking distance is to be drawn: while
        it differs from the one in use, and for a moment after its slider
        moved. None otherwise."""
        if not self.state.csv_loaded:
            return None
        try:
            _, params = self.tracking_settings.selection()
        except ValueError:
            return None
        in_use = self.state.session.tracker.params.max_distance
        return params if params.max_distance != in_use or self.preview_timer.isActive() else None

    def apply_settings(self):
        """Track with the tracker and settings shown from now on, keeping all
        edits, and show the new proposed track from frame 0, as it may differ
        from the old one in any frame. If the tracker cannot be used, say why
        and show the one still in use."""
        name, params = self.tracking_settings.selection()
        old = self.state.session.tracker
        if (name, params) == (old.name, old.params):
            return      # nothing to change; re-proposing would only throw away the track being edited
        if not confirm_slow_tracker(name, params):
            return
        try:
            messages = self.state.session.set_tracker(name, params)
        except RuntimeError as e:
            show_error(str(e))
            self.tracking_settings.show(old.name, old.params)
            self.preview_timer.stop()
            draw_linking_preview(self)
            return
        self.preview_timer.stop()      # the new distance is in use: nothing to preview
        if name != old.name:
            show_info(f"Switched to {self.state.session.tracker.label or name}.")
        self.show_new_proposal(messages)
        self.settings_changed()        # Apply off again: these settings are now in use

    def show_new_proposal(self, messages):
        """Show the session's new proposed track, from frame 0, and the
        messages that came with it."""
        show_messages(messages)
        use_proposed_track(self)
        self.state.current_frame = 0
        self.navigator.slider.value = self.state.current_frame
        update_image(self)
        self.refresh_stats()
        self.focus()

    def set_auto_resolve(self, on):
        """Solve again after every edit, or only patch the tracks until
        resolve(). Turning it on solves again if the tracks are outdated, and
        shows the new proposed track. Before detections are loaded there is
        nothing to do: the checkbox is read when they are."""
        if not self.state.csv_loaded:
            return
        session = self.state.session
        was_outdated = session.solution_outdated
        session.auto_resolve = on
        if was_outdated:
            self.show_new_proposal(session.propose())

    def resolve(self):
        """Re-solve or Shift+R: if the tracks are outdated, solve again and
        show the new proposed track."""
        if self.state.csv_loaded and self.state.session.solution_outdated:
            self.show_new_proposal(self.state.session.resolve())

    def update_file_paths_display(self):
        """Show the files' paths once a detections file is loaded,
        or hide the Session Files panel when there is none."""
        state = self.state
        if not state.csv_loaded:
            self.session_files.hide_all()
            return
        track_file, combined = None, None
        if state.max_prior_track_id is not None:
            track_file = state.track_file
            combined = os.path.join(state.output_folder, state.combined_file)
        self.session_files.show_paths(
            state.images_folder,
            state.detections_file,
            os.path.join(state.output_folder, state.leftover_file),
            os.path.join(state.output_folder, state.session_file),
            track_file,
            combined,
        )

    def clear_detections_and_tracks(self):
        """Explicitly clear detection points and track lines from the Napari viewer."""

        # Check and clear the 'detections' layer if it exists
        if 'detections' in self.viewer.layers:
            self.viewer.layers['detections'].data = np.empty((0, 2))
            self.state.point_indices = []
            self.viewer.layers['detections'].refresh()  # Ensure the layer refreshes

        # Check and clear the 'track_point' layer if it exists
        if 'track_point' in self.viewer.layers:
            self.viewer.layers['track_point'].data = np.empty((0, 2))

        # Check and clear the 'track_lines' layer if it exists
        if 'track_lines' in self.viewer.layers:
            self.viewer.layers['track_lines'].data = np.empty((0, 2, 2))
            self.viewer.layers['track_lines'].refresh()  # Ensure the layer refreshes

        # A fresh session: no detections, graph or tracks, and no output files.
        self.state.session = Session()
        self.state.clear_files()
        self.state.track = []
        self.state.n_detections_shown = None
        self.state.n_connections_shown = None

        # There are no detections now, so nothing to show in the Session Files panel
        self.session_files.hide_all()

        # There is no graph now, so this hides the widget's counts
        self.refresh_stats()
        # and there are no detections to apply settings to
        self.settings_changed()

        print("Cleared all detections and tracks.")
