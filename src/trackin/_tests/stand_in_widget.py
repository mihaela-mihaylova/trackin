"""A stand-in for the Trackin widget, for tests of the plugin's functions."""

from types import MethodType, SimpleNamespace

from qtpy.QtCore import QTimer

from trackin._navigation import Navigator
from trackin._layers import draw_linking_preview
from trackin._session_files import SessionFilesPanel
from trackin._settings import TrackingSettings
from trackin._widget import TrackinWidget
from trackin.plugin_state import PluginState


def stand_in_widget(viewer=None):
    """A stand-in for the Trackin widget, with the parts the plugin's
    functions use: its own state, the given viewer, its own Navigator,
    Session Files panel, tracking settings controls and preview timer,
    the widget's own update_file_paths_display, clear_detections_and_tracks,
    settings_changed, preview_params, apply_settings and re-solve methods,
    refresh_stats updating only the re-solve controls, and focus doing nothing. A real widget would need a napari window, which the test
    machines don't all have."""
    w = SimpleNamespace(state=PluginState(), viewer=viewer,
                        focus=lambda: None)
    w.navigator = Navigator(w)
    w.session_files = SessionFilesPanel()
    w.update_file_paths_display = MethodType(TrackinWidget.update_file_paths_display, w)
    w.clear_detections_and_tracks = MethodType(TrackinWidget.clear_detections_and_tracks, w)
    w.preview_timer = QTimer()
    w.preview_timer.setSingleShot(True)
    w.preview_timer.timeout.connect(lambda: draw_linking_preview(w))
    w.preview_params = MethodType(TrackinWidget.preview_params, w)
    w.settings_changed = MethodType(TrackinWidget.settings_changed, w)
    w.apply_settings = MethodType(TrackinWidget.apply_settings, w)
    w.show_new_proposal = MethodType(TrackinWidget.show_new_proposal, w)
    w.set_auto_resolve = MethodType(TrackinWidget.set_auto_resolve, w)
    w.resolve = MethodType(TrackinWidget.resolve, w)
    w.refresh_stats = MethodType(TrackinWidget.refresh_solver_controls, w)
    w.tracking_settings = TrackingSettings(on_change=w.settings_changed, on_apply=w.apply_settings,
                                           on_auto_resolve=w.set_auto_resolve, on_resolve=w.resolve)
    return w
