"""A stand-in for the Trackin widget, for tests of the plugin's functions."""

from types import MethodType, SimpleNamespace

from trackin._navigation import Navigator
from trackin._session_files import ElidedPathLabel, SessionFilesPanel
from trackin._settings import TrackingSettings
from trackin._widget import TrackinWidget
from trackin.plugin_state import PluginState


def stand_in_widget(viewer=None):
    """A stand-in for the Trackin widget, with the parts the plugin's
    functions use: its own state, the given viewer, its own Navigator,
    track file label, Session Files panel and tracking settings controls,
    the widget's own update_file_paths_display, clear_detections_and_tracks,
    settings_changed and apply_settings, and focus/refresh_stats doing
    nothing. A real widget would need a napari window, which the test
    machines don't all have."""
    w = SimpleNamespace(state=PluginState(), viewer=viewer,
                        focus=lambda: None, refresh_stats=lambda: None)
    w.navigator = Navigator(w)
    w.track_file_label = ElidedPathLabel()
    w.session_files = SessionFilesPanel()
    w.update_file_paths_display = MethodType(TrackinWidget.update_file_paths_display, w)
    w.clear_detections_and_tracks = MethodType(TrackinWidget.clear_detections_and_tracks, w)
    w.settings_changed = MethodType(TrackinWidget.settings_changed, w)
    w.apply_settings = MethodType(TrackinWidget.apply_settings, w)
    w.tracking_settings = TrackingSettings(on_change=w.settings_changed, on_apply=w.apply_settings)
    return w
