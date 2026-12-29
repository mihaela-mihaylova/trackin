"""The tracking settings in the widget: a drop-down to choose the tracker, a
control for each of its settings (the fields of its Params), built from the
field's description, and an Apply button. Below them, for trackers that
solve all tracks at once, whether to solve again after every edit, and a
Re-solve button."""

import dataclasses
import typing

from magicgui.application import use_app
from magicgui.widgets import CheckBox, ComboBox, Container, FloatSlider, Label, PushButton, Slider, create_widget
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QAbstractSpinBox, QMessageBox, QSlider

from .core.trackers import available_trackers

DEFAULT_TRACKER = "viterbi"
NUMBER_RANGE = {"min": -1e12, "max": 1e12}
BUTTON_WIDTH = 150


def _control_for(field, annotation, value):
    """The control for one setting, from its description: a slider when its
    description asks for one, a number box for other numbers, and the usual
    control otherwise (a drop-down for a choice such as the score)."""
    meta = field.metadata
    label = meta.get("label", field.name.replace("_", " "))
    label = label[:1].upper() + label[1:]
    if meta.get("unit"):
        label += f" ({meta['unit']})"
    if annotation in (int, float):
        limits = {k: meta[k] for k in ("min", "max", "step") if k in meta}
        if meta.get("widget") == "slider" and "min" in limits and "max" in limits:
            # a slider for decimals stops between the steps, so it is only used
            # when the steps are not whole numbers
            if all(float(limit).is_integer() for limit in limits.values()):
                return Slider(value=round(value), name=field.name, label=label, readout=True, **limits)
            return FloatSlider(value=value, name=field.name, label=label, readout=True, **limits)
        return create_widget(value=value, annotation=annotation, name=field.name, label=label,
                             options={**NUMBER_RANGE, **limits})
    return create_widget(value=value, annotation=annotation, name=field.name, label=label)


def _scroll_number_like_slider(slider):
    """Make scrolling over the number next to a slider move the slider too,
    so that both show the same value."""
    [bar] = slider.native.findChildren(QSlider)
    [number] = slider.native.findChildren(QAbstractSpinBox)
    number.wheelEvent = bar.wheelEvent


def confirm_slow_tracker(name, params):
    """Ask before MaxSAT solves with frames skipped, as napari does not
    respond until it is done. Returns whether to go on; always True for
    other trackers and settings."""
    if name != "sat" or params.max_gap == 0:
        return True
    answer = QMessageBox.question(
        None, "MaxSAT Can Be Slow",
        "With frames skipped, MaxSAT usually takes seconds, but on some movies it can take minutes or longer, "
        "and napari does not respond until it is done.\n\n"
        "Min-cost flow also finds a global optimum and is usually faster.\n\nUse MaxSAT anyway?",
        QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
    return answer == QMessageBox.Yes


class TrackingSettings:
    """The drop-down with the trackers, a control for each setting of the
    chosen one, and Apply; then the re-solve controls. `on_change(name)`
    runs after the tracker ("algorithm") or the setting `name` changes,
    `on_apply()` when Apply is clicked, `on_auto_resolve(on)` when the re-solve checkbox is clicked
    (it needs no Apply), and `on_resolve()` when Re-solve is clicked."""

    def __init__(self, on_change, on_apply, on_auto_resolve, on_resolve):
        self.on_change = on_change
        self.trackers = available_trackers()
        choices = []
        for name, cls in self.trackers.items():
            label = cls.label or name
            if cls.availability() is not None:
                label += " (unavailable)"
            choices.append((label, name))
        self.algorithm_label = Label(value="Algorithm")
        self.algorithm = ComboBox(choices=choices, value=DEFAULT_TRACKER)
        self.algorithm.changed.connect(lambda *_: self._algorithm_changed())
        self.controls = Container(labels=True)
        self._build_controls()
        self.apply_button = PushButton(text="Apply")
        self.apply_button.tooltip = "Track with these settings from now on, keeping all edits, and propose a new track"
        self.apply_button.enabled = False
        self.apply_button.changed.connect(lambda *_: on_apply())

        self.auto_resolve = CheckBox(text="Re-solve after every edit", value=True)
        self.auto_resolve.tooltip = (
            "Find the best tracks again after each edit that may change them.\n"
            "Turn off to only patch the tracks after edits (valid, but maybe not the best)\n"
            "and re-solve when you choose.")
        self.auto_resolve.changed.connect(lambda value: on_auto_resolve(bool(value)))
        self.resolve_button = PushButton(text="Re-solve")
        self.resolve_button.tooltip = "Find the best tracks for all edits so far and propose a new track (Shift+R)"
        self.resolve_button.enabled = False
        self.resolve_button.changed.connect(lambda *_: on_resolve())
        self.resolve_status = Label(value="")
        self.resolve_status.native.setStyleSheet("color: #ff4d4d;")  # a red that is readable on napari's dark theme
        resolve_row = Container(widgets=[self.auto_resolve, self.resolve_button], layout="horizontal", labels=False)
        self.solver_controls = Container(widgets=[resolve_row, self.resolve_status], labels=False)
        self.solver_controls.visible = False
        # no labels here: an empty one would indent the groups
        algorithm_row = Container(widgets=[self.algorithm_label, self.algorithm], layout="horizontal", labels=False)
        self.container = Container(widgets=[algorithm_row, self.controls, self.apply_button, self.solver_controls],
                                   labels=False)
        for container in (self.container, algorithm_row, self.controls, resolve_row, self.solver_controls):
            container.margins = (0, 0, 0, 0)
            container.native.layout().setSpacing(14)
        algorithm_row.native.layout().setSpacing(10)  # as between the settings' labels and controls
        # the two buttons below each other on the right
        for button in (self.apply_button, self.resolve_button):
            button.native.setFixedWidth(BUTTON_WIDTH)
        self.container.native.layout().setAlignment(self.apply_button.native, Qt.AlignRight)
        self.solver_controls.margins = (0, 10, 0, 0)  # apart from the settings

    def _algorithm_changed(self):
        self._build_controls()
        self.on_change("algorithm")

    def _build_controls(self):
        """Make a control for each setting of the chosen tracker. A setting
        that was shown before keeps its value; another starts at its
        default."""
        cls = self.trackers[self.algorithm.value]
        # what the tracker is missing, if it cannot run here
        self.algorithm.tooltip = cls.availability() or ""
        shown = {control.name: control.value for control in self.controls}
        hints = typing.get_type_hints(cls.Params)
        defaults = cls.Params()
        self.controls.clear()
        for f in dataclasses.fields(cls.Params):
            control = _control_for(f, hints[f.name], shown.get(f.name, getattr(defaults, f.name)))
            control.changed.connect(lambda *_, name=f.name: self.on_change(name))
            if isinstance(control, (Slider, FloatSlider)):
                _scroll_number_like_slider(control)
            self.controls.append(control)
        # as wide as the settings' labels, so that the drop-down lines up with
        # their controls (a checkbox has its text beside it instead)
        text_width = use_app().get_obj("get_text_width")
        self.algorithm_label.min_width = max(
            (text_width(control.label) for control in self.controls if not isinstance(control, CheckBox)), default=0)

    @property
    def native(self):
        return self.container.native

    def selection(self):
        """The name of the chosen tracker and the settings shown; raises
        ValueError for invalid values."""
        name = self.algorithm.value
        return name, self.trackers[name].Params(**{control.name: control.value for control in self.controls})

    def show_solver_state(self, deferrable, outdated):
        """Show the re-solve controls only for a tracker whose re-solving can
        be put off, and whether its tracks are outdated."""
        self.solver_controls.visible = deferrable
        self.resolve_button.enabled = outdated
        self.resolve_status.value = "Tracks are outdated" if outdated else ""

    def show(self, name, params):
        """Show this tracker and these settings, e.g. those still in use."""
        self.algorithm.value = name
        for control in self.controls:
            control.value = getattr(params, control.name)
