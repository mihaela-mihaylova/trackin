"""The tracking settings in the widget: a drop-down to choose the tracker, a
control for each of its settings (the fields of its Params), built from the
field's description, and an Apply button."""

import dataclasses
import typing

from magicgui.widgets import ComboBox, Container, FloatSlider, PushButton, Slider, create_widget

from .core.trackers import available_trackers

DEFAULT_TRACKER = "viterbi"
NUMBER_RANGE = {"min": -1e12, "max": 1e12}


def _control_for(field, annotation, value):
    """The control for one setting, from its description: a slider when its
    description asks for one, a number box for other numbers, and the usual
    control otherwise (a drop-down for a choice such as the score)."""
    meta = field.metadata
    label = meta.get("label", field.name.replace("_", " "))
    if meta.get("unit"):
        label += f" ({meta['unit']})"
    if annotation in (int, float):
        limits = {k: meta[k] for k in ("min", "max", "step") if k in meta}
        if meta.get("widget") == "slider" and "min" in limits and "max" in limits:
            slider = FloatSlider if annotation is float else Slider
            return slider(value=value, name=field.name, label=label, readout=True, **limits)
        return create_widget(value=value, annotation=annotation, name=field.name, label=label,
                             options={**NUMBER_RANGE, **limits})
    return create_widget(value=value, annotation=annotation, name=field.name, label=label)


class TrackingSettings:
    """The drop-down with the trackers, a control for each setting of the
    chosen one, and Apply. `on_change()` runs after any of them changes,
    `on_apply()` when Apply is clicked."""

    def __init__(self, on_change, on_apply):
        self.on_change = on_change
        self.trackers = available_trackers()
        choices = []
        for name, cls in self.trackers.items():
            label = cls.label or name
            if cls.availability() is not None:
                label += " (unavailable)"
            choices.append((label, name))
        self.algorithm = ComboBox(label="Algorithm", choices=choices, value=DEFAULT_TRACKER)
        self.algorithm.changed.connect(lambda *_: self._algorithm_changed())
        self.controls = Container(labels=True)
        self._build_controls()
        self.apply_button = PushButton(text="Apply")
        self.apply_button.tooltip = "Track with these settings from now on, keeping all edits, and propose a new track"
        self.apply_button.enabled = False
        self.apply_button.changed.connect(lambda *_: on_apply())
        self.container = Container(widgets=[self.algorithm, self.controls, self.apply_button])

    def _algorithm_changed(self):
        self._build_controls()
        self.on_change()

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
            control.changed.connect(lambda *_: self.on_change())
            self.controls.append(control)

    @property
    def native(self):
        return self.container.native

    def selection(self):
        """The name of the chosen tracker and the settings shown; raises
        ValueError for invalid values."""
        name = self.algorithm.value
        return name, self.trackers[name].Params(**{control.name: control.value for control in self.controls})

    def show(self, name, params):
        """Show this tracker and these settings, e.g. those still in use."""
        self.algorithm.value = name
        for control in self.controls:
            control.value = getattr(params, control.name)
