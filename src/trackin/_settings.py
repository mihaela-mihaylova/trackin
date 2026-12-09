"""The tracking settings in the widget: a control for each field of
LinkingParams, built from the field's description, and an Apply button."""

import dataclasses
import typing

from magicgui.widgets import Container, FloatSlider, PushButton, Slider, create_widget

from .core.scoring import LinkingParams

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
    """A control for each tracking setting, and Apply. `on_change()` runs
    after any control changes, `on_apply()` when Apply is clicked."""

    def __init__(self, on_change, on_apply):
        hints = typing.get_type_hints(LinkingParams)
        defaults = LinkingParams()
        self.controls = Container(labels=True)
        for f in dataclasses.fields(LinkingParams):
            control = _control_for(f, hints[f.name], getattr(defaults, f.name))
            control.changed.connect(lambda *_: on_change())
            self.controls.append(control)
        self.apply_button = PushButton(text="Apply")
        self.apply_button.tooltip = "Track with these settings from now on, keeping all edits, and propose a new track"
        self.apply_button.enabled = False
        self.apply_button.changed.connect(lambda *_: on_apply())
        self.container = Container(widgets=[self.controls, self.apply_button])

    @property
    def native(self):
        return self.container.native

    def selection(self):
        """The settings shown; raises ValueError for invalid values."""
        return LinkingParams(**{control.name: control.value for control in self.controls})
