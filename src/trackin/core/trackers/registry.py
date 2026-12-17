"""Choosing a tracker by its name, e.g. "viterbi".

Trackers are found under the entry-point group "trackin.trackers". A package
that adds a tracker of its own (a class built on Tracker) declares it in its
pyproject.toml:

    [project.entry-points."trackin.trackers"]
    my_tracker = "my_package.module:MyTracker"

Once that package is installed, its tracker is available under that name.
Trackin's own trackers are always available, also when trackin is used from
its source folder without being installed."""

import importlib
import warnings
from importlib.metadata import entry_points

from .base import Tracker

# the entry-point group the trackers are declared under
ENTRY_POINT_GROUP = "trackin.trackers"

# trackin's own trackers: their names, and where each is ("module:class")
_BUILTINS = {
    "viterbi": "trackin.core.trackers.viterbi:ViterbiTracker",
    "mincost": "trackin.core.trackers.mincost:MinCostFlowTracker",
    "sat": "trackin.core.trackers.sat:SatTracker",
}


def _load(target):
    """The class at `target`, given as "module:class"."""
    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name)


def available_trackers():
    """Every tracker, by its name: trackin's own first, then those of other
    installed packages. A name already taken (e.g. trackin's own trackers,
    which trackin also declares) is skipped; a tracker that cannot be
    loaded, or is not built on Tracker, is left out with a warning. Check
    `availability()` before using one that needs an extra package."""
    trackers = {name: _load(target) for name, target in _BUILTINS.items()}
    for entry in entry_points(group=ENTRY_POINT_GROUP):
        if entry.name in trackers:
            continue
        try:
            cls = entry.load()
        except Exception as e:  # a broken package must not stop the others
            warnings.warn(f"Could not load tracker {entry.name!r}: {e}", stacklevel=2)
            continue
        if not (isinstance(cls, type) and issubclass(cls, Tracker)):
            warnings.warn(f"Entry point {entry.name!r} is not a Tracker subclass", stacklevel=2)
            continue
        trackers[entry.name] = cls
    return trackers


def get_tracker(name):
    """The tracker called `name`, e.g. get_tracker("viterbi") is
    ViterbiTracker."""
    trackers = available_trackers()
    if name not in trackers:
        raise KeyError(f"Unknown tracker {name!r}; available: {sorted(trackers)}")
    return trackers[name]


def create_tracker(name_or_cls, problem, params=None, **kwargs):
    """A tracker for `problem`, given by its name (e.g. "viterbi") or its
    class, with the tracking settings `params` and single settings given by
    name (see Tracker). Refused, with the reason, if the tracker cannot run
    here (see Tracker.availability)."""
    cls = get_tracker(name_or_cls) if isinstance(name_or_cls, str) else name_or_cls
    reason = cls.availability()
    if reason is not None:
        raise RuntimeError(f"Tracker {cls.name!r} is not available: {reason}")
    return cls(problem, params, **kwargs)
