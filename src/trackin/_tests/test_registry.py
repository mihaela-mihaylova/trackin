"""Choosing a tracker by its name."""

import pytest

from trackin.core.detection import Detection, Detections
from trackin.core.problem import TrackingProblem
from trackin.core.scoring import LinkingParams
from trackin.core.session import Session
from trackin.core.trackers import registry
from trackin.core.trackers.registry import available_trackers, create_tracker, get_tracker
from trackin.core.trackers.viterbi import ViterbiTracker


def make_problem():
    """One detection in each of two frames, 10 px apart."""
    return TrackingProblem(Detections([[Detection(0, 0)], [Detection(0, 10)]]))


def test_viterbi_is_available_by_its_name():
    """The Viterbi tracker is found by its name."""
    assert available_trackers()["viterbi"] is ViterbiTracker
    assert get_tracker("viterbi") is ViterbiTracker


def test_an_unknown_name_says_which_trackers_there_are():
    """Asking for a tracker that does not exist names the ones that do."""
    with pytest.raises(KeyError, match="viterbi"):
        get_tracker("nonexistent")


def test_create_tracker_by_name_or_class_with_settings():
    """create_tracker makes the tracker given by its name or its class, for
    the problem, with the settings given."""
    problem = make_problem()
    by_name = create_tracker("viterbi", problem, LinkingParams(max_distance=30), max_gap=1)
    by_class = create_tracker(ViterbiTracker, problem)
    assert type(by_name) is ViterbiTracker and type(by_class) is ViterbiTracker
    assert by_name.problem is problem
    assert by_name.params == LinkingParams(max_distance=30, max_gap=1)
    assert by_class.propose_track() == [0, 0]


class OtherTracker(ViterbiTracker):
    """A tracker of another kind, for the tests."""
    name = "other"


def test_a_session_keeps_its_kind_of_tracker_when_the_settings_change():
    """The session uses the tracker it was given (Viterbi by default), and
    a new one of the same kind after its settings change."""
    assert type(Session(make_problem()).tracker) is ViterbiTracker
    session = Session(make_problem(), tracker=OtherTracker)
    session.set_params(max_gap=1)
    assert type(session.tracker) is OtherTracker
    assert session.tracker.params.max_gap == 1


class FakeEntryPoint:
    """An entry point as another installed package would declare it: a
    name, where the tracker is (value), and load() to get it."""

    def __init__(self, name, value, load):
        self.name = name
        self.value = value
        self.load = load


def broken():
    raise ImportError("no module named 'their_package'")


def test_trackers_of_other_packages_are_available(monkeypatch):
    """A tracker another package declares under "trackin.trackers" is
    available by its name, after trackin's own; one with a name already
    taken is skipped, and one that cannot be loaded or is not built on
    Tracker is left out with a warning."""
    declared = [
        FakeEntryPoint("other", "their_package:OtherTracker", lambda: OtherTracker),
        FakeEntryPoint("broken", "their_package:Broken", broken),
        FakeEntryPoint("not_a_tracker", "their_package:make", lambda: dict),
        FakeEntryPoint("viterbi", "their_package:Viterbi", lambda: OtherTracker),
    ]

    def fake_entry_points(group):
        return declared if group == "trackin.trackers" else []

    monkeypatch.setattr(registry, "entry_points", fake_entry_points)
    with pytest.warns(UserWarning) as warned:
        trackers = available_trackers()
    assert list(trackers) == ["viterbi", "mincost", "sat", "other"]
    assert trackers["viterbi"] is ViterbiTracker
    assert len(warned) == 2
    with pytest.warns(UserWarning):
        tracker = create_tracker("other", make_problem())
    assert type(tracker) is OtherTracker


class MissingPackageTracker(ViterbiTracker):
    """A tracker that needs a package that is not installed."""
    name = "missing"

    @classmethod
    def availability(cls):
        return "requires their_package (pip install their_package)"


def test_a_tracker_that_cannot_run_here_is_refused_with_the_reason():
    """create_tracker refuses a tracker whose availability() names what it
    is missing, and says what that is; trackin's own Viterbi needs
    nothing."""
    assert ViterbiTracker.availability() is None
    with pytest.raises(RuntimeError, match="requires their_package"):
        create_tracker(MissingPackageTracker, make_problem())


def test_the_trackers_can_be_imported_from_the_trackers_package():
    """Tracker and the registry functions are importable from
    trackin.core.trackers."""
    from trackin.core import trackers
    assert trackers.create_tracker is create_tracker
    assert trackers.get_tracker("viterbi") is ViterbiTracker
