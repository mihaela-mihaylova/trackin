"""What every tracker has from the base class Tracker."""

import pytest

from trackin.core.detection import Detection, Detections
from trackin.core.problem import TrackingProblem
from trackin.core.scoring import LinkingParams
from trackin.core.trackers.base import GlobalSolverTracker, Tracker, best_track, tracks_from_successors

PARAMS = LinkingParams(max_distance=30)


def make_problem():
    """Two cells that do not move, 90 px apart: A in frames 0-2, B in
    frames 1-2."""
    a, b = Detection(10, 10), Detection(100, 10)
    return TrackingProblem(Detections([[a], [b, a], [a, b]]))


def test_a_tracker_must_propose_tracks_or_solve():
    """A tracker with neither propose_track nor solve is refused as soon as
    it is defined."""
    with pytest.raises(TypeError, match="propose_track"):
        class NoTracks(Tracker):
            name = "none"


def test_a_trackers_settings_must_include_the_usual_ones():
    """A tracker whose Params are not built on LinkingParams is refused as
    soon as it is defined."""
    with pytest.raises(TypeError, match="LinkingParams"):
        class OtherSettings(Tracker):
            name = "other_settings"
            Params = dict

            def solve(self):
                return []


def test_a_tracker_that_only_solves_proposes_its_best_track():
    """A tracker with only solve proposes the track of solve with the
    largest gain: A, with two links, rather than B, with one."""
    class OnlySolve(Tracker):
        name = "only_solve"

        def solve(self):
            return [[-1, 0, 1], [0, 1, 0]]

    tracker = OnlySolve(make_problem(), PARAMS)
    try:
        assert tracker.propose_track() == [0, 1, 0]
    finally:
        tracker.close()


def test_best_track_prefers_the_largest_gain_then_the_earliest_start():
    """Of two tracks with one link each, the one that starts first is best,
    whichever comes first in the list; a longer track beats both, and a
    track without detections is never chosen."""
    problem = make_problem()
    a_short, b = [0, 1, -1], [-1, 0, 1]
    assert best_track(problem, [b, a_short], PARAMS) == a_short
    assert best_track(problem, [a_short, b], PARAMS) == a_short
    assert best_track(problem, [b, [0, 1, 0]], PARAMS) == [0, 1, 0]
    assert best_track(problem, [[-1, -1, -1]], PARAMS) is None


class TryAll(GlobalSolverTracker):
    """A stand-in global solver for small problems: it tries every choice of
    links (at most one into and one out of each detection) and keeps the
    one with the largest total weight. It counts how often it solves."""
    name = "try_all"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_solved = 0

    def _solve_problem(self):
        self.n_solved += 1
        links = sorted(self._weights.items())
        best = (0.0, {})

        def choose(index, total, succ, targets):
            nonlocal best
            if total > best[0]:
                best = (total, dict(succ))
            for n in range(index, len(links)):
                (a, b), weight = links[n]
                if a not in succ and b not in targets:
                    succ[a] = b
                    choose(n + 1, total + weight, succ, targets | {b})
                    del succ[a]

        choose(0, 0.0, {}, frozenset())
        return tracks_from_successors(self.problem, best[1])


def four_cells():
    """A (0, 30) and B (0, 0) in frame 0, C (0, 20) and D (0, 50) in frame 1.
    Gains with 40 px: A -> C 1500, A -> D 1200, B -> C 1200 (B -> D is too
    far). The best choice is A -> D and B -> C (2400), not A -> C (1500)."""
    return TrackingProblem(Detections([[Detection(0, 30), Detection(0, 0)],
                                       [Detection(0, 20), Detection(0, 50)]]))


def test_a_global_solver_chooses_the_best_links_together():
    """All tracks together: A -> D and B -> C; the proposal is the track
    with the largest gain, of equal ones the one that starts first (A)."""
    tracker = TryAll(four_cells(), LinkingParams(max_distance=40))
    assert sorted(tracker.solve()) == [[0, 1], [1, 0]]
    assert tracker.propose_track() == [0, 1]
    assert tracker.stats() == {"detections": 4, "connections": 3, "gap_connections": 0}


def test_a_fixed_link_is_always_chosen():
    """W on B -> D, too far to be a link of its own: it is chosen, and A
    then takes C."""
    problem = four_cells()
    tracker = TryAll(problem, LinkingParams(max_distance=40))
    tracker.solve()
    problem.fix_links([((0, 1), (1, 1))])
    assert sorted(tracker.solve()) == [[0, 0], [1, 1]]


def test_accepting_a_track_solves_nothing_but_a_deletion_does():
    """Accepting the proposed track A -> D leaves B -> C the best, without
    solving again; deleting C takes B's link while B stays, so the problem
    is solved again."""
    problem = four_cells()
    tracker = TryAll(problem, LinkingParams(max_distance=40))
    assert tracker.propose_track() == [0, 1]
    assert tracker.n_solved == 1
    problem.remove_detections([(0, 0), (1, 1)])     # accept A -> D
    assert tracker.propose_track() == [1, 0]
    assert tracker.n_solved == 1
    problem.remove_detections([(1, 0)])             # D on C
    assert tracker.propose_track() == [1, -1]
    assert tracker.n_solved == 2


def test_with_auto_resolve_off_the_tracks_wait_until_resolved():
    """With auto_resolve off, an edit that needs solving only patches the
    tracks: W on A -> C puts that link in and drops B -> C, which it
    conflicts with; the tracks are outdated until resolve(). D on C drops
    the fixed link A -> C, so A is free again; turning auto_resolve back on
    solves at once, and A takes D."""
    problem = four_cells()
    tracker = TryAll(problem, LinkingParams(max_distance=40))
    tracker.solve()
    tracker.auto_resolve = False
    problem.fix_links([((0, 0), (1, 0))])           # W on A -> C
    assert tracker.outdated
    assert sorted(tracker.solve()) == [[-1, 1], [0, 0], [1, -1]]
    assert tracker.n_solved == 1
    tracker.resolve()
    assert not tracker.outdated and tracker.n_solved == 2
    problem.remove_detections([(1, 0)])             # D on C
    assert tracker.outdated
    tracker.auto_resolve = True
    assert not tracker.outdated and tracker.n_solved == 3
    assert sorted(tracker.solve()) == [[0, 1], [1, -1]]
