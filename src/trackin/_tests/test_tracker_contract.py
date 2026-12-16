"""What every tracker must do. These tests run for each tracker that can run
here (see TRACKERS), so a tracker added under the entry-point group is
checked as well."""

import random

import pytest

from trackin._tests.test_gaps import TRACKERS, check_valid_tracks, make_problem
from trackin.core.scoring import LinkingParams, LinkTable, track_links
from trackin.core.session import Session
from trackin.core.trackers import available_trackers, create_tracker

# Two cells moving right in parallel, plus a stray detection, over 5 frames.
ROWS = [
    (0, 10, 10), (0, 30, 10),
    (1, 10, 14), (1, 30, 14), (1, 60, 60),
    (2, 10, 18), (2, 30, 18),
    (3, 10, 22), (3, 30, 22),
    (4, 10, 26), (4, 30, 26),
]
PARAMS = LinkingParams(max_distance=30)


def tracker_for(name, problem, params=PARAMS):
    """The tracker of that name for the problem."""
    return create_tracker(name, problem, params)


def links_of(tracks):
    """All links of the tracks."""
    return {link for track in tracks for link in track_links(track)}


def detections_of(tracks):
    """All detections of the tracks, sorted."""
    return sorted((t, i) for track in tracks for t, i in enumerate(track) if i >= 0)


@pytest.mark.parametrize("name", TRACKERS)
def test_empty_problems(name):
    """Without detections, with or without frames, there is no track."""
    for problem in (make_problem([]), make_problem([], n_frames=3)):
        tracker = tracker_for(name, problem)
        assert tracker.propose_track() is None
        assert tracker.solve() == []


@pytest.mark.parametrize("name", TRACKERS)
def test_single_frame(name):
    """In a single frame, every detection is a track of its own."""
    tracker = tracker_for(name, make_problem([(0, 1, 1), (0, 5, 5)]))
    assert tracker.propose_track() in ([0], [1])
    assert sorted(tracker.solve()) == [[0], [1]]


@pytest.mark.parametrize("name", TRACKERS)
def test_a_detection_added_to_a_single_frame_is_a_track_of_its_own(name):
    """In a single frame, a detection added by hand after the tracker has
    started is a track of its own too."""
    problem = make_problem([(0, 1, 1), (0, 5, 5)])
    tracker = tracker_for(name, problem)
    tracker.propose_track()  # the tracker prepares itself before the edit
    problem.add_detection(0, 9, 9)
    assert sorted(tracker.solve()) == [[0], [1], [2]]


@pytest.mark.parametrize("name", TRACKERS)
def test_solve_covers_every_detection_once_with_valid_tracks(name):
    """The tracks of solve use every detection once, only allowed links,
    and follow both cells."""
    problem = make_problem(ROWS)
    tracks = tracker_for(name, problem).solve()
    check_valid_tracks(problem, tracks)
    assert detections_of(tracks) == sorted(problem.detections.active_ids())
    assert [0, 0, 0, 0, 0] in tracks and [1, 1, 1, 1, 1] in tracks


@pytest.mark.parametrize("name", TRACKERS)
def test_proposal_is_the_best_track(name):
    """The first proposal is one of the two cells' tracks."""
    proposal = tracker_for(name, make_problem(ROWS)).propose_track()
    assert proposal in ([0, 0, 0, 0, 0], [1, 1, 1, 1, 1])


@pytest.mark.parametrize("name", TRACKERS)
def test_fixed_links_are_used(name):
    """Links fixed by hand are used, also where they are not the best:
    here the two cells swap between frames 1 and 2 (allowed, 400 <= 900)."""
    problem = make_problem(ROWS)
    swap = {((1, 0), (2, 1)), ((1, 1), (2, 0))}
    problem.fix_links(sorted(swap))
    tracker = tracker_for(name, problem)
    tracks = tracker.solve()
    check_valid_tracks(problem, tracks)
    assert swap <= links_of(tracks)
    assert links_of([tracker.propose_track()]) & swap


@pytest.mark.parametrize("name", TRACKERS)
def test_forbidden_outgoing_links_are_not_used(name):
    """A detection ended with X has no link out of it."""
    problem = make_problem(ROWS)
    problem.forbid_outgoing((2, 0))
    tracks = tracker_for(name, problem).solve()
    check_valid_tracks(problem, tracks)
    assert not [link for link in links_of(tracks) if link[0] == (2, 0)]
    assert [0, 0, 0, -1, -1] in tracks


@pytest.mark.parametrize("name", TRACKERS)
def test_removed_detections_are_not_used(name):
    """Detections removed after the tracker has started are in no track."""
    problem = make_problem(ROWS)
    tracker = tracker_for(name, problem)
    tracker.propose_track()  # the tracker prepares itself before the edit
    problem.remove_detections([(2, 0), (2, 1)])
    tracks = tracker.solve()
    check_valid_tracks(problem, tracks)
    assert not {(2, 0), (2, 1)} & set(detections_of(tracks))


@pytest.mark.parametrize("name", TRACKERS)
def test_accepting_until_empty_uses_each_detection_once(name):
    """Accepting every proposal until none is left uses every detection
    exactly once."""
    session = Session(make_problem(ROWS), PARAMS, tracker=name)
    session.propose()
    seen = []
    while session.proposal is not None:
        check_valid_tracks(session.problem, [session.proposal])
        seen.extend(detections_of([session.proposal]))
        session.accept_track(session.proposal)
    assert sorted(seen) == sorted(make_problem(ROWS).detections.active_ids())


@pytest.mark.parametrize("name", TRACKERS)
def test_added_detection_can_bridge_a_gap(name):
    """A detection added in the empty frame between two detections joins
    them into one track."""
    problem = make_problem([(0, 10, 10), (2, 10, 18)], n_frames=3)
    tracker = tracker_for(name, problem)
    assert tracker.propose_track() in ([0, -1, -1], [-1, -1, 0])
    problem.add_detection(1, 10, 14)
    assert tracker.propose_track() == [0, 0, 0]


@pytest.mark.parametrize("name", TRACKERS)
def test_switching_tracker_keeps_edits(name):
    """Edits made with Viterbi are kept by any tracker the session switches
    to: here a swap of the cells between frames 0 and 1, which is
    allowed but not the best, so only the fixed link keeps it."""
    session = Session(make_problem(ROWS), PARAMS)
    session.propose()
    draft = list(session.proposal)
    draft[1:3] = [1 - draft[1], 1 - draft[2]]
    session.save_segment_without_update(draft, upto=2)
    session.set_tracker(name, PARAMS)
    assert session.tracker.name == name
    assert ((0, draft[0]), (1, draft[1])) in links_of(session.tracker.solve())


@pytest.mark.parametrize("max_gap", [0, 1])
def test_global_solvers_find_at_least_the_viterbi_gain(max_gap):
    """On a random movie, the tracks of every global solver have at least
    the total gain of Viterbi's, and all global solvers find the same
    gain."""
    rng = random.Random(1)
    rows = [(t, rng.uniform(0, 100), rng.uniform(0, 100)) for t in range(8) for _ in range(6)]
    rows = [row for row in rows if rng.random() > 0.15]  # some detections missing
    problem = make_problem(rows)
    params = LinkingParams(max_distance=30, max_gap=max_gap)
    table = LinkTable(problem, params)
    gains = {}
    for name, cls in available_trackers().items():
        if cls.availability() is None:
            tracks = tracker_for(name, problem, params).solve()
            check_valid_tracks(problem, tracks, max_gap=max_gap)
            gains[name] = sum(table.gain(track) for track in tracks)
    assert gains["mincost"] >= gains["viterbi"] - 1e-6
    if "sat" in gains:
        assert gains["sat"] == pytest.approx(gains["mincost"])
