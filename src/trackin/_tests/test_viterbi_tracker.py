import random

import pytest

import trackin._tests.test_core_reference_sessions as sessions
from trackin.core.detection import Detection, Detections
from trackin.core.problem import TrackingProblem
from trackin.core.scoring import LinkingParams, candidate_links, link_matrices
from trackin.core.session import Session
from trackin.core.trackers.viterbi import ViterbiTracker
from trackin.core.tracking import generate_graph


def make_tracker():
    """A tracker for one detection in frame 0 and two close to it in frame
    1 (10 and 20 px away), so frame 0's detection can link to both."""
    problem = TrackingProblem(Detections([[Detection(0, 0)],
                                          [Detection(0, 10), Detection(0, 20)]]))
    return problem, ViterbiTracker(problem)


def test_graph_is_built_when_first_needed():
    """The tracker has no graph until it is asked for a track; notes sent
    before that are ignored, and the graph is then built."""
    problem, tracker = make_tracker()
    problem.fix_links([((0, 0), (1, 1))])
    assert tracker._graph is None
    assert tracker.propose_track() is not None
    assert tracker._graph is not None


def test_removed_detections_leave_the_graph():
    """After 'detections removed', their nodes are gone."""
    problem, tracker = make_tracker()
    tracker.propose_track()  # build any cached state before the edit
    problem.remove_detections([(1, 0)])
    assert "D_1_0" not in tracker.graph


def test_a_fixed_link_is_the_only_link_out_of_its_source():
    """After 'links fixed', the source's other links to detections are gone,
    and the fixed one costs 0."""
    problem, tracker = make_tracker()
    tracker.propose_track()  # build any cached state before the edit
    problem.fix_links([((0, 0), (1, 1))])
    detection_successors = [n for n in tracker.graph.successors("D_0_0") if n.startswith("D_")]
    assert detection_successors == ["D_1_1"]
    assert tracker.graph.edges["D_0_0", "D_1_1"]["weight"] == 0


def test_a_detection_freed_by_a_new_fixed_link_gets_its_links_back():
    """W from (0, 0) to (1, 0), then W from (0, 1) to (1, 0): (0, 0) is
    freed and gets its normal links out back in the patched graph, as in a
    graph built afresh."""
    problem = TrackingProblem(Detections([[Detection(0, 0), Detection(0, 20)],
                                          [Detection(0, 5), Detection(0, 25)]]))
    tracker = ViterbiTracker(problem)
    tracker.propose_track()  # build any cached state before the edit
    problem.fix_links([((0, 0), (1, 0))])
    problem.fix_links([((0, 1), (1, 0))])
    assert sorted(tracker.graph.successors("D_0_0")) == ["D_1_0", "D_1_1", "X_1"]
    assert_patched_graph_is_like_a_fresh_one(tracker, "after the second W")


def test_redoing_w_from_another_detection_is_followed():
    """A W from the wrong detection (0, 1) into (1, 0), then the W from the
    right one (0, 0): only the new W is kept, and the proposal follows it."""
    session = Session(TrackingProblem(Detections([[Detection(0, 0), Detection(0, 30)],
                                                  [Detection(0, 2)]])))
    session.propose()
    session.save_segment([1, 0], 1)
    session.save_segment([0, 0], 1)
    assert session.problem.fixed_links == {(0, 0): (1, 0)}
    assert session.proposal == [0, 0]


def test_a_forbidden_detection_keeps_only_its_end_link():
    """After 'nothing may leave', the detection has no links to detections
    left, only the one ending the track there."""
    problem, tracker = make_tracker()
    tracker.propose_track()  # build any cached state before the edit
    problem.forbid_outgoing((0, 0))
    assert list(tracker.graph.successors("D_0_0")) == ["X_1"]


def test_an_added_detection_gets_its_start_and_end_links():
    """After 'detection added', it is in the graph with the links to start
    and end a track there, as a hand-added detection always had."""
    problem, tracker = make_tracker()
    tracker.propose_track()  # build any cached state before the edit
    problem.add_detection(1, 30, 30)
    assert list(tracker.graph.predecessors("D_1_2")) == ["Y_0"]
    assert list(tracker.graph.successors("D_1_2")) == ["T"]


def test_no_track_is_proposed_when_all_detections_are_used():
    """When every detection is used, there is no track left."""
    problem, tracker = make_tracker()
    tracker.propose_track()  # build any cached state before the edit
    problem.remove_detections([(0, 0), (1, 0), (1, 1)])
    assert tracker.propose_track() is None


def links_with_weights(graph):
    """Every link of the graph and its weight: {(from, to): weight}."""
    return {(u, v): w for u, v, w in graph.edges(data='weight')}


def assert_patched_graph_is_like_a_fresh_one(tracker, after):
    """The graph the tracker patched step by step has the same detections,
    links and weights as one built afresh from the problem as it is now."""
    fresh = generate_graph(tracker.problem, tracker.params)
    assert set(tracker.graph.nodes) == set(fresh.nodes), after
    assert links_with_weights(tracker.graph) == links_with_weights(fresh), after


@pytest.mark.parametrize("name", [*sessions.SESSIONS, *sessions.RULE_SESSIONS])
def test_patched_graph_is_like_a_fresh_one_in_every_recorded_session(name, tmp_path, monkeypatch):
    """In every recorded session (hand-picked and rule-based edits, made-up
    movie and test.csv, linear score, already-tracked file), after each
    change the tracker hears of, its patched graph is like a fresh one."""
    patch = ViterbiTracker.on_event
    checked = []

    def patch_then_compare(self, message):
        patch(self, message)
        if self._graph is not None:
            assert_patched_graph_is_like_a_fresh_one(self, message)
            checked.append(message)

    monkeypatch.setattr(ViterbiTracker, "on_event", patch_then_compare)
    {**sessions.SESSIONS, **sessions.RULE_SESSIONS}[name](tmp_path)
    assert checked  # the session did change something


EDITS = ["accept", "accept edited", "W", "W edited", "W far", "X", "D", "Shift-Z", "add"]


def random_session(rng, tracked):
    """A session with 8 frames of up to 6 detections at random positions in a
    60 x 60 area, so many are within linking distance of each other; with
    `tracked`, each has an earlier track number from 1 to 3."""
    frames = [[Detection(rng.randrange(60), rng.randrange(60),
                         prior_track=rng.randint(1, 3) if tracked else None)
               for _ in range(rng.randint(0, 6))] for _ in range(8)]
    return Session(TrackingProblem(Detections(frames, has_prior_tracks=tracked)))


def edited(rng, session, track):
    """The track with one frame's detection swapped for another available
    one, or taken off, as a user would click it."""
    track = list(track)
    t = rng.randrange(len(track))
    track[t] = rng.choice([-1] + [i for i, d in enumerate(session.detections.frame(t)) if d.active])
    return track


def random_edit(rng, session):
    """One edit, chosen at random, as the user would make it on the proposed
    track (or on a detection, for D and Shift-click)."""
    session.propose_next()
    track = session.proposal
    available = [(t, i) for t in range(session.detections.n_frames)
                 for i, d in enumerate(session.detections.frame(t)) if d.active]
    edit = rng.choice(EDITS)
    frame = rng.randrange(session.detections.n_frames)
    if edit == "add":
        session.add_detection(frame, rng.randrange(60), rng.randrange(60))
    elif edit == "D" and available:
        session.delete_detection(*rng.choice(available))
    elif edit == "W far" and available:
        # a link fixed from a detection to one in any later frame: the next
        # one, across a gap, or beyond max_gap (W on a track whose frames
        # in between were emptied)
        a = rng.choice(available)
        later = [b for b in available if b[0] > a[0]]
        if later:
            session.problem.fix_links([(a, rng.choice(later))])
    elif track is None:
        return "nothing proposed"
    elif edit == "accept":
        session.accept_track(track)
    elif edit == "accept edited":
        session.accept_track(edited(rng, session, track))
    elif edit == "W":
        session.save_segment(track, frame)
    elif edit == "W edited":
        session.save_segment(edited(rng, session, track), frame)
    elif edit == "X" and track[frame] != -1:
        session.delete_all_connections(list(track), frame)
    elif edit == "Shift-Z":
        session.delete_segment(track, frame)
    return edit


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("max_gap", [0, 1])
def test_counts_in_the_graph_are_those_of_the_candidate_links(tracked, max_gap):
    """The tracker counts the connections in its graph; after any edit
    these are the candidate links under the strict rule, which the graph is
    built from. 15 random movies, 25 random edits each."""
    for seed in range(15):
        rng = random.Random(seed)
        session = random_session(rng, tracked)
        session.set_params(max_gap=max_gap)
        session.propose()
        for step in range(25):
            edit = random_edit(rng, session)
            links = list(candidate_links(session.problem, session.tracker.params, strict_jumps=True))
            expected = {
                "detections": session.problem.detections.n_active,
                "connections": len(links),
                "gap_connections": sum(link.target[0] - link.source[0] > 1 for link in links),
            }
            assert session.tracker.stats() == expected, \
                f"seed {seed}, step {step}: {edit}"


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("link_added", [False, True])
def test_patched_graph_is_like_a_fresh_one_after_random_edits(tracked, link_added):
    """After any sequence of edits (accepting a track, as proposed or
    clicked; W on it, as proposed or clicked; X; D; Shift-Z; Shift-click),
    the patched graph is like a fresh one, also when detections added by
    hand get links. 15 random movies, 25 random edits each, with a fixed
    seed so a failure can be repeated."""
    for seed in range(15):
        rng = random.Random(seed)
        session = random_session(rng, tracked)
        session.set_params(link_added_detections=link_added)
        session.propose()
        for step in range(25):
            edit = random_edit(rng, session)
            assert_patched_graph_is_like_a_fresh_one(
                session.tracker, f"seed {seed}, step {step}: {edit}")


def session_with_gaps(frames, max_gap):
    """A session for these frames of detections, whose tracker may jump over
    up to max_gap frames."""
    return Session(TrackingProblem(Detections(frames)), max_gap=max_gap)


def gap_cell():
    """A cell at x = 100, 110, (missing), 130, 140, moving 10 px per frame."""
    return [[Detection(50, x, 0, 10)] for x in (100, 110)] + [[]] \
        + [[Detection(50, x, 0, 10)] for x in (130, 140)]


def test_a_track_bridges_a_frame_without_a_detection():
    """A cell at x = 100, 110, (missing), 130, 140, moving 10 px per frame:
    with max_gap 1 it is one track with -1 in frame 2; with max_gap 0 it is
    not."""
    def proposal(max_gap):
        session = session_with_gaps(gap_cell(), max_gap)
        session.propose()
        return session.proposal

    assert proposal(max_gap=1) == [0, 0, -1, 0, 0]
    assert proposal(max_gap=0) != [0, 0, -1, 0, 0]


def test_deleting_the_detection_in_between_allows_the_jump():
    """With max_gap 1, the track A -> M -> B goes through M; after D on M
    the graph is built afresh, and the track jumps from A to B."""
    session = session_with_gaps([[Detection(50, 100, 0, 10)], [Detection(50, 110, 0, 10)],
                                 [Detection(50, 120)]], max_gap=1)
    session.propose()
    assert session.proposal == [0, 0, 0]
    session.delete_detection(1, 0)
    session.propose()
    assert session.proposal == [0, -1, 0]


@pytest.mark.parametrize("max_gap", [1, 2])
def test_a_tracked_cell_is_not_skipped_with_gaps_on(max_gap):
    """A cell standing still at (1071, 1169), detected in every frame and of
    one earlier track: with gaps on, its track still goes through every
    detection instead of jumping over some (same-track links cost almost
    nothing, so a jump and the way through tie)."""
    frames = [[Detection(1071, 1169 + x, prior_track=316)] for x in (0, 0, 1, 0, 0)]
    session = Session(TrackingProblem(Detections(frames, has_prior_tracks=True)), max_gap=max_gap)
    session.propose()
    assert session.proposal == [0, 0, 0, 0, 0]


def test_x_in_a_frame_without_a_detection_changes_nothing():
    """X in a frame the track skips (-1) has no detection to end the track
    at: it changes nothing, and says so instead of failing."""
    session = session_with_gaps(gap_cell(), max_gap=1)
    session.propose()
    track = list(session.proposal)                         # [0, 0, -1, 0, 0]
    messages = session.delete_all_connections(track, 2)
    assert messages == ['The track has no detection in this frame to end it at.']
    assert track == [0, 0, -1, 0, 0]
    assert session.problem.no_outgoing == set()


def test_tracker_settings_can_be_given_by_name():
    """Single settings given by name make the settings, or replace those
    fields of the given settings, which stay unchanged themselves."""
    problem = TrackingProblem(Detections([[Detection(0, 0)]]))
    assert ViterbiTracker(problem, max_gap=1).params == LinkingParams(max_gap=1)
    params = LinkingParams(max_distance=30)
    tracker = ViterbiTracker(problem, params, max_gap=2)
    assert tracker.params == LinkingParams(max_distance=30, max_gap=2)
    assert params.max_gap == 0


def test_new_settings_keep_the_edits_and_propose_again():
    """set_params: a new tracker with the new settings takes over the same
    problem, so a W link made before is kept, and proposes a track (here
    bridging the missing detection); the old tracker no longer listens."""
    session = session_with_gaps(gap_cell(), max_gap=0)
    session.propose()
    session.save_segment([0, 0, -1, -1, -1], 1)           # W: frame 0 → frame 1
    old = session.tracker
    session.set_params(max_gap=1)
    assert session.tracker is not old
    assert session.problem.fixed_links == {(0, 0): (1, 0)}
    assert session.proposal == [0, 0, -1, 0, 0]
    assert old.on_event not in session.problem._listeners


def test_the_settings_in_use_change_nothing():
    """Settings equal to those in use keep the tracker and the track being
    edited."""
    session = session_with_gaps(gap_cell(), max_gap=1)
    session.propose()
    session.proposal = [0, -1, -1, -1, -1]                # as clicked by the user
    tracker = session.tracker
    assert session.set_params(max_gap=1) == []
    assert session.tracker is tracker
    assert session.proposal == [0, -1, -1, -1, -1]


def assert_only_allowed_links(session, after):
    """Each step of the proposed track, from one detection to the next (over
    k frames), is an allowed link, or the fixed link out of its detection."""
    params, problem = session.tracker.params, session.problem
    track = session.proposal or []
    dets = [(t, i) for t, i in enumerate(track) if i >= 0]
    for t, i in dets:
        assert problem.detections.is_active((t, i)), after
    for (t, i), (u, j) in zip(dets, dets[1:]):
        fixed_target = problem.fixed_links.get((t, i))
        if fixed_target is not None:
            assert fixed_target == (u, j), after
        else:
            assert u - t <= params.max_gap + 1, after
            _, allowed, _ = link_matrices(problem, t, params, u - t)
            assert allowed[i, j], after


@pytest.mark.parametrize("max_gap", [1, 2])
@pytest.mark.parametrize("tracked", [False, True])
def test_proposals_with_gaps_use_only_allowed_links_after_random_edits(max_gap, tracked):
    """After any sequence of random edits with gaps on, each proposed track
    only uses allowed links: each step from one detection to the next is
    allowed by link_matrices (over at most max_gap + 1 frames), and every
    fixed link out of one of its detections is the one it takes."""
    for seed in range(15):
        rng = random.Random(seed)
        session = random_session(rng, tracked)
        session.set_params(max_gap=max_gap)
        for step in range(25):
            edit = random_edit(rng, session)
            session.propose_next()
            assert_only_allowed_links(session, f"seed {seed}, step {step}: {edit}")


def test_solve_gives_all_tracks_and_leaves_the_problem_as_it_is():
    """solve gives every track, as accepting each proposed track in turn
    would; the problem and the tracker's own graph stay as they were."""
    problem = TrackingProblem(Detections([[Detection(0, 0), Detection(0, 100)],
                                          [Detection(0, 10), Detection(0, 110)],
                                          [Detection(0, 20)]]))
    tracker = ViterbiTracker(problem)
    first = tracker.propose_track()
    assert sorted(tracker.solve()) == [[0, 0, 0], [1, 1, -1]]
    assert problem.detections.n_active == 5
    assert tracker.propose_track() == first


def test_a_detection_is_not_stuck_after_its_fixed_target_is_deleted():
    """W on A -> B by mistake, then D on B: A gets its normal links again,
    and the proposal goes from A to C instead of ending at A."""
    frames = [[Detection(0, 0)], [Detection(0, 0), Detection(0, 10)]]
    session = Session(TrackingProblem(Detections(frames)))
    session.propose()
    session.save_segment([0, 0], 1)          # W on A -> B
    session.delete_detection(1, 0)           # D on B
    session.propose()
    assert session.problem.fixed_links == {}
    assert session.proposal == [0, 1]
