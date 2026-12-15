"""Tracks across frames without a detection (max_gap): which jumps are
allowed, what they weigh, and the tracks that result."""

import random

import pandas as pd
import pytest

from trackin._tests.reference_data import real_detections
from trackin.core.detection import Detection, Detections
from trackin.core.io import check_and_add_displ_cols
from trackin.core.problem import TrackingProblem
from trackin.core.scoring import GAP_BONUS, LinkingParams, LinkTable, candidate_links, link_matrices, track_links
from trackin.core.session import Session
from trackin.core.trackers import available_trackers, create_tracker

# a linking distance of 30 px, as max_score for the squared score
MAX_SCORE = 30 ** 2

# every tracker that can run here, by name; one that cannot (e.g. a package
# it needs is missing) is skipped, with the reason
TRACKERS = [
    pytest.param(name, marks=pytest.mark.skipif(cls.availability() is not None, reason=str(cls.availability())))
    for name, cls in available_trackers().items()
]


def make_problem(rows, n_frames=None, columns=("tframe", "y", "x")):
    """A tracking problem with a detection for each row."""
    df = check_and_add_displ_cols(pd.DataFrame(rows, columns=list(columns)))
    return TrackingProblem(Detections.from_dataframe(df, n_frames or 0))


def solve(problem, max_score=MAX_SCORE, max_gap=0, tracker="viterbi", **settings):
    """All tracks of the problem (see Tracker.solve) by the tracker of that
    name, with these tracker settings."""
    tracker = create_tracker(tracker, problem, LinkingParams.from_max_score(max_score), max_gap=max_gap, **settings)
    try:
        return tracker.solve()
    finally:
        tracker.close()


def session_for(problem, max_score=MAX_SCORE, max_gap=0, tracker="viterbi", **settings):
    """A session for the problem, with the tracker of that name and these
    tracker settings."""
    return Session(problem, LinkingParams.from_max_score(max_score), tracker=tracker, max_gap=max_gap, **settings)


def check_valid_tracks(problem, tracks, max_score=MAX_SCORE, max_gap=0):
    """Each track covers every frame, has at least one available detection,
    and each step from one detection to the next is an allowed link."""
    for track in tracks:
        assert len(track) == problem.detections.n_frames
        dets = [(t, i) for t, i in enumerate(track) if i >= 0]
        assert dets, "a track needs at least one detection"
        for det in dets:
            assert problem.detections.is_active(det)
        for (t, i), (u, j) in track_links(track):
            if problem.fixed_links.get((t, i)) == (u, j):
                continue
            assert u - t <= max_gap + 1, f"{(t, i)}->{(u, j)} is not an allowed link"
            _, allowed, _ = link_matrices(problem, t, LinkingParams.from_max_score(max_score), u - t)
            assert allowed[i, j], f"{(t, i)}->{(u, j)} is not an allowed link"


# -- the cost of links across gaps -------------------------------------------------

def test_gap_reach_scales_with_frames_spanned_and_displacement():
    """Moving 5 px per frame, after 2 frames the cell is expected at x = 10;
    a jump reaches 2 × 30 px around it: 60 px yes, 61 px no."""
    rows = [(0, 0, 0, 0, 5), (1, 500, 500, 0, 0), (2, 0, 70, 0, 0), (2, 0, 71, 0, 0)]
    problem = make_problem(rows, columns=("tframe", "y", "x", "displ_y", "displ_x"))
    table = LinkTable(problem, LinkingParams(max_distance=30, max_gap=1))
    assert table.link((0, 0), (2, 0)) is not None  # 60 px = 2 x 30 px
    assert table.link((0, 0), (2, 1)) is None  # 61 px


@pytest.mark.parametrize("score_func", ["squared", "linear"])
def test_gap_weight_charges_max_score_per_frame_spanned(score_func):
    """A jump over 2 frames weighs 2 × max_score minus at most
    GAP_BONUS × max_score; the nearer candidate gains more, and both gain
    something."""
    rows = [(0, 0, 0), (2, 0, 10), (2, 0, 50)]
    problem = make_problem(rows)
    params = LinkingParams(max_distance=30, max_gap=1, score_func=score_func)
    table = LinkTable(problem, params)
    near, far = table.link((0, 0), (2, 0)), table.link((0, 0), (2, 1))
    for link in (near, far):
        assert 2 * params.max_score - GAP_BONUS * params.max_score <= link.weight <= 2 * params.max_score
        assert link.gain == pytest.approx(2 * params.max_score - link.weight)
    assert near.gain > far.gain > 0


def test_consecutive_frame_links_are_unchanged_by_max_gap():
    """A link between consecutive frames weighs the same whatever max_gap."""
    rows = [(0, 0, 0), (1, 0, 10), (2, 0, 20)]
    problem = make_problem(rows)
    plain = LinkTable(problem, LinkingParams(max_distance=30)).link((0, 0), (1, 0))
    gapped = LinkTable(problem, LinkingParams(max_distance=30, max_gap=3)).link((0, 0), (1, 0))
    assert plain == gapped
    assert plain.weight == 100 and plain.gain == 900 - 100


def test_no_gap_links_without_max_gap():
    """Without max_gap every link spans one frame; with max_gap 1 the only
    link here is the jump from frame 0 to frame 2."""
    rows = [(0, 0, 0), (1, 100, 100), (2, 0, 10)]
    links = list(candidate_links(make_problem(rows), LinkingParams(max_distance=30)))
    assert all(link.target[0] - link.source[0] == 1 for link in links)
    links = list(candidate_links(make_problem(rows), LinkingParams(max_distance=30, max_gap=1)))
    assert [(link.source, link.target) for link in links] == [((0, 0), (2, 0))]


def test_no_outgoing_blocks_gap_links():
    """A detection where X ended the track has no jumps out of it either."""
    rows = [(0, 0, 0), (2, 0, 10)]
    problem = make_problem(rows)
    problem.forbid_outgoing((0, 0))
    assert list(candidate_links(problem, LinkingParams(max_distance=30, max_gap=2))) == []


def test_fixed_link_beyond_the_gap_range_is_kept():
    """A fixed link spanning 3 frames, with max_gap 0 and 500 px apart, is
    the only link, at weight 0 and with the full gain of 3 frames."""
    rows = [(0, 0, 0), (3, 0, 500)]
    problem = make_problem(rows)
    problem.fix_links([((0, 0), (3, 0))])
    params = LinkingParams(max_distance=30)
    assert list(candidate_links(problem, params)) == [((0, 0), (3, 0), 0.0, 3 * params.max_score)]
    assert LinkTable(problem, params).link((0, 0), (3, 0)).weight == 0.0


def test_track_links_cross_frames_without_detection():
    """The links of a track pair each detection with the next one, also
    across frames without a detection (-1)."""
    assert list(track_links([0, -1, 2, -1, 1])) == [((0, 0), (2, 2)), ((2, 2), (4, 1))]
    assert list(track_links([-1, 3, 4, -1])) == [((1, 3), (2, 4))]


# -- gap closing ---------------------------------------------------------------------

# Cell A (y=10) is not detected in frame 2; cell B (y=100) is detected everywhere.
GAP_ROWS = [
    (0, 10, 10), (0, 100, 10),
    (1, 10, 14), (1, 100, 14),
    (2, 100, 18),
    (3, 10, 22), (3, 100, 22),
    (4, 10, 26), (4, 100, 26),
]
CELL_A = [0, 0, -1, 0, 0]
CELL_B = [1, 1, 0, 1, 1]


@pytest.mark.parametrize("name", TRACKERS)
def test_missing_detection_splits_the_track_without_max_gap(name):
    """Without max_gap, cell A's missing detection splits its track."""
    problem = make_problem(GAP_ROWS)
    tracks = solve(problem, tracker=name)
    check_valid_tracks(problem, tracks)
    assert CELL_B in tracks
    assert CELL_A not in tracks


@pytest.mark.parametrize("name", TRACKERS)
def test_gap_is_bridged_with_max_gap(name):
    """With max_gap 1, cell A is one track across its missing detection;
    the longer track, cell B's, is still proposed first."""
    problem = make_problem(GAP_ROWS)
    tracks = solve(problem, max_gap=1, tracker=name)
    check_valid_tracks(problem, tracks, max_gap=1)
    assert sorted(tracks) == sorted([CELL_A, CELL_B])
    assert session_for(problem, max_gap=1, tracker=name).tracker.propose_track() == CELL_B


@pytest.mark.parametrize("name", TRACKERS)
def test_present_detection_is_never_skipped(name):
    """Two 33 px steps cost 1108 + 1108 > 1600 (max_score for 40 px), so a gap
    link charged a flat max_score would jump over the middle detection."""
    problem = make_problem([(0, 0, 0), (1, 28, 18), (2, 0, 36)])
    tracks = solve(problem, max_score=40 ** 2, max_gap=1, tracker=name)
    assert tracks == [[0, 0, 0]]


@pytest.mark.parametrize("name", TRACKERS)
def test_nearest_candidate_after_a_gap_is_chosen(name):
    """After a gap, the candidate 10 px away is taken, not the one 40 px
    away."""
    problem = make_problem([(0, 10, 10), (1, 200, 200), (2, 10, 50), (2, 10, 20)])
    tracks = solve(problem, max_gap=1, tracker=name)
    check_valid_tracks(problem, tracks, max_gap=1)
    assert [0, -1, 1] in tracks  # 10 px away, not the one 40 px away


@pytest.mark.parametrize("name", TRACKERS)
def test_gap_longer_than_max_gap_is_not_bridged(name):
    """A gap of two frames is bridged with max_gap 2, not with max_gap 1."""
    rows = [(0, 10, 10), (3, 10, 22), *[(t, 100, 10 + 4 * t) for t in range(4)]]
    joined = [0, -1, -1, 0]
    for max_gap, bridged in ((1, False), (2, True)):
        problem = make_problem(rows)
        tracks = solve(problem, max_gap=max_gap, tracker=name)
        check_valid_tracks(problem, tracks, max_gap=max_gap)
        assert (joined in tracks) == bridged


@pytest.mark.parametrize("name", TRACKERS)
def test_link_fixed_across_a_gap_survives_lowering_max_gap(name):
    """W on cell A with max_gap 1 fixes the link across its missing
    detection; after max_gap is set to 0, the tracks still use it."""
    session = session_for(make_problem(GAP_ROWS), max_gap=1, tracker=name)
    session.save_segment_without_update(CELL_A, upto=3)
    assert session.problem.fixed_links[(1, 0)] == (3, 0)
    session.set_params(max_gap=0)
    tracks = session.tracker.solve()
    assert ((1, 0), (3, 0)) in {link for track in tracks for link in track_links(track)}
    check_valid_tracks(session.problem, tracks)


@pytest.mark.parametrize("name", TRACKERS)
def test_w_across_a_missing_detection_with_gaps_off(name):
    """With max_gap 0, W on cell A (no detection in frame 2) up to frame 3
    fixes the link across the empty frame, and the next proposal follows
    it: cell A's whole track."""
    session = session_for(make_problem(GAP_ROWS), max_gap=0, tracker=name)
    session.propose()
    session.save_segment(CELL_A, upto=3)
    assert session.problem.fixed_links == {(0, 0): (1, 0), (1, 0): (3, 0)}
    assert session.proposal == CELL_A


@pytest.mark.parametrize("max_gap", [0, 2])
@pytest.mark.parametrize("link_added", [True, False])
def test_viterbi_incremental_graph_equals_rebuilt_graph(link_added, max_gap):
    """Viterbi updates its graph on each edit; that must agree with building
    the graph from scratch from the edited problem."""
    rng = random.Random(7)
    rows = [(t, rng.uniform(0, 60), rng.uniform(0, 60)) for t in range(6) for _ in range(5)]
    problem = make_problem(rows)
    params = LinkingParams(max_distance=30.0, link_added_detections=link_added, max_gap=max_gap)
    tracker = create_tracker("viterbi", problem, params)
    tracker.propose_track()
    for _ in range(40):
        active = problem.detections.active_ids()
        op = rng.choice(["add", "remove", "fix", "forbid"])
        if op == "add":
            problem.add_detection(rng.randrange(6), rng.uniform(0, 60), rng.uniform(0, 60))
        elif op == "remove" and active:
            problem.remove_detections([rng.choice(active)])
        elif op == "fix" and active:
            a = rng.choice(active)
            k = rng.randint(1, 3)  # up to 3 frames ahead, possibly beyond max_gap
            targets = problem.detections.active_ids(a[0] + k) if a[0] + k < 6 else []
            if targets:
                problem.fix_links([(a, rng.choice(targets))])
        elif op == "forbid" and active:
            problem.forbid_outgoing(rng.choice(active))

    def edges(G):
        return {(u, v): round(float(w), 9) for u, v, w in G.edges(data="weight")}

    rebuilt = create_tracker("viterbi", problem, params)
    assert set(tracker.graph.nodes) == set(rebuilt.graph.nodes)
    assert edges(tracker.graph) == edges(rebuilt.graph)


@pytest.mark.parametrize("name", TRACKERS)
def test_no_jump_onto_another_cells_track(name):
    """Cell A (y=10) lives in frames 0-11, cell B (y=70) from frame 8 on. A jump
    from A in frame 10 to B in frame 12 is within reach, but would skip A's and
    B's detections in frame 11 (Viterbi would, without the strict rule: B's
    future is worth more than A's last link)."""
    rows = [(t, 10, 10 + 4 * t) for t in range(12)] + [(t, 70, 10 + 4 * t) for t in range(8, 31)]
    problem = make_problem(rows)
    tracks = solve(problem, max_score=40 ** 2, max_gap=1, tracker=name)
    check_valid_tracks(problem, tracks, max_score=40 ** 2, max_gap=1)
    assert not [(a, b) for track in tracks for a, b in track_links(track) if b[0] - a[0] > 1]
    assert len(tracks) == 2


@pytest.mark.parametrize("name", TRACKERS)
@pytest.mark.parametrize("max_gap", [1, 2])
def test_a_tracked_cell_is_not_skipped_with_gaps_on(max_gap, name):
    """A cell standing still at (1071, 1169), detected in every frame and of
    one earlier track: with gaps on, it is one track through every
    detection. Links within an earlier track are almost free, but a jump
    over the track's own detection is an ordinary jump, so the cell is not
    split into a track of the even and one of the odd frames."""
    frames = [[Detection(1071, 1169 + x, prior_track=316)] for x in (0, 0, 1, 0, 0)]
    session = Session(TrackingProblem(Detections(frames, has_prior_tracks=True)), tracker=name, max_gap=max_gap)
    session.propose()
    assert session.proposal == [0, 0, 0, 0, 0]
    assert session.tracker.solve() == [[0, 0, 0, 0, 0]]


@pytest.mark.parametrize("max_gap", [1, 2])
def test_viterbi_does_not_jump_on_complete_data(max_gap):
    """test.csv has a detection for every cell in every frame (and a division)."""
    problem = TrackingProblem(Detections.from_dataframe(real_detections("test.csv")))
    tracks = solve(problem, max_gap=max_gap)
    check_valid_tracks(problem, tracks, max_gap=max_gap)
    assert not [(a, b) for track in tracks for a, b in track_links(track) if b[0] - a[0] > 1]


@pytest.mark.parametrize("name", TRACKERS)
def test_hand_added_detection_blocks_jumps(name):
    """A detection added by hand marks the cell as present, so there is no
    jump over it. Without links of its own (link_added_detections off),
    every detection is a track of its own; with them, the track goes
    through it."""
    for link_added, expected in ((False, [[0, -1, -1], [-1, 0, -1], [-1, -1, 0]]), (True, [[0, 0, 0]])):
        problem = make_problem([(0, 10, 10), (2, 10, 18)], n_frames=3)
        problem.add_detection(1, 10, 14)
        tracks = solve(problem, max_gap=1, tracker=name, link_added_detections=link_added)
        assert sorted(tracks) == sorted(expected)


def test_viterbi_allows_a_jump_once_the_blocking_detection_is_gone():
    """The neighbour in frame 1 is within reach of the cell in frame 0; once
    it is deleted, the track jumps over frame 1."""
    session = session_for(make_problem([(0, 10, 10), (1, 10, 35), (2, 10, 18)]), max_gap=1)
    session.propose()
    assert session.proposal == [0, 0, 0]
    session.delete_detection(1, 0)
    session.propose()
    assert session.proposal == [0, -1, 0]


@pytest.mark.parametrize("name", TRACKERS)
def test_accepting_the_blocking_detection_allows_the_jump(name):
    """A detection added by hand blocks the jump (here without links of its
    own: link_added_detections off); once it is accepted as a track of its
    own, the jump is available."""
    problem = make_problem([(0, 10, 10), (2, 10, 18)], n_frames=3)
    problem.add_detection(1, 10, 14)  # not linkable, but blocks the jump
    session = session_for(problem, max_gap=1, tracker=name, link_added_detections=False)
    assert [0, -1, 0] not in session.tracker.solve()
    session.accept_track([-1, 0, -1])
    assert session.proposal == [0, -1, 0]
