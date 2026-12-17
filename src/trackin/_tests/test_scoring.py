import math

import numpy as np
import pytest

from trackin.core.detection import Detection, Detections
from trackin.core.problem import TrackingProblem
from trackin.core.scoring import LinkingParams, candidate_links, link_matrices
from trackin.core.tracking import generate_graph


def test_link_matrices_scores_each_pair_from_the_predicted_position():
    """The cost of a link is the squared distance from where the detection in
    frame t is predicted to be (position + displacement) to the detection in
    frame t+1. Links up to max_score (1600, i.e. 40 px) are allowed, and
    their weight is the cost."""
    detections = [
        # predicted at x = 100 + 13 = 113
        [Detection(y=10, x=100, displ_y=0, displ_x=13)],
        # 0, 37 and 47 px from the prediction
        [Detection(y=10, x=113), Detection(y=10, x=150), Detection(y=10, x=160)],
    ]
    cost, allowed, weight = link_matrices(TrackingProblem(Detections(detections)), 0, LinkingParams())
    assert cost.tolist() == [[0, 37 * 37, 47 * 47]]
    assert allowed.tolist() == [[True, True, False]]
    assert weight.tolist() == [[0, 1369, 2209]]


def test_link_matrices_uses_y_and_x_and_one_row_per_detection():
    """Both coordinates count (3-4-5 triangle: dy = 30, dx = 40 gives 2500),
    and each detection in frame t gets its own row."""
    detections = [
        [Detection(y=0, x=0), Detection(y=100, x=100, displ_y=-70, displ_x=-60)],
        [Detection(y=30, x=40)],
    ]
    cost, allowed, _ = link_matrices(TrackingProblem(Detections(detections)), 0, LinkingParams())
    # row 0: predicted at (0, 0); row 1: predicted at (30, 40)
    assert cost.tolist() == [[2500], [0]]
    assert allowed.tolist() == [[False], [True]]


def test_link_matrices_linear_score_is_the_distance():
    """With score_func 'linear' the cost is the distance itself, compared
    with max_score as a distance."""
    detections = [[Detection(y=0, x=0)], [Detection(y=30, x=40), Detection(y=0, x=41)]]
    cost, allowed, weight = link_matrices(TrackingProblem(Detections(detections)), 0, LinkingParams(score_func='linear'))
    assert cost.tolist() == [[50.0, 41.0]]
    assert allowed.tolist() == [[False, False]]
    cost, allowed, weight = link_matrices(TrackingProblem(Detections(detections)), 0, LinkingParams(50, score_func='linear'))
    assert allowed.tolist() == [[True, True]]
    assert weight.tolist() == [[50.0, 41.0]]


def test_link_matrices_always_links_the_same_earlier_track():
    """In a file with tracks from an earlier run, two detections of the same
    track are linked even when they are too far apart, with weight
    cost / max_score; other links follow the normal rule."""
    detections = [
        [Detection(y=0, x=0, prior_track=1)],
        # same track, 100 px away; other track, 10 px away; other track, 100 px away
        [Detection(y=0, x=100, prior_track=1), Detection(y=0, x=10, prior_track=2),
         Detection(y=0, x=-100, prior_track=2)],
    ]
    cost, allowed, weight = link_matrices(TrackingProblem(Detections(detections, has_prior_tracks=True)), 0, LinkingParams())
    assert cost.tolist() == [[10000, 100, 10000]]
    assert allowed.tolist() == [[True, True, False]]
    assert weight.tolist() == [[10000 / 1600, 100, 10000]]


def test_link_matrices_with_an_empty_frame_has_no_links():
    """A frame without detections gives tables with no rows or no columns."""
    detections = [[Detection(y=0, x=0), Detection(y=5, x=5)], [], [Detection(y=0, x=0)]]
    for t, shape in [(0, (2, 0)), (1, (0, 1))]:
        cost, allowed, weight = link_matrices(TrackingProblem(Detections(detections)), t, LinkingParams())
        assert cost.shape == allowed.shape == weight.shape == shape


def test_link_matrices_follow_the_users_edits():
    """A deleted detection has no links, nor has one added by hand (with
    link_added_detections off); a link fixed with W is the only one out of its source, at weight 0, even when
    it is too far; a detection where the track was ended with X has none."""
    frame = [Detection(0, 0), Detection(0, 50), Detection(0, 100), Detection(0, 150)]
    problem = TrackingProblem(Detections([list(frame), [Detection(d.y, d.x) for d in frame]]))
    problem.remove_detections([(0, 0)])           # D
    problem.fix_links([((0, 1), (1, 2))])         # W, to a detection 50 px away
    problem.forbid_outgoing((0, 2))               # X
    problem.add_detection(0, 0, 150)              # Shift-click, in frame 0 ...
    problem.add_detection(1, 0, 150)              # ... and in frame 1
    _, allowed, weight = link_matrices(problem, 0, LinkingParams(link_added_detections=False))
    assert allowed.tolist() == [
        [False, False, False, False, False],      # deleted
        [False, False, True, False, False],       # only the W link
        [False, False, False, False, False],      # X
        [False, False, False, True, False],       # normal: in line, not to the added one
        [False, False, False, False, False],      # added by hand
    ]
    assert weight[1, 2] == 0


def test_a_detection_whose_fixed_target_was_deleted_gets_its_links_back():
    """A detection fixed with W to one that was deleted since is not stuck:
    it gets its normal links again."""
    problem = TrackingProblem(Detections([[Detection(0, 0)], [Detection(0, 0), Detection(0, 10)]]))
    problem.fix_links([((0, 0), (1, 0))])
    problem.remove_detections([(1, 0)])
    _, allowed, _ = link_matrices(problem, 0, LinkingParams())
    assert allowed.tolist() == [[False, True]]


def test_candidate_links_give_each_link_its_weight_and_gain():
    """Each allowed link comes with its weight (the cost) and its gain
    (max_score, 1600, minus the weight), row by row. (0, 1) and (1, 1) are
    50 px apart, too far to link."""
    detections = [[Detection(y=0, x=30), Detection(y=0, x=0)],
                  [Detection(y=0, x=20), Detection(y=0, x=50)]]
    links = list(candidate_links(TrackingProblem(Detections(detections)), LinkingParams()))
    assert links == [
        ((0, 0), (1, 0), 100, 1500),    # 10 px
        ((0, 0), (1, 1), 400, 1200),    # 20 px
        ((0, 1), (1, 0), 400, 1200),    # 20 px
    ]


def links_one_pair_at_a_time(points, max_score, score_func, tracked):
    """The links between consecutive frames as generate_graph made them
    before link_matrices existed: one pair of detections at a time, in
    order. Used to check that the graph is unchanged."""
    links = []
    for t in range(len(points) - 1):
        for i, a in enumerate(points[t]):
            for j, b in enumerate(points[t + 1]):
                x1 = int(a.displ_x) + a.x
                y1 = int(a.displ_y) + a.y
                squared = (x1 - b.x) ** 2 + (y1 - b.y) ** 2
                score = math.sqrt(squared) if score_func == 'linear' else squared
                if tracked and a.prior_track == b.prior_track:
                    links.append((f"D_{t}_{i}", f"D_{t+1}_{j}", score * (1 / max_score)))
                elif score <= max_score:
                    links.append((f"D_{t}_{i}", f"D_{t+1}_{j}", score))
    return links


def generated_movie(seed, tracked):
    """30 frames of 0 to 15 detections at random positions (fixed seed), with
    an empty frame, and two detections in frame 1 at the same distance from
    detection 0 of frame 0 (a tie). With `tracked`, each detection gets one
    of 5 earlier track numbers."""
    rng = np.random.default_rng(seed)
    points = []
    for t in range(30):
        n = 0 if t == 10 else int(rng.integers(0, 16))
        points.append([
            Detection(int(rng.integers(0, 300)), int(rng.integers(0, 300)),
                      int(rng.integers(-5, 6)), int(rng.integers(-5, 6)),
                      prior_track=int(rng.integers(1, 6)) if tracked else None)
            for _ in range(n)
        ])
    points[0][0] = Detection(100, 100, 0, 0, prior_track=1 if tracked else None)
    points[1][:2] = [Detection(100, 120, prior_track=2 if tracked else None),
                     Detection(120, 100, prior_track=2 if tracked else None)]
    return points


@pytest.mark.parametrize("score_func, max_score", [('squared', 1600), ('linear', 40)])
@pytest.mark.parametrize("tracked", [False, True])
def test_generate_graph_makes_the_same_links_as_one_pair_at_a_time(score_func, max_score, tracked):
    """generate_graph, which takes its links from link_matrices, makes the
    same links between detections, with the same weights and in the same
    order, as working through one pair of detections at a time. The order
    matters: it decides which of two equally good tracks is proposed."""
    points = generated_movie(seed=1, tracked=tracked)
    G = generate_graph(TrackingProblem(Detections(points, has_prior_tracks=tracked)),
                       LinkingParams.from_max_score(max_score, score_func))
    links = [(u, v, w) for u, v, w in G.edges(data='weight')
             if G.nodes[u]['type'] == 'D' and G.nodes[v]['type'] == 'D']
    assert links == links_one_pair_at_a_time(points, max_score, score_func, tracked)
    # enough links for the comparison to mean something
    assert len(links) > 50


def jump_problem(middle=(), tracked=False):
    """A at (50, 100) moving (0, 13) per frame in frame 0; the detections at
    the (y, x) of `middle` in frame 1; B1 at (50, 130), B2 at (90, 150) and
    B3 at (50, 220) in frame 2. With `tracked`, A and B1 are of earlier
    track 1, and all others of track 2."""
    def track(number):
        return number if tracked else None
    frames = [[Detection(50, 100, 0, 13, prior_track=track(1))],
              [Detection(y, x, prior_track=track(2)) for y, x in middle],
              [Detection(50, 130, prior_track=track(1)), Detection(90, 150, prior_track=track(2)),
               Detection(50, 220, prior_track=track(2))]]
    return TrackingProblem(Detections(frames, has_prior_tracks=tracked))


def test_a_jump_reaches_k_times_the_distance_around_k_times_the_displacement():
    """Over 2 frames A is predicted at (50, 126) and may link within 80 px:
    B1 (4 px away) and B2 (about 47 px) are allowed, B3 (94 px) is not. A
    jump weighs 2 × max_score minus a bonus of up to 1.6, larger the nearer."""
    _, allowed, weight = link_matrices(jump_problem(), 0, LinkingParams(), k=2)
    assert allowed.tolist() == [[True, True, False]]
    assert weight[0, 0] == pytest.approx(3200 - 1.6 * (1 - 16 / 6400))     # 3198.404
    assert weight[0, 1] == pytest.approx(3200 - 1.6 * (1 - 2176 / 6400))   # 3198.944


def test_a_jump_with_the_linear_score():
    """With the linear score the same reach (80 px) and weight 80 minus a
    bonus of up to 0.04."""
    _, allowed, weight = link_matrices(jump_problem(), 0, LinkingParams(score_func='linear'), k=2)
    assert allowed.tolist() == [[True, True, False]]
    assert weight[0, 0] == pytest.approx(80 - 0.04 * (1 - 4 / 80))         # 79.962


def test_no_jump_past_a_detection_the_start_could_link_to():
    """Strict rule: M at (50, 150) is within reach of A (37 px from its
    prediction), so A may not jump over it. Without the strict rule it may,
    as M was not added by hand."""
    problem = jump_problem(middle=[(50, 150)])
    _, allowed, _ = link_matrices(problem, 0, LinkingParams(), k=2, strict_jumps=True)
    assert allowed.tolist() == [[False, False, False]]
    _, allowed, _ = link_matrices(problem, 0, LinkingParams(), k=2)
    assert allowed.tolist() == [[True, True, False]]


def test_no_jump_onto_a_detection_the_skipped_one_could_link_to():
    """Strict rule: M at (50, 170) is out of A's reach (57 px), but B1 is
    within M's reach (40 px), so A may not jump to B1; B2 (45 px from M) is
    out of M's reach, so A may jump to B2. Without the strict rule A may
    jump to both."""
    problem = jump_problem(middle=[(50, 170)])
    _, allowed, _ = link_matrices(problem, 0, LinkingParams(), k=2, strict_jumps=True)
    assert allowed.tolist() == [[False, True, False]]
    _, allowed, _ = link_matrices(problem, 0, LinkingParams(), k=2)
    assert allowed.tolist() == [[True, True, False]]


def test_a_jump_past_a_far_away_detection_is_allowed():
    """A detection out of reach of both ends doesn't stop a jump, even with
    the strict rule."""
    _, allowed, _ = link_matrices(jump_problem(middle=[(200, 400)]), 0, LinkingParams(), k=2, strict_jumps=True)
    assert allowed.tolist() == [[True, True, False]]


def test_a_detection_added_by_hand_stops_a_jump_too():
    """A detection the user added marks the cell as present, so A may not
    jump over it, even though it gets no links of its own: with the strict
    rule and without it."""
    problem = jump_problem()
    problem.add_detection(1, 50, 150)
    for strict_jumps in (True, False):
        _, allowed, _ = link_matrices(problem, 0, LinkingParams(), k=2, strict_jumps=strict_jumps)
        assert allowed.tolist() == [[False, False, False]]


def test_a_jump_within_an_earlier_track_is_kept():
    """In a tracked file, A and B1 of the same earlier track stay linked
    over M (another track), which the strict rule would otherwise block."""
    problem = jump_problem(middle=[(50, 150)], tracked=True)
    _, allowed, _ = link_matrices(problem, 0, LinkingParams(), k=2, strict_jumps=True)
    assert allowed.tolist() == [[True, False, False]]


def test_a_jump_within_an_earlier_track_past_its_own_detection_is_not_kept():
    """In a tracked file, A and B1 of track 1 are not kept linked over M when
    M is of track 1 too: that track has no gap there, so the strict rule
    applies (A could link to M) and the track goes through M. Once M is
    deleted, the track has a gap there, and the jump is kept again."""
    problem = TrackingProblem(Detections([
        [Detection(50, 100, 0, 13, prior_track=1)],                               # A
        [Detection(50, 150, prior_track=1)],                                      # M
        [Detection(50, 130, prior_track=1), Detection(90, 150, prior_track=2)],   # B1, B2
    ], has_prior_tracks=True))
    _, allowed, _ = link_matrices(problem, 0, LinkingParams(), k=2, strict_jumps=True)
    assert allowed.tolist() == [[False, False]]
    problem.remove_detections([(1, 0)])                                           # D on M
    _, allowed, _ = link_matrices(problem, 0, LinkingParams(), k=2, strict_jumps=True)
    assert allowed.tolist() == [[True, True]]


def test_a_detection_added_by_hand_is_linked_unless_switched_off():
    """N, added by hand in frame 1 between A (frame 0) and B (frame 2), gets
    the links A -> N -> B by default, and none with link_added_detections
    off (it is then joined to a track only with W)."""
    problem = TrackingProblem(Detections([[Detection(50, 100)], [], [Detection(50, 120)]]))
    problem.add_detection(1, 50, 110)
    links = list(candidate_links(problem, LinkingParams()))
    assert [(link.source, link.target) for link in links] == [((0, 0), (1, 0)), ((1, 0), (2, 0))]
    links = list(candidate_links(problem, LinkingParams(link_added_detections=False)))
    assert links == []


def test_linking_params_work_out_max_score_and_the_jump_limit():
    """max_score is the linking distance squared for the squared score and
    the distance itself for linear; a jump over k frames is limited to k
    times the distance."""
    assert LinkingParams().max_score == 1600
    assert LinkingParams().cost_limit(2) == 6400
    assert LinkingParams(score_func="linear").max_score == 40
    assert LinkingParams(score_func="linear").cost_limit(2) == 80
    assert LinkingParams.from_max_score(900) == LinkingParams(max_distance=30)


def test_linking_params_refuse_invalid_settings():
    """A distance of 0 or less, a negative or fractional gap, and an unknown
    score are refused; a whole number given as a decimal is accepted."""
    for invalid in ({"max_distance": 0}, {"max_gap": -1}, {"max_gap": 1.5}, {"score_func": "cubic"}):
        with pytest.raises(ValueError):
            LinkingParams(**invalid)
    assert LinkingParams(max_gap=2.0).max_gap == 2
