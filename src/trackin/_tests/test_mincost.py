"""The min-cost flow tracker: the links of all tracks at once, with the
largest total gain."""

import random

import pytest

from trackin._tests.test_tracker import TryAll, four_cells
from trackin.core.detection import Detection, Detections
from trackin.core.problem import TrackingProblem
from trackin.core.scoring import LinkingParams, track_links
from trackin.core.trackers import create_tracker, get_tracker
from trackin.core.trackers.mincost import MinCostFlowTracker, min_cost_links
from trackin.core.trackers.viterbi import ViterbiTracker


def total_weight(tracker, tracks):
    """The total of the solver's weights over the links of the tracks."""
    return sum(tracker._weights[link] for track in tracks for link in track_links(track))


def test_mincost_is_available_by_its_name():
    """The min-cost tracker is found by its name."""
    assert get_tracker("mincost") is MinCostFlowTracker


def test_mincost_finds_the_best_links_where_viterbi_takes_the_best_track_first():
    """On A, B (frame 0) and C, D (frame 1): Viterbi first proposes A -> C,
    the best single track (gain 1500), which leaves B and D alone; min-cost
    chooses A -> D and B -> C together (1200 + 1200 = 2400)."""
    params = LinkingParams(max_distance=40)
    viterbi = ViterbiTracker(four_cells(), params)
    mincost = MinCostFlowTracker(four_cells(), params)
    assert viterbi.propose_track() == [0, 0]
    assert sorted(mincost.solve()) == [[0, 1], [1, 0]]
    assert total_weight(mincost, mincost.solve()) == 2400


def test_min_cost_links_picks_at_most_one_link_into_and_out_of_each():
    """Of a -> b (5), a -> c (4) and d -> b (4), the best choice is
    a -> c and d -> b (8), not a -> b (5)."""
    links = [("a", "b", 5.0), ("a", "c", 4.0), ("d", "b", 4.0)]
    assert min_cost_links(links) == [("a", "c", 4.0), ("d", "b", 4.0)]


def random_problem(rng):
    """3 frames of up to 3 detections in a 60 x 60 area."""
    return TrackingProblem(Detections([[Detection(rng.randrange(60), rng.randrange(60))
                                        for _ in range(rng.randint(0, 3))] for _ in range(3)]))


@pytest.mark.parametrize("max_gap", [0, 1])
def test_mincost_finds_as_much_gain_as_trying_every_choice(max_gap):
    """On 40 small random movies, min-cost chooses links with the same total
    as trying every choice of links, and its network is in order."""
    params = LinkingParams(max_distance=30, max_gap=max_gap)
    for seed in range(40):
        rng = random.Random(seed)
        problem = random_problem(rng)
        mincost = create_tracker("mincost", problem, params)
        try_all = TryAll(problem.copy(), params)
        assert total_weight(mincost, mincost.solve()) == pytest.approx(
            total_weight(try_all, try_all.solve())), f"seed {seed}"
        mincost._network.check()
