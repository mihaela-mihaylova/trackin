"""The link selection of the global solvers against brute force."""

import itertools
import random

import networkx as nx
import pytest

from trackin.core.trackers.mincost import min_cost_links


def random_links(rng, n_links, n_frames=4, per_frame=3):
    """Distinct links among detections of ``n_frames`` frames, some of them
    across a gap, with distinct positive gains."""
    links = {}
    while len(links) < n_links:
        t = rng.randrange(n_frames - 1)
        k = rng.choice([1, 1, 2]) if t < n_frames - 2 else 1
        a, b = (t, rng.randrange(per_frame)), (t + k, rng.randrange(per_frame))
        links[(a, b)] = rng.uniform(1, 100)
    return [(a, b, gain) for (a, b), gain in links.items()]


def is_valid(chosen):
    sources = [a for a, _, _ in chosen]
    targets = [b for _, b, _ in chosen]
    return len(set(sources)) == len(sources) and len(set(targets)) == len(targets)


def best_gain(links):
    return max(
        sum(gain for _, _, gain in subset)
        for r in range(len(links) + 1)
        for subset in itertools.combinations(links, r)
        if is_valid(subset)
    )


def matching_gain(links):
    """The optimum by networkx's maximum weight matching, for instances too
    large for brute force: a link joins the source's outgoing side to the
    target's incoming side."""
    G = nx.Graph()
    for a, b, gain in links:
        G.add_edge(("out", a), ("in", b), weight=gain)
    return sum(G[u][v]["weight"] for u, v in nx.max_weight_matching(G))


INSTANCES = [random_links(random.Random(seed), n) for seed in range(30) for n in (1, 4, 10)]
LARGE_INSTANCES = [random_links(random.Random(seed), 150, n_frames=8, per_frame=8) for seed in range(20)]


def check_optimal(solver):
    for links in INSTANCES:
        chosen = solver(links)
        assert is_valid(chosen)
        assert set(chosen) <= set(links)
        assert sum(g for _, _, g in chosen) == pytest.approx(best_gain(links))
    for links in LARGE_INSTANCES:
        chosen = solver(links)
        assert is_valid(chosen)
        assert set(chosen) <= set(links)
        assert sum(g for _, _, g in chosen) == pytest.approx(matching_gain(links))


def test_min_cost_links_is_optimal():
    """min_cost_links chooses valid links with the largest total gain, on
    small random sets of links (checked by trying every choice) and large
    ones (checked by networkx's maximum weight matching)."""
    check_optimal(min_cost_links)


def test_max_sat_links_is_optimal():
    """max_sat_links chooses valid links with the largest total gain, on
    the same sets of links as test_min_cost_links_is_optimal."""
    pytest.importorskip("pysat")
    from trackin.core.trackers.sat import max_sat_links

    check_optimal(max_sat_links)


def test_min_cost_links_of_nothing():
    """With no links, min_cost_links chooses none."""
    assert min_cost_links([]) == []
