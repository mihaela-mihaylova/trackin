"""The candidate links kept up to date as the problem changes (LinkCache)."""

import random

import pytest

from trackin._tests.test_viterbi_tracker import random_edit, random_session
from trackin.core.scoring import LinkCache, candidate_links


@pytest.mark.parametrize("max_gap", [0, 1, 2])
@pytest.mark.parametrize("link_added", [True, False])
@pytest.mark.parametrize("tracked", [False, True])
def test_link_cache_follows_every_edit(max_gap, link_added, tracked):
    """After any sequence of edits (accept, W, X, D, Shift-Z, Shift-click),
    the cached links are the candidate links made afresh, and refresh
    reported every change. 15 random movies, 25 random edits each."""
    for seed in range(15):
        rng = random.Random(seed)
        session = random_session(rng, tracked)
        session.set_params(max_gap=max_gap, link_added_detections=link_added)
        problem, params = session.problem, session.tracker.params
        cache = LinkCache(problem, params)
        problem.subscribe(cache.apply)
        known = dict(cache.gains)
        for step in range(25):
            edit = random_edit(rng, session)
            for key, gain in cache.refresh().items():
                if gain is None:
                    del known[key]
                else:
                    known[key] = gain
            expected = {(link.source, link.target): link.gain for link in candidate_links(problem, params)}
            assert cache.gains == expected, f"seed {seed}, step {step}: {edit}"
            assert known == expected, f"seed {seed}, step {step}: {edit}"  # refresh reported every change
            n_links = sum(1 for a, b in expected if b[0] - a[0] == 1)
            assert (cache.n_links, cache.n_gap_links) == (n_links, len(expected) - n_links)
