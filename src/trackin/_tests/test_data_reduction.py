"""The data reduction before a global solver: the links taken without it, and
the groups the solver gets."""

import random

import pytest

from trackin.core.session import Session
from trackin.core.trackers.data_reduction import (
    link_groups,
    solve_in_parts,
    take_obvious_links,
)
from trackin.core.trackers.mincost import min_cost_links

from .test_global_solvers import best_gain, check_optimal, is_valid

# A and C can each go to B or D
EASY = [("A", "B", 90), ("A", "D", 30), ("C", "B", 40), ("C", "D", 20)]
# E and G can each go to F or H, and all four links are worth about the same
HARD = [("E", "F", 50), ("E", "H", 45), ("G", "F", 48), ("G", "H", 46)]


def test_takes_obvious_links_in_rounds():
    """A -> B (90) is taken, as it rules out at most 30 + 40. That drops A -> D
    and C -> B, and only then is C -> D taken too."""
    taken, rest = take_obvious_links(EASY)
    assert taken == [("A", "B", 90), ("C", "D", 20)]
    assert rest == []


def test_leaves_links_that_are_not_obvious():
    """E -> F (50) has the largest gain, but would rule out 45 + 48, so it is
    left for the solver, as are the other three links."""
    taken, rest = take_obvious_links(HARD)
    assert taken == []
    assert sorted(rest) == sorted(HARD)


def test_link_worth_exactly_what_it_rules_out_is_taken():
    """A link is taken when its gain equals the sum of the two best links it
    rules out, and left when it is any smaller."""
    others = [("A", "D", 30), ("C", "B", 40), ("C", "D", 65)]
    assert ("A", "B", 70) in take_obvious_links([("A", "B", 70), *others])[0]
    assert ("A", "B", 69) not in take_obvious_links([("A", "B", 69), *others])[0]


def test_groups_links_that_compete():
    """Links with the same source or the same target are in one group, also
    through another link. E -> M only follows C -> E, so it is on its own."""
    competing = [("A", "D", 50), ("C", "D", 48), ("C", "E", 45)]
    follows = ("E", "M", 60)
    groups = [sorted(group) for group in link_groups([*competing, follows])]
    assert sorted(groups) == [competing, [follows]]


def test_solver_gets_only_what_is_left():
    """The obvious links are chosen without the solver, which gets each group
    of the rest once; its choice is added to theirs."""
    # frame 2 -> 3 for F and H, just as close as HARD
    hard_too = [("F", "P", 60), ("F", "Q", 55), ("H", "P", 58), ("H", "Q", 57)]
    seen = []

    def solve(group):
        seen.append(sorted(group))
        return min_cost_links(group)

    chosen = solve_in_parts([*EASY, *HARD, *hard_too], solve)
    assert sorted(seen) == [sorted(HARD), sorted(hard_too)]
    assert sorted(chosen) == [
        ("A", "B", 90),
        ("C", "D", 20),
        ("E", "F", 50),
        ("F", "P", 60),
        ("G", "H", 46),
        ("H", "Q", 57),
    ]


def test_solve_in_parts_is_optimal():
    """With the data reduction, the chosen links still have the largest total
    gain, on the same random sets of links as the solvers alone."""
    check_optimal(lambda links: solve_in_parts(links, min_cost_links))


def test_solve_in_parts_is_optimal_with_equal_gains():
    """The same when many links have equal gains, where the rule for obvious
    links is met exactly or missed narrowly."""
    rng = random.Random(1)
    for _ in range(100):
        pairs = {(rng.choice("ABCD"), rng.choice("PQRS")) for _ in range(9)}
        links = [(a, b, rng.randint(1, 3)) for a, b in sorted(pairs)]
        chosen = solve_in_parts(links, min_cost_links)
        assert is_valid(chosen)
        assert set(chosen) <= set(links)
        assert sum(g for _, _, g in chosen) == best_gain(links)


def test_solve_in_parts_of_nothing():
    """With no links, none are chosen and the solver is not called."""
    assert solve_in_parts([], None) == []


def test_sat_tracker_uses_the_data_reduction(monkeypatch):
    """The MaxSAT tracker finds the tracks of two cells that barely move
    without calling its solver, although their links compete."""
    pytest.importorskip("pysat")
    import pandas as pd

    from trackin.core.trackers import sat

    def solver(links):
        raise AssertionError("the solver was called")

    monkeypatch.setattr(sat, "max_sat_links", solver)
    df = pd.DataFrame({"tframe": [0, 0, 1, 1], "x": [0, 30, 1, 31]})
    df = df.assign(y=0, displ_y=0, displ_x=0)
    session = Session.from_dataframe(df, tracker="sat")
    assert sorted(session.tracker.solve()) == [[0, 0], [1, 1]]
