"""Global solvers keep their links and chosen links between edits. After any
sequence of edits, both must be what a new tracker makes of the edited
problem."""

import random

import pytest

from trackin._tests.test_gaps import check_valid_tracks
from trackin._tests.test_viterbi_tracker import random_edit, random_session
from trackin.core.scoring import LinkCache, LinkingParams, candidate_links, track_links
from trackin.core.session import Session
from trackin.core.trackers import available_trackers, best_track, create_tracker

# every global solver that can run here, by name
GLOBAL_SOLVERS = [
    pytest.param(name, marks=pytest.mark.skipif(cls.availability() is not None, reason=str(cls.availability())))
    for name, cls in available_trackers().items()
    if cls.deferrable
]


def session_with(rng, name, params, tracked=False):
    """A random session (see random_session) tracked by the tracker of that
    name with these settings."""
    return Session(random_session(rng, tracked).problem, params, tracker=name)


def total_weight(tracker, tracks):
    """The total of the solver's weights over the links of the tracks (gains,
    plus the bonus of fixed links)."""
    return sum(tracker._weights[link] for track in tracks for link in track_links(track))


def check_valid(session, tracks):
    """The tracks use every available detection once, only allowed links,
    and every fixed link between available detections."""
    problem, params = session.problem, session.tracker.params
    check_valid_tracks(problem, tracks, max_score=params.max_score, max_gap=params.max_gap)
    assert sorted((t, i) for track in tracks for t, i in enumerate(track) if i >= 0) == \
        sorted(problem.detections.active_ids())
    succ = {a: b for track in tracks for a, b in track_links(track)}
    for a, b in problem.fixed_links.items():
        if problem.detections.is_active(a) and problem.detections.is_active(b):
            assert succ.get(a) == b, f"fixed link {a}->{b} is not used"


def check_like_fresh(session):
    """The tracker's links, counts, tracks and proposal are those of a new
    min-cost tracker for the same problem (equally good tracks may differ
    in their links, so their total weight is compared)."""
    tracker, problem, params = session.tracker, session.problem, session.tracker.params
    tracks = tracker.solve()
    check_valid(session, tracks)
    links = {(link.source, link.target): link.gain for link in candidate_links(problem, params)}
    assert tracker._links.gains == links
    n_gap_links = sum(1 for a, b in links if b[0] - a[0] > 1)
    assert tracker.stats() == {"detections": problem.detections.n_active,
                               "connections": len(links), "gap_connections": n_gap_links}
    fresh = create_tracker("mincost", problem.copy(), params)
    assert total_weight(tracker, tracks) == pytest.approx(total_weight(fresh, fresh.solve()), rel=1e-12)
    assert tracker.propose_track() == best_track(problem, tracks, params)
    if hasattr(tracker, "_network"):
        tracker._network.check()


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


@pytest.mark.parametrize("name", GLOBAL_SOLVERS)
@pytest.mark.parametrize("max_gap", [0, 1, 2])
@pytest.mark.parametrize("link_added", [True, False])
def test_solution_follows_every_edit(name, max_gap, link_added):
    """After every edit (accept, W, X, D, Shift-Z, Shift-click), the tracks
    are as good as those of a new tracker. 6 random movies, 20 random edits
    each; every third movie has earlier tracks."""
    params = LinkingParams(max_distance=25, max_gap=max_gap, link_added_detections=link_added)
    for seed in range(6):
        rng = random.Random(seed)
        session = session_with(rng, name, params, tracked=seed % 3 == 0)
        check_like_fresh(session)
        for step in range(20):
            edit = random_edit(rng, session)
            try:
                check_like_fresh(session)
            except AssertionError as error:
                raise AssertionError(f"seed {seed}, step {step}: {edit}") from error


@pytest.mark.parametrize("name", GLOBAL_SOLVERS)
@pytest.mark.parametrize("max_gap", [0, 2])
def test_deferred_solution_stays_valid_until_resolved(name, max_gap):
    """With auto_resolve off, the tracks stay valid after every edit, though
    perhaps not the best; resolve(), or turning auto_resolve on, makes them
    the best again."""
    params = LinkingParams(max_distance=25, max_gap=max_gap)
    for seed in range(6):
        rng = random.Random(seed)
        session = session_with(rng, name, params)
        tracker = session.tracker
        tracker.auto_resolve = False
        assert not tracker.outdated
        for step in range(20):
            random_edit(rng, session)
            check_valid(session, tracker.solve())
            if tracker.outdated and step % 5 == 4:
                tracker.resolve()
                assert not tracker.outdated
                check_like_fresh(session)
        tracker.auto_resolve = True
        assert not tracker.outdated
        check_like_fresh(session)


@pytest.mark.parametrize("name", GLOBAL_SOLVERS)
def test_auto_resolve_is_kept_when_switching_tracker(name):
    """auto_resolve off, set while Viterbi (which ignores it) is in use,
    still holds for a global solver that takes over."""
    session = Session(random_session(random.Random(0), tracked=False).problem, tracker="viterbi", auto_resolve=False)
    assert not session.solution_outdated  # viterbi never is
    session.set_tracker(name)
    assert session.tracker.auto_resolve is False


@pytest.mark.parametrize("name", GLOBAL_SOLVERS)
def test_the_session_resolves_and_proposes_again(name):
    """With auto_resolve off, an edit leaves the session's tracks outdated;
    resolve(), or turning auto_resolve on, makes them the best again, and
    resolve() proposes the best track."""
    session = session_with(random.Random(3), name, LinkingParams(max_distance=25))
    session.auto_resolve = False

    def delete_second_of_a_track():
        track = next(t for t in session.tracker.solve() if sum(i >= 0 for i in t) >= 3)
        session.delete_detection(*[(t, i) for t, i in enumerate(track) if i >= 0][1])

    delete_second_of_a_track()
    assert session.solution_outdated
    session.resolve()
    assert not session.solution_outdated
    assert session.proposal == session.tracker.propose_track()
    check_like_fresh(session)

    delete_second_of_a_track()
    assert session.solution_outdated
    session.auto_resolve = True
    assert not session.solution_outdated
    check_like_fresh(session)


@pytest.mark.parametrize("name", GLOBAL_SOLVERS)
@pytest.mark.parametrize("max_gap", [0, 2])
def test_edits_that_keep_the_best_tracks_solve_nothing(name, max_gap):
    """W on the proposal, X where it ends anyway, and accepting it keep the
    chosen links the best: nothing is solved again. Deleting a detection
    whose neighbour stays does make it solve again."""
    params = LinkingParams(max_distance=25, max_gap=max_gap)
    session = session_with(random.Random(3), name, params)
    tracker = session.tracker
    session.propose()
    calls = []
    optimise = tracker._solver_optimise
    tracker._solver_optimise = lambda: calls.append(1) or optimise()

    def last_frame(track):
        return max(t for t, i in enumerate(track) if i >= 0)

    session.save_segment(session.proposal, last_frame(session.proposal))
    session.delete_all_connections(list(session.proposal), last_frame(session.proposal))
    session.accept_track(session.proposal)
    assert calls == []
    check_like_fresh(session)

    track = next(t for t in tracker.solve() if sum(i >= 0 for i in t) >= 2)
    second = [(t, i) for t, i in enumerate(track) if i >= 0][1]
    session.delete_detection(*second)
    session.propose()
    assert calls
