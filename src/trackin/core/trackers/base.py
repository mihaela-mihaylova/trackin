"""What every tracker has in common. A tracker is made for one
TrackingProblem, with the tracking settings (LinkingParams); it hears of
every change to the problem, and proposes tracks for it."""

import dataclasses

from ..detection import DetId
from ..problem import LinksFixed
from ..scoring import LinkCache, LinkingParams, LinkTable, candidate_links, track_detections, track_links

LinkKey = tuple[DetId, DetId]
"""(source, target) of a link."""
WeightedLink = tuple[DetId, DetId, float]
"""(source, target, gain) of a candidate link."""


class Tracker:
    """The base of all trackers. A tracker builds on it and sets `name`
    (how it is chosen, e.g. "viterbi") and `label` (how it is shown in the
    widget). It proposes one track at a time (propose_track), gives all
    tracks at once (solve), or both: each has the other from Tracker."""

    name = ""
    label = ""
    # the tracker's settings: LinkingParams, or a dataclass built on it that
    # adds settings of the tracker's own; the widget shows a control for each
    Params = LinkingParams
    # whether re-solving after edits can be put off (auto_resolve, outdated,
    # resolve); see GlobalSolverTracker
    deferrable = False
    auto_resolve = True
    outdated = False

    def __init_subclass__(cls, **kwargs):
        """A tracker without propose_track and without solve, or whose Params
        are not built on LinkingParams, is refused as soon as it is
        defined."""
        super().__init_subclass__(**kwargs)
        if cls.propose_track is Tracker.propose_track and cls.solve is Tracker.solve:
            raise TypeError(f"{cls.__name__} must implement propose_track() or solve()")
        if not issubclass(cls.Params, LinkingParams):
            raise TypeError(f"{cls.__name__}.Params must extend LinkingParams")

    def __init__(self, problem, params=None, **kwargs):
        """A tracker for `problem` with the tracking settings `params` (by
        default its Params()). Single settings can also be given by name,
        e.g. max_gap=1: on their own they make the settings, and with
        `params` they replace those fields of it."""
        if params is None:
            params = self.Params(**kwargs)
        elif kwargs:
            params = dataclasses.replace(params, **kwargs)
        self.problem = problem
        # the tracking settings: linking distance, frames skipped, score
        self.params = params
        problem.subscribe(self.on_event)

    @classmethod
    def availability(cls):
        """None if the tracker can run here; otherwise what it is missing,
        e.g. an extra package it needs."""
        return None

    def close(self):
        """Stop hearing of the problem's changes, e.g. when a tracker with
        other settings takes over."""
        self.problem.unsubscribe(self.on_event)

    def on_event(self, message):
        """Called after every change to the problem (see problem.py for the
        messages). A tracker that keeps something between proposals updates
        it here; by default there is nothing to update."""

    def resolve(self):
        """Bring outdated tracks up to date (only for trackers whose
        re-solving can be put off); by default there is nothing to do."""

    def propose_track(self):
        """The track with the largest gain among those solve gives (see
        best_track)."""
        return best_track(self.problem, self.solve(), self.params)

    def solve(self):
        """All tracks at once: propose a track, take its detections out,
        and repeat until no track is left, on a copy of the problem (the
        problem itself is not changed). Each track as propose_track gives
        it: the detection's index in each frame, or -1."""
        problem = self.problem.copy()
        tracker = type(self)(problem, self.params)
        tracks = []
        try:
            while (track := tracker.propose_track()) is not None:
                dets = track_detections(track)
                if not dets:
                    break
                tracks.append(track)
                problem.remove_detections(dets)
        finally:
            tracker.close()
        return tracks

    def stats(self):
        """The numbers shown in the widget: the available detections; the
        connections, i.e. the allowed links between detections; and how many
        of those jump over frames without a detection (gap_connections)."""
        connections = gap_connections = 0
        for link in candidate_links(self.problem, self.params):
            connections += 1
            if link.target[0] - link.source[0] > 1:
                gap_connections += 1
        return {
            "detections": self.problem.detections.n_active,
            "connections": connections,
            "gap_connections": gap_connections,
        }


def best_track(problem, tracks, params):
    """The track with the largest total gain (see LinkTable.gain); of equally
    good tracks, the one that starts first. None if no track has a
    detection."""
    table = LinkTable(problem, params)
    best, best_key = None, None
    for track in tracks:
        dets = track_detections(track)
        if not dets:
            continue
        key = (-table.gain(track), dets[0])
        if best_key is None or key < best_key:
            best, best_key = track, key
    return best


def tracks_from_successors(problem, succ):
    """The tracks of the chosen links `succ` ({source: target}): one from
    each available detection that no chosen link goes into."""
    has_pred = set(succ.values())
    return [track_from(problem, det, succ) for det in problem.detections.active_ids() if det not in has_pred]


def track_from(problem, start, succ):
    """The track that follows the chosen links `succ` from `start`."""
    track = [-1] * problem.detections.n_frames
    current = start
    while current is not None:
        track[current[0]] = current[1]
        current = succ.get(current)
    return track


def fixed_link_bonus(params, n_detections):
    """More than the total gain of any choice of links: at most one link
    out of each detection, each worth at most (max_gap + 1) × max_score.
    A fixed link gets it, so it is always chosen."""
    return params.max_score * (params.max_gap + 1) * (n_detections + 1)


class GlobalSolverTracker(Tracker):
    """The base of trackers that solve the whole problem at once (min-cost
    flow, SAT).

    Such a solver chooses links, at most one into and one out of each
    detection, with the largest total gain; the tracks follow from them. A
    fixed link (W) gets fixed_link_bonus added to its gain, so it is always
    chosen.

    The chosen links are kept between edits. An edit changes only a few
    links (see LinkCache), and the solver is told which before the next
    proposal. The old choice minus the links that are gone is still the
    best if no link was added or gained, apart from chosen ones; no chosen
    link lost gain; and every chosen link that is gone lost both its
    detections. That is so after accepting one of its tracks, fixing links
    it chose, or ending a track where it ends: nothing is solved again.
    Otherwise the solver solves again, ideally only where the edit changed
    something.

    With auto_resolve off, such an edit only patches the choice: links that
    are gone are dropped and fixed links put in. The tracks stay valid but
    may not be the best, and `outdated` is set until resolve().

    A tracker built on it gives either _solve_problem, which solves from
    scratch whenever the choice may no longer be the best, or the three
    _solver_ methods, which update the choice where the edit changed
    something."""

    deferrable = True

    def __init__(self, problem, params=None, **kwargs):
        """See Tracker."""
        super().__init__(problem, params, **kwargs)
        self._auto_resolve = True
        self._outdated = False
        # the links and their gains; made when first needed
        self._links = None
        # the solver's links: those with a gain, fixed ones with the bonus,
        # {(source, target): weight}
        self._weights = {}
        self._bonus = 0.0
        # the chosen links, {source: target}
        self._succ = {}
        # links fixed since the last _sync (they gain the bonus)
        self._fixed_since_sync = {}
        # the tracks of the chosen links, made when first needed
        self._tracks = None

    @property
    def auto_resolve(self):
        """Whether to solve again after every edit that may need it."""
        return self._auto_resolve

    @auto_resolve.setter
    def auto_resolve(self, value):
        self._auto_resolve = bool(value)
        if self._auto_resolve and self._outdated:
            self.resolve()

    @property
    def outdated(self):
        """Whether edits may have made the tracks not the best, and they wait
        for resolve() (only with auto_resolve off)."""
        if not self._auto_resolve and self._links is not None:
            self._sync()  # only patches the choice, which is quick
        return self._outdated

    def resolve(self):
        """Solve again if the tracks are outdated."""
        self._sync()
        if self._outdated:
            self._set_solution(self._solver_optimise())
            self._outdated = False

    def on_event(self, message):
        """Take in a change to the problem: the links follow at once, the
        choice at the next proposal."""
        self._tracks = None
        if self._links is None:
            return  # made from the problem as it is when first needed
        self._links.apply(message)
        if isinstance(message, LinksFixed):
            # a link that becomes fixed gains the bonus, even if its gain stays
            self._fixed_since_sync.update(dict.fromkeys(message.links))

    def solve(self):
        """All tracks of the chosen links."""
        self._sync()
        return [list(track) for track in self._current_tracks()]

    def propose_track(self):
        """The track of the chosen links with the largest gain; of equally
        good tracks, the one that starts first (as best_track)."""
        self._sync()
        gains, succ = self._links.gains, self._succ
        has_pred = set(succ.values())
        best, best_key = None, None
        for start in self.problem.detections.active_ids():
            if start in has_pred:
                continue
            gain = 0.0
            current = start
            while (following := succ.get(current)) is not None:
                gain += gains[(current, following)]
                current = following
            key = (-gain, start)
            if best_key is None or key < best_key:
                best, best_key = start, key
        return None if best is None else track_from(self.problem, best, succ)

    def stats(self):
        """As Tracker.stats, from the kept links."""
        self._sync()
        return {
            "detections": self.problem.detections.n_active,
            "connections": self._links.n_links + self._links.n_gap_links,
            "gap_connections": self._links.n_gap_links,
        }

    # -- keeping the choice up to date

    def _sync(self):
        """Bring the links, and the chosen links, up to date with the
        problem."""
        if self._links is None:
            self._links = LinkCache(self.problem, self.params)
            self._bonus = fixed_link_bonus(self.params, self.problem.detections.n_total)
            self._weights = {}
            for key, gain in self._links.gains.items():
                weight = self._weight(key, gain)
                if weight is not None:
                    self._weights[key] = weight
            self._solver_reset()
            self._solver_apply(dict(self._weights), optimal=False)
            self._set_solution(self._solver_optimise())
            self._outdated = False
            return
        changes = self._changes()
        if not changes:
            return
        optimal = not self._outdated and self._keeps_optimum(changes)
        for (a, b), weight in changes.items():
            if weight is None:
                del self._weights[(a, b)]
                if self._succ.get(a) == b:
                    del self._succ[a]
            else:
                self._weights[(a, b)] = weight
        self._solver_apply(changes, optimal)
        if not optimal:
            if self._auto_resolve:
                self._set_solution(self._solver_optimise())
            else:
                self._put_fixed_links()
                self._outdated = True
        self._tracks = None

    def _weight(self, key, gain):
        """A link's weight for the solver: its gain, plus the bonus if it is
        fixed; None if it has no gain."""
        if self.problem.fixed_links.get(key[0]) == key[1]:
            gain += self._bonus
        return gain if self.params.has_gain(gain) else None

    def _changes(self):
        """The solver's links changed since the last _sync: their new
        weight, or None for a link that is gone."""
        keys = dict.fromkeys(self._links.refresh())
        keys.update(self._fixed_since_sync)
        self._fixed_since_sync = {}
        bonus = fixed_link_bonus(self.params, self.problem.detections.n_total)
        if bonus != self._bonus:  # detections were added
            self._bonus = bonus
            keys.update(dict.fromkeys(self.problem.fixed_links.items()))
        changes = {}
        for key in keys:
            gain = self._links.gains.get(key)
            weight = None if gain is None else self._weight(key, gain)
            if self._weights.get(key) != weight:
                changes[key] = weight
        return changes

    def _keeps_optimum(self, changes):
        """Whether the chosen links, minus those that are gone, are still the
        best (see the class description)."""
        dets = self.problem.detections
        for (a, b), weight in changes.items():
            old = self._weights.get((a, b))
            chosen = self._succ.get(a) == b
            if weight is None:
                if chosen and (dets.is_active(a) or dets.is_active(b)):
                    return False  # a detection that stays lost its link
            elif chosen:
                if weight < old:
                    return False  # a chosen link lost gain
            elif old is None or weight > old:
                return False  # a link that may now be worth choosing
        return True

    def _put_fixed_links(self):
        """Patch the choice: every fixed link is chosen, in place of the
        links it conflicts with."""
        pred = {b: a for a, b in self._succ.items()}
        for a, b in self.problem.fixed_links.items():
            if (a, b) not in self._weights or self._succ.get(a) == b:
                continue
            other = pred.pop(b, None)
            if other is not None:
                del self._succ[other]
            old = self._succ.get(a)
            if old is not None:
                del pred[old]
            self._succ[a] = b
            pred[b] = a

    def _set_solution(self, succ):
        self._succ = dict(succ)
        self._tracks = None

    def _current_tracks(self):
        if self._tracks is None:
            self._tracks = tracks_from_successors(self.problem, self._succ)
        return self._tracks

    # -- the solver: give _solve_problem, or these three

    def _solve_problem(self):
        """All tracks, solved from scratch (for solvers that cannot update
        their choice)."""
        raise NotImplementedError

    def _solver_reset(self):
        """Forget every link; they all come in the next _solver_apply."""
        self._full_solution = {}
        self._full_solve_needed = True

    def _solver_apply(self, changes, optimal):
        """Take in the changed links: the new weight of each, or None for a
        link that is gone. `optimal`: the chosen links, minus those that are
        gone, stay the best, so these changes need no solving."""
        for a, b in [key for key, weight in changes.items() if weight is None]:
            if self._full_solution.get(a) == b:
                del self._full_solution[a]
        if not optimal:
            self._full_solve_needed = True

    def _solver_optimise(self):
        """Solve again wherever the changes since the last call may have
        made the choice not the best; return all chosen links,
        {source: target}."""
        if self._full_solve_needed:
            self._full_solution = {a: b for track in self._solve_problem() for a, b in track_links(track)}
            self._full_solve_needed = False
        return self._full_solution
