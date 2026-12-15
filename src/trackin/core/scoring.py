"""Which links between detections are allowed, and what they cost: the rule
the tracking graph is built from (see tracking.generate_graph)."""

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

import numpy as np

from .problem import DetectionAdded, DetectionsRemoved, LinksFixed, OutgoingForbidden

# The largest bonus a jump over frames gets, as a share of max_score: it
# only makes bridging a gap beat ending the track there, and prefers the
# candidate nearest to the prediction
GAP_BONUS = 0.001

SCORE_FUNCS = ("squared", "linear")

# Gains are compared with this share of max_score, so that a rounding error
# does not count as a gain
REL_TOL = 1e-9


@dataclass
class LinkingParams:
    """The tracking settings. Each field's metadata describes its control in
    the widget: label, unit, min, max, step, and widget ("slider")."""

    max_distance: float = field(
        default=40.0,
        metadata={"label": "max linking distance", "unit": "px", "min": 1.0, "max": 200.0, "step": 1.0, "widget": "slider"},
    )
    max_gap: int = field(
        default=0,
        metadata={"label": "max frames skipped", "min": 0, "max": 10, "step": 1},
    )
    score_func: Literal["squared", "linear"] = field(default="squared", metadata={"label": "score"})
    # whether a detection added by hand gets links like any other; if not,
    # it is only joined to a track by fixing links through it (W)
    link_added_detections: bool = field(default=True, metadata={"label": "link added detections"})

    def __post_init__(self):
        if self.score_func not in SCORE_FUNCS:
            raise ValueError(f"score_func must be one of {SCORE_FUNCS}, got {self.score_func!r}")
        if not self.max_distance > 0:
            raise ValueError("max_distance must be > 0")
        if self.max_gap < 0 or int(self.max_gap) != self.max_gap:
            raise ValueError("max_gap must be a whole number >= 0")
        self.max_gap = int(self.max_gap)

    @property
    def max_score(self):
        """The largest allowed score of a link between consecutive frames:
        max_distance squared for the 'squared' score, max_distance for
        'linear'. Also what the graph charges for a frame without a
        detection."""
        return self.max_distance ** 2 if self.score_func == "squared" else float(self.max_distance)

    def cost_limit(self, k):
        """The largest allowed score of a link spanning k frames: k times the
        linking distance, so k² × max_score for 'squared' (max_score is the
        distance squared) and k × max_score for 'linear'."""
        return k * k * self.max_score if self.score_func == "squared" else k * self.max_score

    def has_gain(self, gain):
        """Whether a link's gain is more than a rounding error above 0."""
        return gain > REL_TOL * self.max_score

    @classmethod
    def from_max_score(cls, max_score, score_func="squared", **kwargs):
        """Settings from a largest allowed score, e.g. 1600 (40 px) for the
        squared score."""
        distance = math.sqrt(max_score) if score_func == "squared" else max_score
        return cls(max_distance=distance, score_func=score_func, **kwargs)


class Link(NamedTuple):
    """An allowed link from detection `source` to detection `target`, each
    given as (t, i). `weight` is what the link costs in the tracking graph;
    `gain` is how much better the link is than leaving its frames without a
    detection: max_score for each frame it spans, minus its weight."""
    source: tuple
    target: tuple
    weight: float
    gain: float


def candidate_links(problem, params, strict_jumps=False):
    """All allowed links of the movie, one Link at a time (see link_matrices
    for `strict_jumps`). For each frame t:
    first the normal links (k = 1), then the jumps over 1, 2, ... max_gap
    frames without a detection, as far as the last frame, and then the fixed
    links (W) spanning more frames than that, at weight 0.

    The links spanning k frames come row by row: detection 0 of frame t to
    the detections of frame t+k in order, then detection 1, ... The order
    matters, as it decides which of two equally good tracks is proposed."""
    n_frames = problem.detections.n_frames
    max_k = params.max_gap + 1
    for t in range(n_frames - 1):
        for k in range(1, min(max_k, n_frames - 1 - t) + 1):
            _, allowed, weight = link_matrices(problem, t, params, k, strict_jumps)
            for i, j in zip(*np.nonzero(allowed)):
                w = float(weight[i, j])
                yield Link((t, int(i)), (t + k, int(j)), w, k * params.max_score - w)
        for i in range(len(problem.detections.frame(t))):
            target = fixed_link_beyond(problem, (t, i), max_k)
            if target is not None:
                n_spanned = target[0] - t    # how many frames the link spans
                yield Link((t, i), target, 0.0, n_spanned * params.max_score)


def link_matrices(problem, t, params, k=1, strict_jumps=False):
    """The links from the detections in frame `t` to those in frame t+k, for
    a TrackingProblem (the detections and the user's edits) and the tracking
    settings `params` (LinkingParams).

    Returns three tables (numpy arrays) `(cost, allowed, weight)`, each with
    one row per detection in frame t and one column per detection in frame
    t+k, so e.g. allowed[i, j] is about the link from detection i in frame t
    to detection j in frame t+k:

    - cost: how far detection j is from where detection i is predicted to
      be in frame t+k (its position plus k times its displacement): dy² + dx²
      for score_func 'squared', and the square root of that for 'linear'.
    - allowed: whether the link may be made: cost at most
      params.cost_limit(k), i.e. within k times the linking
      distance. For a file with tracks from an earlier run, two detections
      of the same earlier track are always linked, whatever their cost (a
      jump only over a real gap in that track).
    - weight: what the link costs in the tracking graph, as a decimal. For
      k = 1 the cost, and cost / max_score for two detections of the same
      earlier track. A link spanning k > 1 frames (a jump over frames
      without a detection) weighs k × max_score, like the k frames it spans,
      minus a bonus of up to GAP_BONUS × max_score, larger the nearer it is
      to the prediction.

    The user's edits are taken into account: a deleted detection has no
    links, nor has one added by hand (unless
    params.link_added_detections); a detection whose link was fixed (W)
    has only that link, at weight 0, whatever its cost, in the table of the
    frame it goes to (and none if that detection was deleted since); a
    detection where its track was ended (X) has none.

    A link spanning k > 1 frames is not allowed if either of its detections
    could link to a detection added by hand in a frame it skips: the user
    marked the cell as present there, so the track should not jump past it.
    With `strict_jumps` (strict rule) this holds for every detection present
    in a skipped frame. A tracker that finds one track at a time (Viterbi)
    needs it: otherwise a track could jump onto another cell's longer
    future, leaving detections of both cells behind. Trackers that choose
    all tracks together weigh what such a jump takes from other tracks, and
    do not. Links fixed with W and links within an earlier track are
    kept."""
    cost, allowed, weight, protected = _link_tables(problem, t, params, k)
    if k >= 2 and allowed.any():
        a_blocked, b_blocked = _jump_blockers(problem, t, params, k, strict_jumps)
        allowed &= ~(a_blocked[:, None] | b_blocked[None, :]) | protected
    return cost, allowed, weight


def _jump_blockers(problem, t, params, k, strict):
    """Which detections in frame t (a_blocked) could link to a blocking
    detection in a frame between t and t+k, and which in frame t+k
    (b_blocked) such a detection could link to. A detection present there
    blocks if it was added by hand (the user marked the cell there), or
    whatever it is if `strict`; here it is linked like any other."""
    detections = problem.detections
    # whether a detection could link to a blocking one, which here gets
    # links even if added by hand
    linkable = dataclasses.replace(params, link_added_detections=True)
    a_blocked = np.zeros(len(detections.frame(t)), dtype=bool)
    b_blocked = np.zeros(len(detections.frame(t + k)), dtype=bool)
    for j in range(1, k):
        # the detections in the skipped frame t+j that block
        blocking = np.array([d.active and (strict or d.added) for d in detections.frame(t + j)], dtype=bool)
        if not blocking.any():
            continue
        _, from_a, _, _ = _link_tables(problem, t, linkable, j)
        _, to_b, _, _ = _link_tables(problem, t + j, linkable, k - j)
        if from_a.size:
            # A could reach a blocking detection
            a_blocked |= (from_a & blocking[None, :]).any(axis=1)
        if to_b.size:
            # a blocking detection could reach B
            b_blocked |= (to_b & blocking[:, None]).any(axis=0)
    return a_blocked, b_blocked


def _link_tables(problem, t, params, k):
    """link_matrices' (cost, allowed, weight) without the strict rule, and
    `protected`: the links fixed with W and the links within an earlier
    track, which the strict rule keeps."""
    detections = problem.detections
    source = detections.frame(t)
    target = detections.frame(t + k)
    n, m = len(source), len(target)
    if n == 0 or m == 0:
        empty = np.zeros((n, m), dtype=bool)
        return np.zeros((n, m)), empty, np.zeros((n, m)), empty.copy()

    predicted_y = np.array([d.y + k * int(d.displ_y) for d in source])
    predicted_x = np.array([d.x + k * int(d.displ_x) for d in source])
    dy = predicted_y[:, None] - np.array([d.y for d in target])[None, :]
    dx = predicted_x[:, None] - np.array([d.x for d in target])[None, :]
    cost = dy * dy + dx * dx
    if params.score_func == 'linear':
        cost = np.sqrt(cost)

    limit = params.cost_limit(k)
    allowed = cost <= limit
    if k == 1:
        # a copy, as decimals: changing a weight must not change the cost,
        # and a decimal weight must not be cut to a whole number
        weight = cost.astype(float)
    else:
        bonus = GAP_BONUS * params.max_score * np.clip(1 - cost / limit, 0, 1)
        weight = k * params.max_score - bonus

    protected = np.zeros((n, m), dtype=bool)
    if detections.has_prior_tracks:
        same_track = np.array([[a.prior_track is not None and a.prior_track == b.prior_track
                                for b in target] for a in source], dtype=bool)
        if k > 1:
            # the track numbers of the available detections in the frames
            # between A's frame (t) and B's frame (t + k): frames t+1 … t+k-1
            in_skipped = {d.prior_track for j in range(1, k)
                          for d in detections.frame(t + j) if d.active}
            # for each detection A in frame t: True if A's own track has
            # nothing in those frames (a real gap in the earlier track)
            gap_in_track = np.array([a.prior_track not in in_skipped for a in source], dtype=bool)
            # a jump stays within the earlier track only over a real gap; a jump
            # over a detection of that track is treated like any other jump
            same_track &= gap_in_track[:, None]
        # links within an earlier track are always allowed, almost free, and
        # kept whatever is around them
        allowed = allowed | same_track
        weight = np.where(same_track, cost * (1 / params.max_score), weight)
        protected |= same_track

    # Only available detections are linked: not deleted, and not added by
    # hand (an added detection only gets the links to start or end a track),
    # unless params.link_added_detections
    linked = params.link_added_detections
    usable_source = np.array([d.active and (linked or not d.added) for d in source])
    usable_target = np.array([d.active and (linked or not d.added) for d in target])
    allowed &= usable_source[:, None] & usable_target[None, :]

    # The user's edits
    for i in range(n):
        source_det = (t, i)
        fixed_target = problem.fixed_links.get(source_det)
        if fixed_target is not None:
            # W: only the fixed link, at weight 0, whatever its cost, in the
            # table of the frame it goes to (none if its target has been
            # deleted since)
            allowed[i, :] = False
            if fixed_target[0] == t + k and detections.is_active(fixed_target):
                allowed[i, fixed_target[1]] = True
                weight[i, fixed_target[1]] = 0
                protected[i, fixed_target[1]] = True
        elif source_det in problem.no_outgoing:
            # X: the track ends here
            allowed[i, :] = False
    return cost, allowed, weight, protected


def fixed_link_beyond(problem, source, max_k):
    """The target of the fixed link (W) out of `source`, if that link spans
    more than `max_k` frames and its target is still available; else None."""
    target = problem.fixed_links.get(source)
    if (target is not None and target[0] - source[0] > max_k
            and problem.detections.is_active(target)):
        return target
    return None


def track_detections(track):
    """The detections of a track, (t, i) for each frame it has one in."""
    return [(t, i) for t, i in enumerate(track or []) if i >= 0]


class LinkCache:
    """The candidate links of a problem (without the strict rule), with
    their gains, kept up to date as the problem changes.

    Made once like candidate_links. After that, apply is told of every
    change to the problem, and refresh gives the links that changed since
    it was last called, so the links of the whole movie are never made
    again. Most edits only change the links of the detections they name:

    - a removed detection loses its links, and nothing else changes, as
      only detections added by hand block jumps here;
    - a source with a fixed link (W) keeps only that link, at weight 0, and
      one where the track ends (X) none at all;
    - a source whose fixed link was dropped (another W goes into its
      target, or its target was removed) gets its normal links again.

    A detection added by hand can block jumps over its frame, and in a file
    with earlier tracks a removed detection can open a gap in its track, so
    an edit on one recomputes the links of every pair of frames around it.
    These rules restate those of link_matrices and _jump_blockers; tests
    compare the result with candidate_links after random edits."""

    def __init__(self, problem, params):
        self.problem = problem
        self.params = params
        # the gain of each link, {(source, target): gain}
        self.gains = {}
        # how many links span one frame, and how many jump over frames
        self.n_links = 0
        self.n_gap_links = 0
        # each detection's targets and sources (dicts, to keep their order)
        self._out = {}
        self._in = {}
        # the pairs of frames (t, k) to recompute at the next refresh
        self._dirty_pairs = set()
        # the gain before the first change since the last refresh, of each
        # link changed since then (None: the link did not exist)
        self._before = {}
        for link in candidate_links(problem, params):
            self._put(link.source, link.target, link.gain)
        self._before.clear()

    def apply(self, message):
        """Take in a change to the problem, right after it was made."""
        dets = self.problem.detections
        if isinstance(message, DetectionAdded):
            self._mark_around(message.det[0])
        elif isinstance(message, DetectionsRemoved):
            for det in message.dets:
                self._drop_links_of(det)
                if dets[det].added or dets.has_prior_tracks:
                    self._mark_around(det[0])
            for det in message.freed:
                self._relink(det)
        elif isinstance(message, LinksFixed):
            for source, _ in message.links:
                self._reset_source(source)
                if dets[source].added:
                    self._mark_around(source[0])
            for det in message.freed:
                self._relink(det)
        elif isinstance(message, OutgoingForbidden):
            self._reset_source(message.det)
            if dets[message.det].added:
                self._mark_around(message.det[0])

    def refresh(self):
        """Bring the links up to date. Returns the new gain of every link
        that changed since the last call, or None for a link that is gone."""
        for t, k in sorted(self._dirty_pairs):
            self._recompute_pair(t, k)
        self._dirty_pairs.clear()
        changes = {}
        for key, old in self._before.items():
            new = self.gains.get(key)
            if new != old:
                changes[key] = new
        self._before.clear()
        return changes

    def _put(self, a, b, gain):
        """Add the link a -> b, or change its gain."""
        key = (a, b)
        old = self.gains.get(key)
        self._before.setdefault(key, old)
        if old is None:
            self._out.setdefault(a, {})[b] = None
            self._in.setdefault(b, {})[a] = None
            if b[0] - a[0] == 1:
                self.n_links += 1
            else:
                self.n_gap_links += 1
        self.gains[key] = gain

    def _drop(self, a, b):
        """Remove the link a -> b, if there is one."""
        key = (a, b)
        if key not in self.gains:
            return
        self._before.setdefault(key, self.gains.pop(key))
        for index, u, v in ((self._out, a, b), (self._in, b, a)):
            del index[u][v]
            if not index[u]:
                del index[u]
        if b[0] - a[0] == 1:
            self.n_links -= 1
        else:
            self.n_gap_links -= 1

    def _drop_links_of(self, det):
        """Remove every link out of and into det."""
        for b in list(self._out.get(det, ())):
            self._drop(det, b)
        for a in list(self._in.get(det, ())):
            self._drop(a, det)

    def _reset_source(self, a):
        """The links of a source that is now fixed or where the track ends:
        at most its fixed link, at weight 0, however many frames it spans."""
        for b in list(self._out.get(a, ())):
            self._drop(a, b)
        target = self.problem.fixed_links.get(a)
        dets = self.problem.detections
        if target is not None and dets.is_active(a) and dets.is_active(target):
            self._put(a, target, (target[0] - a[0]) * self.params.max_score)

    def _relink(self, a):
        """The links of a source whose fixed link was dropped: its normal
        links, made again at the next refresh. A detection added by hand may
        then block jumps over its frame again, so those are made again too."""
        for b in list(self._out.get(a, ())):
            self._drop(a, b)
        last = self.problem.detections.n_frames - 1
        for k in range(1, self.params.max_gap + 2):
            if a[0] + k <= last:
                self._dirty_pairs.add((a[0], k))
        if self.problem.detections[a].added:
            self._mark_around(a[0])

    def _mark_around(self, frame):
        """Recompute at the next refresh every pair of frames (t, t+k) with
        t <= frame <= t+k."""
        max_k = self.params.max_gap + 1
        last = self.problem.detections.n_frames - 1
        for t in range(max(0, frame - max_k), frame + 1):
            for k in range(max(1, frame - t), max_k + 1):
                if t + k <= last:
                    self._dirty_pairs.add((t, k))

    def _recompute_pair(self, t, k):
        """Make the links from frame t to frame t+k again."""
        _, allowed, weight = link_matrices(self.problem, t, self.params, k)
        new = {}
        for i, j in zip(*np.nonzero(allowed)):
            w = float(weight[i, j])
            new[((t, int(i)), (t + k, int(j)))] = k * self.params.max_score - w
        for i in range(len(self.problem.detections.frame(t))):
            a = (t, i)
            for b in [b for b in self._out.get(a, ()) if b[0] == t + k]:
                if (a, b) not in new:
                    self._drop(a, b)
        for (a, b), gain in new.items():
            self._put(a, b, gain)


class LinkTable:
    """The allowed links of a problem, looked up one at a time; the links
    between two frames are computed when first needed. Only valid until the
    problem changes. See link_matrices for `strict_jumps`."""

    def __init__(self, problem, params, strict_jumps=False):
        self.problem = problem
        self.params = params
        self.strict_jumps = strict_jumps
        # link_matrices of each pair of frames (t, k) computed so far
        self._pairs = {}

    def matrices(self, t, k):
        """link_matrices from frame t to frame t+k."""
        if (t, k) not in self._pairs:
            self._pairs[(t, k)] = link_matrices(self.problem, t, self.params, k, self.strict_jumps)
        return self._pairs[(t, k)]

    def link(self, a, b):
        """The Link from detection a to detection b, or None if that link is
        not allowed."""
        dets = self.problem.detections
        k = b[0] - a[0]
        if k < 1 or not (dets.exists(a) and dets.exists(b)):
            return None
        max_k = self.params.max_gap + 1
        if k > max_k:
            # only a fixed link (W) spans more frames than that
            if fixed_link_beyond(self.problem, a, max_k) == b:
                return Link(a, b, 0.0, k * self.params.max_score)
            return None
        _, allowed, weight = self.matrices(a[0], k)
        if not allowed[a[1], b[1]]:
            return None
        w = float(weight[a[1], b[1]])
        return Link(a, b, w, k * self.params.max_score - w)

    def gain(self, track):
        """The total gain of a track: the sum over its allowed links."""
        gain = 0.0
        for a, b in track_links(track):
            link = self.link(a, b)
            if link is not None:
                gain += link.gain
        return gain


def track_links(track):
    """The links of a track: each detection to the next one, also across
    frames without a detection (-1)."""
    previous = None
    for t, i in enumerate(track):
        if i >= 0:
            if previous is not None:
                yield previous, (t, i)
            previous = (t, i)
