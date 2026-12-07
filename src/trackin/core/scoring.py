"""Which links between detections are allowed, and what they cost: the rule
the tracking graph is built from (see tracking.generate_graph)."""

import numpy as np

# The largest bonus a jump over frames gets, as a share of max_score: it
# only makes bridging a gap beat ending the track there, and prefers the
# candidate nearest to the prediction
GAP_BONUS = 0.001


def cost_limit(k, max_score, score_func):
    """The largest allowed score of a link spanning k frames: k times the
    linking distance, so k² × max_score for 'squared' (max_score is the
    distance squared) and k × max_score for 'linear'."""
    return k * k * max_score if score_func == 'squared' else k * max_score


def link_matrices(problem, t, max_score, score_func, k=1):
    """The links from the detections in frame `t` to those in frame t+k, for
    a TrackingProblem (the detections and the user's edits).

    Returns three tables (numpy arrays) `(cost, allowed, weight)`, each with
    one row per detection in frame t and one column per detection in frame
    t+k, so e.g. allowed[i, j] is about the link from detection i in frame t
    to detection j in frame t+k:

    - cost: how far detection j is from where detection i is predicted to
      be in frame t+k (its position plus k times its displacement): dy² + dx²
      for score_func 'squared', and the square root of that for 'linear'.
    - allowed: whether the link may be made: cost at most
      cost_limit(k, max_score, score_func), i.e. within k times the linking
      distance. For a file with tracks from an earlier run, two detections
      of the same earlier track are always linked, whatever their cost.
    - weight: what the link costs in the tracking graph, as a decimal. For
      k = 1 the cost, and cost / max_score for two detections of the same
      earlier track. A link spanning k > 1 frames (a jump over frames
      without a detection) weighs k × max_score, like the k frames it spans,
      minus a bonus of up to GAP_BONUS × max_score, larger the nearer it is
      to the prediction.

    The user's edits are taken into account: a deleted detection has no
    links, nor has one added by hand; a detection whose link was fixed (W)
    has only that link, at weight 0, whatever its cost, in the table of the
    frame it goes to (and none if that detection was deleted since); a
    detection where its track was ended (X) has none.

    A link spanning k > 1 frames is not allowed if either of its detections
    could link to a detection present in a frame it skips (strict rule): the
    track should go through that detection rather than jump past it. Links
    fixed with W and links within an earlier track are kept."""
    cost, allowed, weight, protected = _link_tables(problem, t, max_score, score_func, k)
    if k >= 2 and allowed.any():
        a_blocked, b_blocked = _jump_blockers(problem, t, max_score, score_func, k)
        allowed &= ~(a_blocked[:, None] | b_blocked[None, :]) | protected
    return cost, allowed, weight


def _jump_blockers(problem, t, max_score, score_func, k):
    """Which detections in frame t (a_blocked) could link to a detection
    present in a frame between t and t+k, and which in frame t+k
    (b_blocked) such a detection could link to. A detection added by hand
    counts as present (the user marked the cell there), so here it is
    linked like any other."""
    detections = problem.detections
    a_blocked = np.zeros(len(detections.frame(t)), dtype=bool)
    b_blocked = np.zeros(len(detections.frame(t + k)), dtype=bool)
    for j in range(1, k):
        # the detections present in the skipped frame t+j
        present = np.array([d.active for d in detections.frame(t + j)], dtype=bool)
        if not present.any():
            continue
        _, from_a, _, _ = _link_tables(problem, t, max_score, score_func, j, link_added=True)
        _, to_b, _, _ = _link_tables(problem, t + j, max_score, score_func, k - j, link_added=True)
        if from_a.size:
            # A could reach a present detection
            a_blocked |= (from_a & present[None, :]).any(axis=1)
        if to_b.size:
            # a present detection could reach B
            b_blocked |= (to_b & present[:, None]).any(axis=0)
    return a_blocked, b_blocked


def _link_tables(problem, t, max_score, score_func, k, link_added=False):
    """link_matrices' (cost, allowed, weight) without the strict rule, and
    `protected`: the links fixed with W and the links within an earlier
    track, which the strict rule keeps. With `link_added`, detections added
    by hand are linked like the others."""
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
    if score_func == 'linear':
        cost = np.sqrt(cost)

    limit = cost_limit(k, max_score, score_func)
    allowed = cost <= limit
    if k == 1:
        # a copy, as decimals: changing a weight must not change the cost,
        # and a decimal weight must not be cut to a whole number
        weight = cost.astype(float)
    else:
        bonus = GAP_BONUS * max_score * np.clip(1 - cost / limit, 0, 1)
        weight = k * max_score - bonus

    protected = np.zeros((n, m), dtype=bool)
    if detections.has_prior_tracks:
        same_track = np.array([[a.prior_track is not None and a.prior_track == b.prior_track
                                for b in target] for a in source], dtype=bool)
        allowed = allowed | same_track
        weight = np.where(same_track, cost * (1 / max_score), weight)
        protected |= same_track

    # Only available detections are linked: not deleted, and not added by
    # hand (an added detection only gets the links to start or end a track),
    # unless link_added
    usable_source = np.array([d.active and (link_added or not d.added) for d in source])
    usable_target = np.array([d.active and (link_added or not d.added) for d in target])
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
