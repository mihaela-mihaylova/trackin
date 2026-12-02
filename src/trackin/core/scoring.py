"""Which links between detections are allowed, and what they cost: the rule
the tracking graph is built from (see tracking.generate_graph)."""

import numpy as np


def link_matrices(problem, t, max_score, score_func):
    """The links from the detections in frame `t` to those in frame t+1, for
    a TrackingProblem (the detections and the user's edits).

    Returns three tables (numpy arrays) `(cost, allowed, weight)`, each with
    one row per detection in frame t and one column per detection in frame
    t+1, so e.g. allowed[i, j] is about the link from detection i in frame t
    to detection j in frame t+1:

    - cost: how far detection j is from where detection i is predicted to
      be in frame t+1 (its position plus its displacement): dy² + dx² for
      score_func 'squared', and the square root of that for 'linear'.
    - allowed: whether the link may be made: cost <= max_score. For a file
      with tracks from an earlier run, two detections of the same earlier
      track are always linked, whatever their cost.
    - weight: what the link costs in the tracking graph, as a decimal: the
      cost, and cost / max_score for two detections of the same earlier
      track.

    The user's edits are taken into account: a deleted detection has no
    links, nor has one added by hand; a detection whose link was fixed (W)
    has only that link, at weight 0, whatever its cost (and none if that
    detection was deleted since); a detection where its track was ended (X)
    has none."""
    detections = problem.detections
    source = detections.frame(t)
    target = detections.frame(t + 1)
    n, m = len(source), len(target)
    if n == 0 or m == 0:
        return np.zeros((n, m)), np.zeros((n, m), dtype=bool), np.zeros((n, m))

    predicted_y = np.array([d.y + int(d.displ_y) for d in source])
    predicted_x = np.array([d.x + int(d.displ_x) for d in source])
    dy = predicted_y[:, None] - np.array([d.y for d in target])[None, :]
    dx = predicted_x[:, None] - np.array([d.x for d in target])[None, :]
    cost = dy * dy + dx * dx
    if score_func == 'linear':
        cost = np.sqrt(cost)

    allowed = cost <= max_score
    # a copy, as decimals: changing a weight must not change the cost, and a
    # decimal weight must not be cut to a whole number
    weight = cost.astype(float)
    if detections.has_prior_tracks:
        same_track = np.array([[a.prior_track is not None and a.prior_track == b.prior_track
                                for b in target] for a in source], dtype=bool)
        allowed = allowed | same_track
        weight = np.where(same_track, cost * (1 / max_score), weight)

    # Only available detections are linked: not deleted, and not added by
    # hand (an added detection only gets the links to start or end a track)
    usable_source = np.array([d.active and not d.added for d in source])
    usable_target = np.array([d.active and not d.added for d in target])
    allowed &= usable_source[:, None] & usable_target[None, :]

    # The user's edits
    for i in range(n):
        if (t, i) in problem.fixed_links:
            # W: only the fixed link, at weight 0, whatever its cost (none
            # if its target has been deleted since)
            allowed[i, :] = False
            target_frame, j = problem.fixed_links[(t, i)]
            if target_frame == t + 1 and detections.is_active((target_frame, j)):
                allowed[i, j] = True
                weight[i, j] = 0
        elif (t, i) in problem.no_outgoing:
            # X: the track ends here
            allowed[i, :] = False
    return cost, allowed, weight
