"""Which links between detections are allowed, and what they cost: the rule
the tracking graph is built from (see tracking.generate_graph)."""

import numpy as np


def link_matrices(detections, t, max_score, score_func, tracked):
    """The links from the detections in frame `t` to those in frame t+1
    (`detections` is a Detections).

    Returns three tables (numpy arrays) `(cost, allowed, weight)`, each with
    one row per detection in frame t and one column per detection in frame
    t+1, so e.g. allowed[i, j] is about the link from detection i in frame t
    to detection j in frame t+1:

    - cost: how far detection j is from where detection i is predicted to
      be in frame t+1 (its position plus its displacement): dy² + dx² for
      score_func 'squared', and the square root of that for 'linear'.
    - allowed: whether the link may be made: cost <= max_score. For a file
      with tracks from an earlier run (`tracked`), two detections of the
      same earlier track are always linked, whatever their cost.
    - weight: what the link costs in the tracking graph: the cost, and
      cost / max_score for two detections of the same earlier track."""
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
    weight = cost
    if tracked:
        same_track = np.array([[a.prior_track is not None and a.prior_track == b.prior_track
                                for b in target] for a in source], dtype=bool)
        allowed = allowed | same_track
        weight = np.where(same_track, cost * (1 / max_score), cost)
    return cost, allowed, weight
