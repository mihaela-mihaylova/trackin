"""What every tracker has in common. A tracker is made for one
TrackingProblem, with the tracking settings (LinkingParams); it hears of
every change to the problem, and proposes tracks for it."""

import dataclasses

from ..scoring import LinkingParams, candidate_links


class Tracker:
    """The base of all trackers. A tracker builds on it and sets `name`
    (how it is chosen, e.g. "viterbi") and `label` (how it is shown in the
    widget)."""

    name = ""
    label = ""

    def __init__(self, problem, params=None, **kwargs):
        """A tracker for `problem` with the tracking settings `params` (by
        default LinkingParams()). Single settings can also be given by name,
        e.g. max_gap=1: on their own they make the settings, and with
        `params` they replace those fields of it."""
        if params is None:
            params = LinkingParams(**kwargs)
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
                dets = [(t, i) for t, i in enumerate(track) if i >= 0]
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
