"""A tracking session: the tracking problem of one dataset (its detections
and the user's edits), the tracker that proposes tracks for it, and the
actions that edit it (accept a track, save or delete a segment, delete or
add a detection). Uses neither napari nor Qt."""

import dataclasses

from .detection import Detections
from .problem import TrackingProblem
from .scoring import track_links
from .trackers.registry import create_tracker



class Session:
    """The actions don't show anything themselves: they return the messages
    for the user (e.g. 'No detections left.'), which the plugin shows.

    Each action tells the problem what the user did; the tracker hears of
    it from the problem, and is then asked for the next track."""

    def __init__(self, problem=None, params=None, tracker="viterbi", auto_resolve=True, **kwargs):
        # the detections, with the detections file's extra columns (written
        # back out after the standard columns in every output file), and the
        # links fixed with W and tracks ended with X
        self.problem = problem if problem is not None else TrackingProblem(Detections())
        # see the property auto_resolve
        self._auto_resolve = bool(auto_resolve)
        # proposes the tracks: the tracker called `tracker` (e.g. "viterbi",
        # see trackers/registry.py), with the tracking settings `params` (by
        # default LinkingParams(); single settings can also be given by
        # name, see Tracker); keeps up to date with the problem by itself
        self.tracker = self._create_tracker(tracker, params, **kwargs)
        # the proposed track: the detection's index in each frame, or -1
        self.proposal = []
        # the accepted tracks, in the order they were accepted: track number
        # k (in the session file) is accepted[k-1]. Each is the detection's
        # index in each frame, or -1; the detections themselves stay in self.detections
        # (inactive), with their positions and extra values.
        self.accepted = []

    @classmethod
    def from_dataframe(cls, df, n_frames=0, params=None, tracker="viterbi", **kwargs):
        """A session with the detections of a detections table, in at least
        n_frames frames (see Detections.from_dataframe), tracked by the
        tracker called `tracker` with the settings `params` (and single
        settings given by name)."""
        return cls(TrackingProblem(Detections.from_dataframe(df, n_frames)), params, tracker, **kwargs)

    def set_params(self, params=None, **kwargs):
        """Track with other settings from now on, keeping every edit made so
        far: a new tracker of the same kind (e.g. Viterbi), for the same
        problem, takes over and proposes the next track. The settings are
        `params`, or those in use if none are given, with single settings
        given by name replaced (e.g. max_gap=1). Settings equal to those in
        use change nothing, so the track being edited is kept. Returns the
        messages for the user, as propose_next."""
        if params is None:
            params = self.tracker.params
        if kwargs:
            params = dataclasses.replace(params, **kwargs)
        if params == self.tracker.params:
            return []
        return self.set_tracker(type(self.tracker), params)

    def set_tracker(self, tracker, params=None, **kwargs):
        """Track with another tracker from now on (its name, e.g. "mincost",
        or its class), keeping every edit made so far, and propose the next
        track. The settings are given as for a new session: `params`, or
        single settings by name; a setting that is not given has its default
        value, not the one in use. (To change settings and keep the others,
        see set_params.) If the new tracker cannot be made (e.g. a package it
        needs is missing), the error is raised and the old tracker stays.
        Returns the messages for the user, as propose_next."""
        new = self._create_tracker(tracker, params, **kwargs)
        self.tracker.close()
        self.tracker = new
        return self.propose_next()

    def _create_tracker(self, tracker, params, **kwargs):
        """A tracker for the session's problem, with its auto_resolve."""
        new = create_tracker(tracker, self.problem, params, **kwargs)
        if new.deferrable:
            new.auto_resolve = self._auto_resolve
        return new

    @property
    def auto_resolve(self):
        """Whether a global solver (min-cost, MaxSAT) solves again after
        every edit that needs it. When off, such edits only patch its
        tracks, which are then outdated until resolve(). Kept when the
        tracker is switched; Viterbi ignores it."""
        return self._auto_resolve

    @auto_resolve.setter
    def auto_resolve(self, value):
        self._auto_resolve = bool(value)
        if self.tracker.deferrable:
            self.tracker.auto_resolve = self._auto_resolve

    @property
    def solution_outdated(self):
        """Whether edits may have made the tracks not the best (only with
        auto_resolve off)."""
        return self.tracker.outdated

    def resolve(self):
        """Solve again if the tracks are outdated, and propose the next
        track. Returns the messages for the user, as propose_next."""
        self.tracker.resolve()
        return self.propose_next()

    @property
    def detections(self):
        """All detections of the session (those of its problem)."""
        return self.problem.detections

    def propose_next(self):
        """Propose the next track. Returns the messages for the user: a note
        when there is no track left."""
        self.proposal = self.tracker.propose_track()
        return ['No detections left.'] if self.proposal is None else []

    def accept_track(self, track):
        """Accept `track`: record it in `accepted`, and mark its detections
        as no longer available. Shift-Q. Writing it to the session file
        (see core/io.py) is up to the caller."""
        # Also catches track == [] (e.g. right after images are reloaded, before
        # a new CSV is loaded) -- not just None
        if not track:
            return ['No detections left.']
        self.accepted.append(list(track))
        # the points of the accepted track are no longer available
        self.problem.remove_detections([(i, p) for i, p in enumerate(track) if p >= 0])

        return ['Accepted track.'] + self.propose_next()

    def save_segment(self, track, upto):
        """Fix the links of `track` from frame 0 up to frame `upto`: each of its
        detections may then only continue to the next one in the track. W."""
        # e.g. right after images are reloaded, before a new CSV is loaded:
        # there is nothing to fix, and no track to propose
        if not track:
            return ['No detections left.']
        self.save_segment_without_update(track, upto)
        return self.propose_next()


    def save_segment_without_update(self, track, upto):
        """Like save_segment, but without proposing a new track."""
        s = track[0:upto+1]
        # the links between the segment's detections: each to the next one,
        # also across frames without a detection
        self.problem.fix_links(track_links(s))


    def delete_segment(self, track, upto):
        """Delete the detections of `track` from frame 0 up to frame `upto`. Shift-Z."""
        # No track: e.g. right after images are reloaded, before a new CSV is
        # loaded. There is nothing to delete then.
        if not track:
            return ['No detections left.']
        dets = [(i, p) for i, p in enumerate(track[0:upto+1]) if p >= 0]
        # the points of the deleted segment are no longer available
        self.problem.remove_detections(dets)
        print(f'Deleted segment: {[f"D_{i}_{p}" for i, p in dets]}')

        return self.propose_next()

    def delete_all_connections(self, track, t):
        """Allow no link out of `track`'s detection in frame `t` (apart from
        ending the track there), fix the segment before it, and end `track`
        after frame t. X."""
        # e.g. right after images are reloaded, before a new CSV is loaded
        if not track:
            return ['No detections left.']
        # no detection in this frame (a frame the track skips): nothing to end it at
        if track[t] < 0:
            return ['The track has no detection in this frame to end it at.']
        if t != self.detections.n_frames-1:
            self.problem.forbid_outgoing((t, track[t]))
            # assign -1 to all consecutive positions in the track, because all further edges become irrelevant
            for i in range(t+1,len(track)):
                 track[i] = -1
            self.save_segment_without_update(track, t)
        else:
            print('No obsolete edges to remove. This is the very last frame. No incorrect edges will be deleted between the nodes in segment up to that point.')
        return []

    def propose(self):
        """Propose the first track (the tracker prepares itself when first
        asked). Returns the messages for the user, as propose_next."""
        return self.propose_next()

    def stats(self):
        """The numbers shown in the widget ("Detections: …", "Connections:
        …"), as counted by the tracker."""
        return self.tracker.stats()


    def delete_detection(self, frame, index):
        """Delete detection `index` in `frame`: mark it as no longer
        available. Used by the D key and by right-click."""
        self.problem.remove_detections([(frame, index)])


    def add_detection(self, frame, y, x):
        """Add a detection by hand at (y, x) in `frame`. It gets NO_VALUE in
        the extra columns, as it didn't come from the detections file.
        Returns the new detection's index in the frame."""
        # numbered after all detections the frame has had, deleted ones
        # included, as those keep their place
        _, index = self.problem.add_detection(frame, y, x)
        return index
