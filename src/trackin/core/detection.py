"""One detection, and all detections of a movie: the points that tracks are
built from."""

import copy
from dataclasses import dataclass

import pandas as pd

from .io import TRACKING_COLUMNS

DetId = tuple[int, int]
"""(frame, idx) of a detection."""


@dataclass
class Detection:
    """A detection in one frame, with named fields (d.y, d.x, ...)."""
    y: int
    x: int
    displ_y: int = 0
    displ_x: int = 0
    # track number from an earlier tracking run (the track_no column of an
    # already-tracked detections file); None if there is none
    prior_track: int | None = None
    # False once the detection is deleted or used in an accepted track;
    # its position is kept
    active: bool = True
    # the detection's values in the extra columns of the detections file
    # (e.g. label, area), in the order of Detections.extra_columns
    extra: tuple = ()
    # True for a detection added by hand rather than loaded from the file
    added: bool = False


class Detections:
    """All detections of a movie, frame by frame. A detection is identified
    by its frame and its index in that frame, (t, i). A deleted detection
    stays in its frame (inactive), so the indices never shift.

    Also holds what the detections file says about them: whether it has
    track numbers from an earlier run (has_prior_tracks), and its extra
    columns, which the tracking doesn't use (e.g. label, area), in their
    original order."""

    def __init__(self, frames=(), has_prior_tracks=False, extra_columns=()):
        """`frames`: the detections of each frame, as lists of Detection."""
        self._frames = [list(frame) for frame in frames]
        self.has_prior_tracks = has_prior_tracks
        self.extra_columns = list(extra_columns)

    @classmethod
    def from_dataframe(cls, df, n_frames=0):
        """The detections of a detections table: columns tframe, y, x,
        displ_y and displ_x, optionally track_no (tracks from an earlier
        run), and any extra columns, kept in each detection's `extra`.

        Frames are indexed by their frame number (tframe), so a frame without
        detections stays empty instead of shifting all later frames onto the
        wrong images. There are at least n_frames frames (the number of
        loaded images), so frames after the last detection exist too."""
        has_prior_tracks = 'track_no' in df.columns
        extra_columns = [c for c in df.columns if c not in TRACKING_COLUMNS]
        num_frames = max(n_frames, int(df['tframe'].max()) + 1 if len(df) else 0)
        frames = [[] for _ in range(num_frames)]
        # Read column by column rather than row by row, so each column keeps its
        # own type: a row mixes whole numbers with e.g. text or decimals in the
        # extra columns, and would otherwise turn all of them into one type
        values = [df[c].tolist() for c in ['y', 'x', 'displ_y', 'displ_x']]
        if has_prior_tracks:
            # an empty track_no means no earlier track
            values.append([None if pd.isna(n) else n for n in df['track_no'].tolist()])
        positions = zip(*values)
        extras = zip(*(df[c].tolist() for c in extra_columns)) if extra_columns else ([()] * len(df))
        for t, position, extra in zip(df['tframe'].tolist(), positions, extras):
            frames[int(t)].append(Detection(*position, extra=tuple(extra)))
        return cls(frames, has_prior_tracks, extra_columns)

    @property
    def n_frames(self):
        """The number of frames, empty ones included."""
        return len(self._frames)

    def frame(self, t):
        """The detections of frame t, deleted ones included, in index order."""
        return self._frames[t]

    def __getitem__(self, det):
        """The detection (t, i): detection i of frame t."""
        t, i = det
        return self._frames[t][i]

    def exists(self, det):
        """Whether there is a detection (t, i), deleted or not."""
        t, i = det
        return 0 <= t < len(self._frames) and 0 <= i < len(self._frames[t])

    def is_active(self, det):
        """Whether the detection (t, i) exists and is still available."""
        return self.exists(det) and self[det].active

    @property
    def n_active(self):
        """The number of detections still available."""
        return sum(d.active for frame in self._frames for d in frame)

    @property
    def n_total(self):
        """The number of detections, deleted and accepted ones included."""
        return sum(len(frame) for frame in self._frames)

    def active_ids(self, t=None):
        """The available detections as (t, i): those of frame t, or of all
        frames if t is None, in frame and index order."""
        frames = range(self.n_frames) if t is None else [t]
        return [(f, i) for f in frames
                for i, d in enumerate(self._frames[f]) if d.active]

    def copy(self):
        """A copy of all detections, to be changed without changing these."""
        return copy.deepcopy(self)

    # Changing the detections: only through TrackingProblem (core/problem.py),
    # which also keeps the user's edits up to date with them.

    def _append(self, t, detection):
        """Add `detection` to frame t, after all detections the frame has had
        (deleted ones included). Returns its (t, i)."""
        self._frames[t].append(detection)
        return (t, len(self._frames[t]) - 1)

    def _deactivate(self, det):
        """Mark the detection (t, i) as no longer available: deleted, or used
        in an accepted track. Its position is kept."""
        if not self.is_active(det):
            raise ValueError(f"Detection {det} does not exist or was already removed")
        self[det].active = False
