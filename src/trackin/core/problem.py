"""A tracking problem: the detections, plus the edits the user has made that
limit how they may be linked (links fixed with W, tracks ended with X). Every
change to the detections goes through it, so the edits stay up to date with
them. A detection is identified by its frame and index, (t, i)."""

from .detection import Detection
from .io import NO_VALUE


class TrackingProblem:

    def __init__(self, detections):
        self.detections = detections
        # W: source -> the only detection a link out of the source may go to
        self.fixed_links = {}
        # X: detections no link may leave (their track ends there)
        self.no_outgoing = set()

    def add_detection(self, t, y, x):
        """Add a detection by hand at (y, x) in frame t. It gets NO_VALUE in
        the extra columns, as it didn't come from the detections file.
        Returns its (t, i)."""
        extra = (NO_VALUE,) * len(self.detections.extra_columns)
        return self.detections._append(t, Detection(y, x, extra=extra, added=True))

    def remove_detections(self, dets):
        """Mark the detections as no longer available (deleted, or used in an
        accepted track), and drop the edits made on them: their fixed link
        and their ended track."""
        for det in dets:
            self.detections._deactivate(det)
            self.fixed_links.pop(det, None)
            self.no_outgoing.discard(det)

    def fix_links(self, links):
        """Fix each (source, target) link: it becomes the only link allowed
        out of its source. Both detections must be available, and the
        target must be in a later frame."""
        for a, b in links:
            if not (self.detections.is_active(a) and self.detections.is_active(b)):
                raise ValueError(f"Cannot fix link {a} -> {b}: detection not available")
            if b[0] <= a[0]:
                raise ValueError(f"Cannot fix link {a} -> {b}: target is not in a later frame")
            self.fixed_links[a] = b

    def forbid_outgoing(self, det):
        """End the track at `det`: no link may leave it, so its fixed link,
        if any, is dropped."""
        if not self.detections.is_active(det):
            raise ValueError(f"Detection {det} is not available")
        self.no_outgoing.add(det)
        self.fixed_links.pop(det, None)
