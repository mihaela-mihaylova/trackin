"""A tracking problem: the detections, plus the edits the user has made that
limit how they may be linked (links fixed with W, tracks ended with X). Every
change to the detections goes through it, so the edits stay up to date with
them. A detection is identified by its frame and index, (t, i)."""

from dataclasses import dataclass

from .detection import Detection
from .io import NO_VALUE

# The messages the problem sends after each change


@dataclass(frozen=True)
class DetectionAdded:
    """A detection was added by hand."""
    det: tuple


@dataclass(frozen=True)
class DetectionsRemoved:
    """Detections were deleted or used in an accepted track. `freed`: the
    available detections whose fixed link went into one of them; that link
    is dropped, so they have no fixed link any more."""
    dets: tuple
    freed: tuple = ()


@dataclass(frozen=True)
class LinksFixed:
    """Each (source, target) link is now the only link allowed out of its
    source, in this order. `freed`: the detections whose fixed link was
    dropped because a new link goes into the same target; they have no
    fixed link any more."""
    links: tuple
    freed: tuple = ()


@dataclass(frozen=True)
class OutgoingForbidden:
    """No link may leave `det` any more (its track ends there)."""
    det: tuple


class TrackingProblem:

    def __init__(self, detections):
        self.detections = detections
        # W: source -> the only detection a link out of the source may go to
        self.fixed_links = {}
        # X: detections no link may leave (their track ends there)
        self.no_outgoing = set()
        # called with each message, e.g. the tracker updating its graph
        self._listeners = []

    def copy(self):
        """A copy of the problem, to be changed without changing this one:
        its own detections, fixed links and ended tracks, and no listeners."""
        new = TrackingProblem(self.detections.copy())
        new.fixed_links = dict(self.fixed_links)
        new.no_outgoing = set(self.no_outgoing)
        return new

    def __deepcopy__(self, memo):
        """copy.deepcopy(problem) gives the same as problem.copy(), so the
        copy never has the original's listeners."""
        return self.copy()

    def subscribe(self, listener):
        """Call `listener` with every message the problem sends."""
        self._listeners.append(listener)

    def unsubscribe(self, listener):
        """Stop calling `listener` with the problem's messages."""
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _send(self, message):
        for listener in self._listeners:
            listener(message)

    def add_detection(self, t, y, x):
        """Add a detection by hand at (y, x) in frame t. It gets NO_VALUE in
        the extra columns, as it didn't come from the detections file.
        Returns its (t, i)."""
        extra = (NO_VALUE,) * len(self.detections.extra_columns)
        det = self.detections._append(t, Detection(y, x, extra=extra, added=True))
        self._send(DetectionAdded(det))
        return det

    def remove_detections(self, dets):
        """Mark the detections as no longer available (deleted, or used in an
        accepted track), and drop the edits made on them: their fixed link
        and their ended track. A fixed link into one of them is dropped too,
        so its source gets its normal links again."""
        dets = tuple(dets)
        for det in dets:
            self.detections._deactivate(det)
            self.fixed_links.pop(det, None)
            self.no_outgoing.discard(det)
        removed = set(dets)
        freed = tuple(a for a, b in self.fixed_links.items() if b in removed)
        for a in freed:
            del self.fixed_links[a]
        if dets:
            self._send(DetectionsRemoved(dets, freed))

    def fix_links(self, links):
        """Fix each (source, target) link: it becomes the only link allowed
        out of its source, and the only fixed link into its target (an
        earlier fixed link into the same target is dropped). Both detections
        must be available, and the target must be in a later frame."""
        links = tuple(links)
        # the fixed link into each target, looked up by target: target -> source
        source_into = {b: a for a, b in self.fixed_links.items()}
        dropped = []
        for a, b in links:
            if not (self.detections.is_active(a) and self.detections.is_active(b)):
                raise ValueError(f"Cannot fix link {a} -> {b}: detection not available")
            if b[0] <= a[0]:
                raise ValueError(f"Cannot fix link {a} -> {b}: target is not in a later frame")
            # an earlier fixed link into b, from another detection, is dropped
            old_source = source_into.get(b)
            if old_source is not None and old_source != a:
                self.fixed_links.pop(old_source)
                dropped.append(old_source)
            # a's own earlier fixed link, if any, no longer goes into its target
            old_target = self.fixed_links.get(a)
            if old_target is not None:
                source_into.pop(old_target, None)
            self.fixed_links[a] = b
            source_into[b] = a
        # freed: dropped, and not fixed again by a later link of this W
        freed = tuple(d for d in dropped if d not in self.fixed_links)
        if links:
            self._send(LinksFixed(links, freed))

    def forbid_outgoing(self, det):
        """End the track at `det`: no link may leave it, so its fixed link,
        if any, is dropped."""
        if not self.detections.is_active(det):
            raise ValueError(f"Detection {det} is not available")
        self.no_outgoing.add(det)
        self.fixed_links.pop(det, None)
        self._send(OutgoingForbidden(det))
