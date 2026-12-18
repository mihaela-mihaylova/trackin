"""Everything one Trackin widget keeps between clicks: the tracking
session it shows, what the screen shows, and the files it writes for it."""

from .core.session import Session


class PluginState:
    def __init__(self):
        self.images = []            # the loaded images (with a white border), in frame order
        self.image_files = []       # their file names, in the same order
        self.images_loaded = False  # a folder of images has been loaded
        self.images_folder = ''     # its path
        # napari's camera has no zoom limits, so scrolling could zoom out until
        # the view is a blank speck. These are set from each image folder's
        # fit-to-view zoom when it is loaded.
        self.min_zoom = 0.05
        self.max_zoom = 100.0
        self.session = Session()    # the tracking: data and actions
        self.current_frame = 0      # the frame shown
        self.track = []             # the track being edited: a copy of the session's proposal, with the user's clicks
        self.point_indices = []     # which detection of the frame shown each drawn point is, in the layer's order
        self.n_detections_shown = None        # the "Detections" number shown
        self.n_connections_shown = None        # the "Connections" number shown
        # set for a moment after Shift-click adds a point, so the same click
        # doesn't also put the new point on the track
        self.new_point_added = False
        self.clear_files()

    @property
    def csv_loaded(self):
        """A detections file has been loaded: the session has its detections.
        Worked out rather than stored, so it can't still say yes after new
        images cleared the session."""
        return self.session.detections.n_frames > 0

    def clear_files(self):
        """No output files: the state before a detections file is loaded.
        The blank names make any stray write fail loudly (e.g.
        IsADirectoryError) rather than write into an earlier dataset's files."""
        self.output_folder = ''     # the detections file's folder, where all output files go
        self.session_file = ''      # the tracks accepted in this session
        self.leftover_file = ''     # the detections not yet used
        self.detections_file = ''   # the path of the loaded detections file
        self.track_file = ''        # the path of the loaded track file ('' until one is added)
        self.combined_file = ''     # a loaded track file's tracks plus this session's ('' until one is added)
        # the combined file's extra columns: the track file's, then the detections file's
        self.combined_extra_columns = []
        # the highest track number in the loaded track file; None until one is added
        self.max_prior_track_id = None

