import pandas as pd
import pytest

from trackin.core.detection import Detection, Detections


def two_frames():
    """Frame 0 with two detections, frame 1 with one."""
    return Detections([[Detection(10, 20), Detection(30, 40)], [Detection(50, 60)]])


def test_detections_are_found_by_frame_and_index():
    """A detection is found by its frame and its index in that frame, (t, i);
    frame(t) gives all detections of frame t in index order."""
    detections = two_frames()
    assert detections.n_frames == 2
    assert detections[(0, 1)] == Detection(30, 40)
    assert detections[(1, 0)] == Detection(50, 60)
    assert detections.frame(0) == [Detection(10, 20), Detection(30, 40)]


def test_deactivate_keeps_the_detection_in_its_place():
    """A deactivated (deleted or accepted) detection keeps its position and
    its place in the frame, so the indices of the others don't shift; it is
    no longer active and no longer counted as available."""
    detections = two_frames()
    detections._deactivate((0, 0))
    assert detections[(0, 0)] == Detection(10, 20, active=False)
    assert detections[(0, 1)] == Detection(30, 40)
    assert detections.is_active((0, 0)) is False
    assert detections.is_active((0, 1)) is True
    assert detections.n_active == 2


def test_active_ids_lists_the_available_detections():
    """active_ids() gives the available detections of all frames as (t, i),
    active_ids(t) those of frame t; a deactivated one is left out."""
    detections = two_frames()
    detections._deactivate((0, 0))
    assert detections.active_ids() == [(0, 1), (1, 0)]
    assert detections.active_ids(0) == [(0, 1)]
    assert detections.active_ids(1) == [(1, 0)]


def test_append_puts_the_detection_after_all_the_frame_has_had():
    """An added detection gets the next index in its frame, after the
    deleted ones too, and _append returns its (t, i)."""
    detections = two_frames()
    detections._deactivate((0, 1))
    assert detections._append(0, Detection(70, 80, added=True)) == (0, 2)
    assert detections[(0, 2)] == Detection(70, 80, added=True)
    assert detections.n_active == 3


def test_deactivate_refuses_a_detection_that_is_already_removed():
    """Deactivating a detection that was already removed, or doesn't
    exist, is an error rather than going unnoticed."""
    detections = two_frames()
    detections._deactivate((0, 0))
    with pytest.raises(ValueError):
        detections._deactivate((0, 0))
    with pytest.raises(ValueError):
        detections._deactivate((5, 0))


def test_is_active_is_false_for_a_detection_that_does_not_exist():
    """is_active says no, rather than failing, for a frame or an index that
    doesn't exist."""
    detections = two_frames()
    assert detections.is_active((1, 1)) is False
    assert detections.is_active((5, 0)) is False
    assert detections.is_active((-1, 0)) is False


def test_from_dataframe_reads_the_detections_table():
    """from_dataframe puts each row in the frame of its tframe, keeps an
    empty frame empty, has at least n_frames frames, notes the track_no
    column as tracks from an earlier run, and keeps the other columns as
    extra columns."""
    df = pd.DataFrame({"tframe": [0, 2, 2], "y": [10, 20, 21], "x": [11, 22, 23],
                       "displ_y": [1, 0, 0], "displ_x": [2, 0, 0], "track_no": [5, 5, 6],
                       "label": ["a", "b", "c"]})
    detections = Detections.from_dataframe(df, n_frames=4)
    assert detections.n_frames == 4
    assert detections.frame(0) == [Detection(10, 11, 1, 2, prior_track=5, extra=("a",))]
    assert detections.frame(1) == []
    assert detections.frame(2) == [Detection(20, 22, prior_track=5, extra=("b",)),
                                   Detection(21, 23, prior_track=6, extra=("c",))]
    assert detections.frame(3) == []
    assert detections.has_prior_tracks is True
    assert detections.extra_columns == ["label"]


def test_new_detections_are_empty():
    """Detections made without frames have no frames, no tracks from an
    earlier run and no extra columns: the state before a file is loaded."""
    detections = Detections()
    assert detections.n_frames == 0
    assert detections.n_active == 0
    assert detections.has_prior_tracks is False
    assert detections.extra_columns == []


def test_a_copy_of_the_detections_changes_on_its_own():
    """Deleting or adding a detection in a copy leaves the detections it
    was copied from as they were."""
    detections = Detections([[Detection(0, 0), Detection(0, 50)], [Detection(0, 10)]])
    copied = detections.copy()
    copied._deactivate((0, 0))
    copied._append(1, Detection(5, 5))
    assert detections.is_active((0, 0))
    assert len(detections.frame(1)) == 1
    assert copied.n_active == 3
