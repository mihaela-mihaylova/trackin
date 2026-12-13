import copy

import pytest

from trackin.core.detection import Detection, Detections
from trackin.core.problem import TrackingProblem
from trackin.core.session import Session


def three_frames():
    """A problem with two detections in each of three frames."""
    return TrackingProblem(Detections([[Detection(0, 0), Detection(50, 50)],
                                       [Detection(1, 1), Detection(51, 51)],
                                       [Detection(2, 2), Detection(52, 52)]]))


def test_fix_links_records_each_link_by_its_source():
    """A fixed link is recorded as source -> target; fixing a new link
    out of the same source replaces the old one."""
    problem = three_frames()
    problem.fix_links([((0, 0), (1, 0)), ((1, 0), (2, 0))])
    problem.fix_links([((0, 0), (1, 1))])
    assert problem.fixed_links == {(0, 0): (1, 1), (1, 0): (2, 0)}


def test_a_new_fixed_link_into_a_target_drops_the_old_one():
    """W into a detection that already has a fixed link from another one:
    the old link is dropped and its source is reported as freed. A source
    dropped and fixed again by the same W is not freed."""
    problem = three_frames()
    messages = []
    problem.subscribe(messages.append)
    problem.fix_links([((1, 0), (2, 0))])
    problem.fix_links([((1, 1), (2, 0))])
    assert problem.fixed_links == {(1, 1): (2, 0)}
    assert messages[-1].freed == ((1, 0),)
    # (1, 1) is dropped by the first link, then fixed again by the second
    problem.fix_links([((0, 0), (2, 0)), ((1, 1), (2, 1))])
    assert problem.fixed_links == {(0, 0): (2, 0), (1, 1): (2, 1)}
    assert messages[-1].freed == ()


def test_fix_links_refuses_removed_detections_and_links_back_in_time():
    """A link can only be fixed between available detections, and only
    forward in time."""
    problem = three_frames()
    problem.remove_detections([(1, 0)])
    with pytest.raises(ValueError):
        problem.fix_links([((0, 0), (1, 0))])
    with pytest.raises(ValueError):
        problem.fix_links([((1, 1), (0, 0))])
    assert problem.fixed_links == {}


def test_forbid_outgoing_ends_the_track_and_drops_its_fixed_link():
    """X: no link may leave the detection any more, so its fixed link
    is dropped; fixed links into it stay."""
    problem = three_frames()
    problem.fix_links([((0, 0), (1, 0)), ((1, 0), (2, 0))])
    problem.forbid_outgoing((1, 0))
    assert problem.no_outgoing == {(1, 0)}
    assert problem.fixed_links == {(0, 0): (1, 0)}


def test_remove_detections_drops_their_own_edits():
    """A removed detection is no longer available, and its own fixed link
    and X mark are dropped; so is a fixed link into it, whose source is
    then freed (it gets its normal links again)."""
    problem = three_frames()
    messages = []
    problem.subscribe(messages.append)
    problem.fix_links([((0, 0), (1, 0)), ((1, 0), (2, 0))])
    problem.forbid_outgoing((2, 1))
    problem.remove_detections([(1, 0), (2, 1)])
    assert problem.detections.is_active((1, 0)) is False
    assert problem.fixed_links == {}
    assert problem.no_outgoing == set()
    assert messages[-1].freed == ((0, 0),)


def test_add_detection_is_added_by_hand_with_no_value_in_extra_columns():
    """An added detection comes after the frame's others, is marked as
    added, and gets -1 in every extra column."""
    problem = TrackingProblem(Detections([[Detection(0, 0, extra=(7,))]], extra_columns=["label"]))
    assert problem.add_detection(0, 40, 40) == (0, 1)
    assert problem.detections[(0, 1)] == Detection(40, 40, extra=(-1,), added=True)


def test_session_records_w_x_and_d_in_its_problem():
    """W records the links it fixes, X records where the track ends (and
    the links before it), and D drops a deleted detection's edits."""
    session = Session(three_frames())
    session.tracker.propose_track()  # build any cached state before the edit

    session.save_segment([0, 0, 0], 2)                    # W at frame 2
    assert session.problem.fixed_links == {(0, 0): (1, 0), (1, 0): (2, 0)}

    session.delete_all_connections([1, 1, 1], 1)          # X at frame 1
    assert session.problem.no_outgoing == {(1, 1)}
    assert session.problem.fixed_links[(0, 1)] == (1, 1)

    session.delete_detection(1, 1)                        # D
    assert (1, 1) not in session.problem.no_outgoing


def test_a_copy_of_the_problem_changes_on_its_own():
    """Edits to a copy (W, X, D) leave the problem as it was, and the
    copy's listeners are its own."""
    problem = TrackingProblem(Detections([[Detection(0, 0), Detection(0, 50)],
                                          [Detection(0, 10)]]))
    problem.fix_links([((0, 0), (1, 0))])
    heard = []
    problem.subscribe(heard.append)
    copied = problem.copy()
    assert copied.fixed_links == problem.fixed_links
    copied.fix_links([((0, 1), (1, 0))])
    copied.forbid_outgoing((0, 0))
    copied.remove_detections([(1, 0)])
    assert problem.fixed_links == {(0, 0): (1, 0)}
    assert problem.no_outgoing == set()
    assert problem.detections.is_active((1, 0))
    assert heard == []


def test_deepcopy_of_the_problem_is_a_copy_without_listeners():
    """copy.deepcopy(problem) works like problem.copy(): an edit to the copy
    is not heard by the original's listeners, and the original is unchanged."""
    problem = TrackingProblem(Detections([[Detection(0, 0)], [Detection(0, 10)]]))
    heard = []
    problem.subscribe(heard.append)
    copied = copy.deepcopy(problem)
    copied.fix_links([((0, 0), (1, 0))])
    assert heard == []
    assert problem.fixed_links == {}
