from trackin.core.detection import Detection, Detections
from trackin.core.problem import TrackingProblem
from trackin.core.trackers.viterbi import ViterbiTracker


def make_tracker():
    """A tracker for one detection in frame 0 and two close to it in frame
    1 (10 and 20 px away), so frame 0's detection can link to both."""
    problem = TrackingProblem(Detections([[Detection(0, 0)],
                                          [Detection(0, 10), Detection(0, 20)]]))
    return problem, ViterbiTracker(problem)


def test_graph_is_built_when_first_needed():
    """The tracker has no graph until it is asked for a track; notes sent
    before that are ignored, and the graph is then built."""
    problem, tracker = make_tracker()
    problem.fix_links([((0, 0), (1, 1))])
    assert tracker.graph is None
    assert tracker.propose_track() is not None
    assert tracker.graph is not None


def test_removed_detections_leave_the_graph():
    """After 'detections removed', their nodes are gone."""
    problem, tracker = make_tracker()
    tracker.build_graph()
    problem.remove_detections([(1, 0)])
    assert "D_1_0" not in tracker.graph


def test_a_fixed_link_is_the_only_link_out_of_its_source():
    """After 'links fixed', the source's other links to detections are gone,
    and the fixed one costs 0."""
    problem, tracker = make_tracker()
    tracker.build_graph()
    problem.fix_links([((0, 0), (1, 1))])
    detection_successors = [n for n in tracker.graph.successors("D_0_0") if n.startswith("D_")]
    assert detection_successors == ["D_1_1"]
    assert tracker.graph.edges["D_0_0", "D_1_1"]["weight"] == 0


def test_a_forbidden_detection_keeps_only_its_end_link():
    """After 'nothing may leave', the detection has no links to detections
    left, only the one ending the track there."""
    problem, tracker = make_tracker()
    tracker.build_graph()
    problem.forbid_outgoing((0, 0))
    assert list(tracker.graph.successors("D_0_0")) == ["X_1"]


def test_an_added_detection_gets_its_start_and_end_links():
    """After 'detection added', it is in the graph with the links to start
    and end a track there, as a hand-added detection always had."""
    problem, tracker = make_tracker()
    tracker.build_graph()
    problem.add_detection(1, 30, 30)
    assert list(tracker.graph.predecessors("D_1_2")) == ["Y_0"]
    assert list(tracker.graph.successors("D_1_2")) == ["T"]


def test_no_track_is_proposed_when_all_detections_are_used():
    """When every detection is used, there is no track left."""
    problem, tracker = make_tracker()
    tracker.build_graph()
    problem.remove_detections([(0, 0), (1, 0), (1, 1)])
    assert tracker.propose_track() is None
