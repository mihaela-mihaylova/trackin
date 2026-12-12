"""Tracking gives the recorded results: the first proposed track, the number
of links between detections, and all tracks when the whole movie is
tracked. Played on the made-up movie of the reference sessions and on two
real datasets (see reference_data.real_detections), each with the squared
and the linear score and as an already-tracked file. The results are
recorded in data/reference/ by running this file:

    python -m trackin._tests.test_tracking_results"""

import json

import pytest

from trackin._tests.reference_data import DETECTIONS, REFERENCE_DIR, TRACKED_DETECTIONS, real_detections
from trackin.core.detection import Detections
from trackin.core.io import check_and_add_displ_cols
from trackin.core.problem import TrackingProblem
from trackin.core.scoring import LinkingParams
from trackin.core.session import Session
from trackin.core.tracking import generate_graph, generate_track, generate_tracks

# name: (the detections table, max_score, score_func)
CASES = {
    "made_up": (lambda: DETECTIONS, 1600, "squared"),
    "made_up_linear": (lambda: DETECTIONS, 40, "linear"),
    "made_up_tracked": (lambda: TRACKED_DETECTIONS, 1600, "squared"),
    "test_csv": (lambda: real_detections("test.csv"), 900, "squared"),
    "test_csv_linear": (lambda: real_detections("test.csv"), 30, "linear"),
    "test_csv_tracked": (lambda: real_detections("test.csv", tracked=True), 900, "squared"),
    "onechannel": (lambda: real_detections("onechannel.csv.gz"), 1600, "squared"),
    "onechannel_linear": (lambda: real_detections("onechannel.csv.gz"), 40, "linear"),
    "onechannel_tracked": (lambda: real_detections("onechannel.csv.gz", tracked=True), 1600, "squared"),
}


def tracking_results(name):
    """The first proposed track (the detection's index in each frame, or
    -1), the number of links between detections, and the track number of
    each detection when the whole movie is tracked."""
    detections_table, max_score, score_func = CASES[name]
    session = Session.from_dataframe(check_and_add_displ_cols(detections_table().copy()))
    detections = session.detections
    graph = generate_graph(session.problem, LinkingParams.from_max_score(max_score, score_func))
    first = [-1] * detections.n_frames
    for node in generate_track(graph):
        if graph.nodes[node]["type"] == "D":
            first[graph.nodes[node]["time_point"]] = graph.nodes[node]["idx"]
    links = sum(1 for u, v in graph.edges()
                if graph.nodes[u]["type"] == "D" and graph.nodes[v]["type"] == "D")
    # last, as it takes the tracks out of the graph
    tracks = generate_tracks(graph, detections)
    return {"first_proposal": first, "links": links, "tracks": tracks}


@pytest.mark.parametrize("name", CASES)
def test_tracking_gives_the_recorded_results(name):
    """On the made-up movie and on real data (squared and linear score, and
    already tracked), the first proposed track, the number of links and
    all tracks of the whole movie are exactly as recorded."""
    recorded = json.loads((REFERENCE_DIR / f"tracking_results_{name}.json").read_text())
    assert tracking_results(name) == recorded


def test_session_tracks_with_the_tracker_settings():
    """The session's settings are what it tracks with: on test.csv, a
    max_score of 900 (30 px) proposes a different first track than 1600
    (40 px), the same one as building the graph with 900 directly."""
    def first_proposal(max_score):
        session = Session(TrackingProblem(Detections.from_dataframe(real_detections("test.csv"))),
                          LinkingParams.from_max_score(max_score))
        session.propose()
        return session.proposal

    recorded = json.loads((REFERENCE_DIR / "tracking_results_test_csv.json").read_text())
    assert first_proposal(900) == recorded["first_proposal"]
    assert first_proposal(1600) != recorded["first_proposal"]


def record():
    """Write the current results of every case to data/reference/."""
    for name in CASES:
        result = tracking_results(name)
        (REFERENCE_DIR / f"tracking_results_{name}.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    record()
