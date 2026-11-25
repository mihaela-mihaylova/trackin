"""Tracking on real data gives the recorded results: the first proposed
track, the number of links between detections, and all tracks when the
whole movie is tracked. The results are recorded in data/reference/ by
running this file:

    python -m trackin._tests.test_tracking_real_data

Two datasets of cell positions are used: test.csv (columns frame, cell, x,
y, ...) and onechannel.csv.gz (columns cell, t, tframe, x, y, ...). Neither
has displacement columns, so displacements are 0, and positions are cut to
whole numbers, as when a detections file is loaded. The "cell" column says
which cell each detection belongs to; it is used as track_no for the
already-tracked version of each dataset."""

import json
from pathlib import Path

import pandas as pd
import pytest

from trackin._tests.reference_data import REFERENCE_DIR
from trackin.core.io import check_and_add_displ_cols
from trackin.core.session import Session
from trackin.core.tracking import generate_graph, generate_track, generate_tracks

DATA_DIR = Path(__file__).parent / "data"

# name: (file, max_score, score_func, tracked)
CASES = {
    "test_csv": ("test.csv", 900, "squared", False),
    "test_csv_linear": ("test.csv", 30, "linear", False),
    "test_csv_tracked": ("test.csv", 900, "squared", True),
    "onechannel": ("onechannel.csv.gz", 1600, "squared", False),
    "onechannel_linear": ("onechannel.csv.gz", 40, "linear", False),
    "onechannel_tracked": ("onechannel.csv.gz", 1600, "squared", True),
}


def load_detections(file_name, tracked):
    """The detections of a dataset, frame by frame, as a session has them."""
    df = pd.read_csv(DATA_DIR / file_name).rename(columns={"frame": "tframe"})
    columns = ["tframe", "y", "x"] + (["cell"] if tracked else [])
    df = df[columns].rename(columns={"cell": "track_no"}).astype(int)
    return Session.from_dataframe(check_and_add_displ_cols(df)).detections


def tracking_results(name):
    """The first proposed track (the detection's index in each frame, or
    -1), the number of links between detections, and the track number of
    each detection when the whole movie is tracked."""
    file_name, max_score, score_func, tracked = CASES[name]
    detections = load_detections(file_name, tracked)
    graph = generate_graph(detections, max_score, score_func, tracked)
    first = [-1] * len(detections)
    for node in generate_track(graph):
        if graph.nodes[node]["type"] == "D":
            first[graph.nodes[node]["time_point"]] = graph.nodes[node]["idx"]
    links = sum(1 for u, v in graph.edges()
                if graph.nodes[u]["type"] == "D" and graph.nodes[v]["type"] == "D")
    # last, as it takes the tracks out of the graph
    tracks = generate_tracks(graph, detections)
    return {"first_proposal": first, "links": links, "tracks": tracks}


@pytest.mark.parametrize("name", CASES)
def test_tracking_real_data_gives_the_recorded_results(name):
    """On real data (normal, linear score, and already tracked), the first
    proposed track, the number of links and all tracks of the whole movie
    are exactly as recorded."""
    recorded = json.loads((REFERENCE_DIR / f"real_data_{name}.json").read_text())
    assert tracking_results(name) == recorded


def record():
    """Write the current results of every case to data/reference/."""
    for name in CASES:
        result = tracking_results(name)
        (REFERENCE_DIR / f"real_data_{name}.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    record()
