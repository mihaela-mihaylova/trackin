"""The reference sessions again, played on the tracking core alone: each
replay creates its own Session, as a program using trackin's core would,
without napari or the plugin's state. The results must be exactly
the recorded ones (data/reference/), like the plugin's reference tests.
Also sessions played on the core only: one of each edit, chosen by rules,
on the made-up movie and on real data."""

import json
import tempfile
from pathlib import Path

import pytest

from trackin.core.io import append_to_session_file, check_and_add_displ_cols, read_detections_csv, write_leftover_file
from trackin.core.scoring import LinkingParams
from trackin.core.session import Session
from trackin._tests.reference_data import DETECTIONS, N_FRAMES, REFERENCE_DIR, TRACKED_DETECTIONS, real_detections


def load(detections, folder, max_score=1600, score_func="squared"):
    """A session for the detections file, with its first proposal. The
    sessions were recorded when detections added by hand were never linked,
    hence link_added_detections=False."""
    csv_path = folder / "detections.csv"
    detections.to_csv(csv_path, index=False)
    session = Session.from_dataframe(
        check_and_add_displ_cols(read_detections_csv(csv_path)), n_frames=N_FRAMES,
        params=LinkingParams.from_max_score(max_score, score_func, link_added_detections=False))
    session.propose()
    return session


def save_accepted_track(session, folder):
    """Append the track just accepted to the session file, as a program
    using the core does after accepting."""
    append_to_session_file(folder / "session.csv", len(session.accepted), session.accepted[-1],
                           session.detections)


def save_leftover_file(session, folder):
    """Write the session's available detections to the leftover file, as a
    program using the core does after accepting or deleting a segment."""
    write_leftover_file(folder / "leftover.csv", session.detections)


def copy_of_proposal(session):
    """The track a user edits: a copy of the session's proposal."""
    return None if session.proposal is None else list(session.proposal)


def index_at(session, frame, y, x):
    """Which detection in `frame` is at (y, x)."""
    return next(i for i, d in enumerate(session.detections.frame(frame)) if (d.y, d.x) == (y, x))


def replay_edits(folder):
    """Every kind of edit on the made-up movie, noting the edited track
    after each action."""
    session = load(DETECTIONS, folder)
    track = copy_of_proposal(session)
    steps = []

    def note(action):
        counts = session.stats()
        steps.append({"action": action, "track": list(track or []),
                      "detections": counts["detections"], "connections": counts["connections"]})

    note("load")

    # W at frame 2
    session.save_segment(track, 2)
    track = copy_of_proposal(session)
    note("W at frame 2")

    # Left-click at frame 3: the noise detection instead of the proposed one
    track[3] = index_at(session, 3, 35, 85)
    note("click noise at frame 3")

    # D at frame 3: delete it, and get a new proposal
    session.delete_detection(3, track[3])
    session.propose()
    track = copy_of_proposal(session)
    note("D at frame 3")

    # Right-click at frame 2: delete cell C's detection there (no new proposal)
    session.delete_detection(2, index_at(session, 2, 80, 30))
    note("right-click C at frame 2")

    # Shift-click at frame 4: add a detection by hand
    session.add_detection(4, 40, 40)
    note("add at frame 4")

    # X at frame 2
    session.delete_all_connections(track, 2)
    note("X at frame 2")

    # Shift-Q
    session.accept_track(track)
    save_accepted_track(session, folder)
    save_leftover_file(session, folder)
    track = copy_of_proposal(session)
    note("accept")

    # Shift-Z at frame 3
    session.delete_segment(track, 3)
    save_leftover_file(session, folder)
    track = copy_of_proposal(session)
    note("Shift-Z at frame 3")

    # Shift-Q until nothing is left
    while track:
        session.accept_track(track)
        save_accepted_track(session, folder)
        save_leftover_file(session, folder)
        track = copy_of_proposal(session)
        note("accept")

    return steps


def replay_accept_all(folder, detections, **settings):
    """Load, then accept until nothing is left."""
    session = load(detections, folder, **settings)
    tracks = []
    while session.proposal:
        tracks.append(list(session.proposal))
        session.accept_track(session.proposal)
        save_accepted_track(session, folder)
        save_leftover_file(session, folder)
    return tracks


SESSIONS = {
    "edits": replay_edits,
    "accept_all": lambda folder: replay_accept_all(folder, DETECTIONS),
    "accept_all_linear": lambda folder: replay_accept_all(
        folder, DETECTIONS, max_score=40, score_func="linear"),
    "tracked_file": lambda folder: replay_accept_all(folder, TRACKED_DETECTIONS),
}


def available(session, t):
    """The indices of the available detections in frame t."""
    return [i for i, d in enumerate(session.detections.frame(t)) if d.active]


def replay_edits_by_rules(folder, detections, **settings):
    """One of each edit, each on a detection chosen by a rule from the data
    rather than by hand, so the same edits can be played on any movie; then
    accept until nothing is left. Notes the frame (and detection) each edit
    used, and the edited track and the counts after it."""
    session = load(detections, folder, **settings)
    n_frames = session.detections.n_frames
    track = copy_of_proposal(session)
    steps = []

    def note(action, **used):
        counts = session.stats()
        steps.append({"action": action, **used, "track": list(track or []),
                      "detections": counts["detections"], "connections": counts["connections"]})

    note("load")

    # Click: in the first frame after frame 0 where the track has a detection
    # and another one is available, choose the first other one. The plugin
    # then moves on to the next frame.
    current_frame = 0
    for t in range(1, n_frames):
        others = [i for i in available(session, t) if i != track[t]]
        if others and track[t] != -1:
            track[t] = others[0]
            note("click", frame=t, index=others[0])
            current_frame = t + 1
            break

    # W at the current frame
    session.save_segment(track, current_frame)
    track = copy_of_proposal(session)
    note("W", frame=current_frame)

    # D: the track's detection in the first frame from the middle of the
    # movie on where the track has one; a new track is proposed
    t = next(t for t in range(n_frames // 2, n_frames) if track[t] != -1)
    index = track[t]
    session.delete_detection(t, index)
    session.propose()
    save_leftover_file(session, folder)
    track = copy_of_proposal(session)
    note("D", frame=t, index=index)

    # Right-click: in the first frame with an available detection that is
    # not on the track, the last such detection (no new proposal)
    for t in range(n_frames):
        others = [i for i in available(session, t) if i != track[t]]
        if others:
            session.delete_detection(t, others[-1])
            save_leftover_file(session, folder)
            note("right-click", frame=t, index=others[-1])
            break

    # Shift-click: add a detection at (33, 44) in frame 1 (no new proposal)
    index = session.add_detection(1, 33, 44)
    save_leftover_file(session, folder)
    note("add", frame=1, index=index)

    # Shift-Q
    session.accept_track(track)
    save_accepted_track(session, folder)
    save_leftover_file(session, folder)
    track = copy_of_proposal(session)
    note("accept")

    # X at the first frame after frame 0 (and before the last frame) where
    # the new track has a detection, then Shift-Z at the same frame
    t = next((t for t in range(1, n_frames - 1) if track[t] != -1), None)
    if t is not None:
        session.delete_all_connections(track, t)
        note("X", frame=t)
        session.delete_segment(track, t)
        save_leftover_file(session, folder)
        track = copy_of_proposal(session)
        note("Shift-Z", frame=t)

    # Shift-Q until nothing is left
    while track:
        session.accept_track(track)
        save_accepted_track(session, folder)
        save_leftover_file(session, folder)
        track = copy_of_proposal(session)
        note("accept")

    return steps


# Sessions played on the core only, recorded by running this file:
#     python -m trackin._tests.test_core_reference_sessions
RULE_SESSIONS = {
    "edits_by_rules_made_up": lambda folder: replay_edits_by_rules(folder, DETECTIONS),
    "edits_by_rules_test_csv": lambda folder: replay_edits_by_rules(
        folder, real_detections("test.csv"), max_score=900),
}


def read_lines(path):
    return path.read_text().splitlines() if path.is_file() else None


def session_results(replay, folder):
    """The steps a replay notes, and the session and leftover files it wrote."""
    return {
        "steps": replay(folder),
        "session_file": read_lines(folder / "session.csv"),
        "leftover_file": read_lines(folder / "leftover.csv"),
    }


@pytest.mark.parametrize("name", SESSIONS)
def test_core_session_gives_the_recorded_results(name, tmp_path):
    """Replays the session on the core alone and checks that the tracks,
    the counts and the session and leftover files are exactly as recorded."""
    recorded = json.loads((REFERENCE_DIR / f"{name}.json").read_text())
    assert session_results(SESSIONS[name], tmp_path) == recorded


@pytest.mark.parametrize("name", RULE_SESSIONS)
def test_edits_by_rules_give_the_recorded_results(name, tmp_path):
    """One of each edit (click, W, D, right-click, add, accept, X, Shift-Z),
    each on a detection chosen by a rule, then accepting until nothing is
    left, on the made-up movie and on test.csv: the detections each edit
    used, the tracks and counts after each step, and the session and
    leftover files are exactly as recorded."""
    recorded = json.loads((REFERENCE_DIR / f"{name}.json").read_text())
    assert session_results(RULE_SESSIONS[name], tmp_path) == recorded


def record():
    """Write the current results of the sessions played on the core only to
    data/reference/."""
    for name, replay in RULE_SESSIONS.items():
        with tempfile.TemporaryDirectory() as folder:
            result = session_results(replay, Path(folder))
        (REFERENCE_DIR / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    record()
