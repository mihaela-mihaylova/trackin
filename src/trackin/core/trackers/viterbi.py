"""Viterbi tracking: the best track is the shortest path from S to T in a
graph of the detections (see tracking.generate_graph). The tracker builds
the graph when asked, and keeps it up to date with the problem's messages."""

import dataclasses

from ..problem import DetectionAdded, DetectionsRemoved, LinksFixed, OutgoingForbidden
from ..scoring import LinkingParams
from ..tracking import add_node_with_dummy_edges, generate_graph, generate_track, remove_all_successors


def node_name(det):
    """The graph node of the detection (t, i): D_t_i."""
    t, i = det
    return f"D_{t}_{i}"


class ViterbiTracker:

    def __init__(self, problem, params=None, **kwargs):
        """A tracker for `problem` with the tracking settings `params` (by
        default LinkingParams()). Single settings can also be given by name,
        e.g. max_gap=1: on their own they make the settings, and with
        `params` they replace those fields of it."""
        self.problem = problem
        if params is None:
            params = LinkingParams(**kwargs)
        elif kwargs:
            params = dataclasses.replace(params, **kwargs)
        # the tracking settings: linking distance, frames skipped, score
        self.params = params
        # the graph; None until build_graph, which is done when first needed
        self.graph = None
        problem.subscribe(self.on_event)

    def close(self):
        """Stop hearing of the problem's changes, e.g. when a tracker with
        other settings takes over."""
        self.problem.unsubscribe(self.on_event)

    def build_graph(self):
        """Build the graph of the problem: its available detections, with
        links within the linking distance and the user's edits (links fixed
        with W, tracks ended with X)."""
        print(f'has_prior_tracks: {self.problem.detections.has_prior_tracks}')
        self.graph = generate_graph(self.problem, self.params.max_score, self.params.score_func,
                                    self.params.max_gap)

    def on_event(self, message):
        """Update the graph after a change to the problem. Before the graph
        is built there is nothing to update. With jumps over frames, which
        jumps are allowed depends on the detections around them, so the
        graph is built afresh when next needed instead."""
        if self.graph is None:
            return
        if self.params.max_gap > 0:
            self.graph = None
            return
        if isinstance(message, DetectionsRemoved):
            for det in message.dets:
                self.graph.remove_node(node_name(det))
        elif isinstance(message, LinksFixed):
            for a, b in message.links:
                n1, n2 = node_name(a), node_name(b)
                # Only remove D-D edges, not D-X edges
                nb = [(n1, ss) for ss in self.graph.successors(n1) if (self.graph.nodes[ss]["type"] in ["D"])]
                self.graph.remove_edges_from(nb)
                self.graph.add_edge(n1, n2, weight=0)
                print(f'Removing edges: {nb}.')
                print(f"Successor nodes of {n1}: {list(self.graph.successors(n1))}")
        elif isinstance(message, OutgoingForbidden):
            t, _ = message.det
            name = node_name(message.det)
            # Remove all edges coming out of the node, except for the one leading to an X-node
            remove_all_successors(self.graph, name, f'X_{t+1}')
            print(f'Removed all edges from {name}, apart from X_{t+1}.')
        elif isinstance(message, DetectionAdded):
            t, i = message.det
            d = self.problem.detections[message.det]
            add_node_with_dummy_edges(node=node_name(message.det), time_point=t, idx=i,
                                      y=d.y, x=d.x, displ_y=0, displ_x=0, G=self.graph,
                                      highest_frame_id=self.problem.detections.n_frames-1,
                                      max_score=self.params.max_score)
            print(f'Added node {node_name(message.det)}.')

    def propose_track(self):
        """The next track (the cheapest path): the detection's index in each
        frame, or -1. None when no track is left."""
        if self.graph is None:
            self.build_graph()
        path = generate_track(self.graph)
        if path is None:
            return None
        track = [-1] * self.problem.detections.n_frames
        for n in path:
            if self.graph.nodes[n]["type"] == "D":
                track[self.graph.nodes[n]["time_point"]] = self.graph.nodes[n]["idx"]
        return track

    def stats(self):
        """The numbers of the graph, as shown in the widget: its detections;
        its connections, the links to start and end a track included (the
        graph's start, end and per-frame helper nodes, and the links between
        them, are not counted); and how many of those connections jump over
        frames without a detection (gap_connections)."""
        if self.graph is None:
            self.build_graph()
        n_frames = self.problem.detections.n_frames
        gap_connections = sum(
            1 for u, v in self.graph.edges()
            if self.graph.nodes[u]["type"] == "D" and self.graph.nodes[v]["type"] == "D"
            and self.graph.nodes[v]["time_point"] - self.graph.nodes[u]["time_point"] > 1)
        return {
            "detections": self.graph.number_of_nodes() - 2 - 2 * (n_frames - 1),
            "connections": self.graph.number_of_edges() - 2 * (n_frames - 1),
            "gap_connections": gap_connections,
        }
