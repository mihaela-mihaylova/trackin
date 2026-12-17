"""The min-cost flow tracker: the links with the largest total gain, chosen
for all tracks at once, solved by successive shortest paths.

Each detection is split into an `out` node, which has one unit of flow to
send, and an `in` node, which takes at most one unit. A unit either follows
a link out(a) -> in(b), at minus the link's gain, or goes straight to the
sink (a track ends at a); each `in` node passes its unit on to the sink.
The cheapest flow so picks at most one link out of and into each detection,
with the largest total gain: the links of the best tracks. (A network that
routes whole tracks from a source S to a target T, through detection arcs
of capacity 1, has the same best links.)

Each `out` node sends its unit in turn along a shortest path of the
residual network, found by Dijkstra's algorithm with node potentials
(which keep the reduced costs at least 0). The search stops at the sink,
and the direct arc to the sink bounds how far it can go, so it stays near
where it started.

The network is kept between edits. A link that changes may break the
reduced-cost condition only around its source and target; the sources
concerned take back their unit, and only they are routed again."""

import heapq

from ..scoring import REL_TOL
from .base import GlobalSolverTracker

INF = float("inf")
# the node every unit of flow ends in
SINK = 0


class FlowNetwork:
    """The residual network of the min-cost flow, whose links can be added,
    changed and removed between solves.

    Node 0 is the sink; a source detection a has a node out(a), a target b
    a node in(b). The reverse of arc e is arc e ^ 1. Between calls, every
    arc with residual capacity has a reduced cost
    cost + pot[tail] - pot[head] of at least -tol, and every source has
    sent its unit, unless it is `pending`: waiting for augment(). A pending
    source has no residual arc coming in, so raising its potential never
    breaks that condition."""

    def __init__(self, tol=0.0):
        self.tol = tol
        # the arcs: where each goes, its capacity left, and its cost
        self.head = []
        self.cap = []
        self.cost = []
        # the nodes: their arcs, potential, detection, whether an out node,
        # and their arc to the sink
        self.arcs_of = [[]]
        self.pot = [0.0]
        self.det = [None]
        self.is_out = [False]
        self.sink_arc = [-1]
        self.out_node = {}
        self.in_node = {}
        # the arc of each link, {(source, target): arc}
        self.link_arc = {}
        # the links the units take, {source: target}
        self.succ = {}
        # the out nodes waiting to send their unit (a dict, to keep their order)
        self.pending = {}

    # -- changes

    def update(self, changes):
        """Set the gain of each changed link, or remove it (None)."""
        removed = [key for key, gain in changes.items() if gain is None]
        # links without flow first, so that freeing a target does not
        # release sources over links that are about to go
        removed.sort(key=lambda key: key in self.link_arc and not self.cap[self.link_arc[key]])
        for a, b in removed:
            self.remove_link(a, b)
        for (a, b), gain in changes.items():
            if gain is not None:
                self.set_link(a, b, gain)

    def set_link(self, a, b, gain):
        """Add the link a -> b, or change its gain."""
        e = self.link_arc.get((a, b))
        if e is None:
            u = self.out_node.get(a)
            if u is None:
                u = self.out_node[a] = self._node(a, is_out=True)
                self.pending[u] = None
            v = self.in_node.get(b)
            if v is None:
                v = self.in_node[b] = self._node(b, is_out=False)
            e = self.link_arc[(a, b)] = self._arc(u, v, -gain)
        else:
            self.cost[e], self.cost[e ^ 1] = -gain, gain
        # if a's unit takes this link, its reverse is the residual arc
        residual = e if self.cap[e] else e ^ 1
        if self._reduced(residual) < -self.tol:
            self._restore(sources=[self.head[e ^ 1]], targets=[])

    def remove_link(self, a, b):
        """Remove the link a -> b; if a's unit took it, a sends it again."""
        e = self.link_arc.pop((a, b), None)
        if e is None:
            return
        carried = not self.cap[e]
        self.cap[e] = self.cap[e ^ 1] = 0
        if carried:
            u, v = self.head[e ^ 1], self.head[e]
            del self.succ[a]
            self._set_flow(self.sink_arc[v], 0)
            self.pending[u] = None
            self._restore(sources=[], targets=[v])

    def _restore(self, sources, targets):
        """Restore the reduced-cost condition: each source in `sources` takes
        back its unit and raises its potential over all its arcs; each target
        in `targets`, which lost its unit, raises its potential to the
        sink's, which may in turn release sources linking to it."""
        while sources or targets:
            if targets:
                v = targets.pop()
                self.pot[v] = max(self.pot[v], self.pot[SINK])
                to_sink = self.sink_arc[v]
                for r in self.arcs_of[v]:
                    e = r ^ 1  # a link into v, unless r is v's arc to the sink
                    if r != to_sink and self.cap[e] and self._reduced(e) < -self.tol:
                        sources.append(self.head[r])
                continue
            u = sources.pop()
            if u not in self.pending:
                b = self.succ.pop(self.det[u], None)
                if b is None:  # the unit went straight to the sink
                    self._set_flow(self.sink_arc[u], 0)
                else:
                    self._set_flow(self.link_arc[(self.det[u], b)], 0)
                    v = self.in_node[b]
                    self._set_flow(self.sink_arc[v], 0)
                    targets.append(v)
                self.pending[u] = None
            pot = self.pot[u]
            for e in self.arcs_of[u]:
                if self.cap[e]:
                    pot = max(pot, self.pot[self.head[e]] - self.cost[e])
            self.pot[u] = pot

    # -- solving

    def augment(self):
        """Send the unit of every pending source along a shortest path."""
        n = len(self.pot)
        dist = [INF] * n
        pred = [-1] * n
        head, cap, cost, pot, arcs_of = self.head, self.cap, self.cost, self.pot, self.arcs_of
        for source in list(self.pending):
            dist[source] = 0.0
            heap = [(0.0, source)]
            reached = [source]
            settled = []
            while heap:
                d, u = heapq.heappop(heap)
                if d > dist[u]:
                    continue
                settled.append(u)
                if u == SINK:
                    break
                base = d + pot[u]
                for e in arcs_of[u]:
                    if cap[e]:
                        v = head[e]
                        nd = base + cost[e] - pot[v]
                        if nd < dist[v]:
                            if dist[v] == INF:
                                reached.append(v)
                            dist[v] = nd
                            pred[v] = e
                            heapq.heappush(heap, (nd, v))

            # Only settled nodes change potential; shifting every potential
            # by dist[sink] leaves the others as they are.
            d_sink = dist[SINK]
            for v in settled:
                pot[v] += dist[v] - d_sink
            v = SINK
            while v != source:
                e = pred[v]
                cap[e] -= 1
                cap[e ^ 1] += 1
                u = head[e ^ 1]
                if self.is_out[u]:  # the unit at u now takes arc e
                    if v == SINK:
                        self.succ.pop(self.det[u], None)
                    else:
                        self.succ[self.det[u]] = self.det[v]
                v = u
            for v in reached:
                dist[v] = INF
                pred[v] = -1
            del self.pending[source]

    def check(self):
        """Assert the reduced-cost condition, and that `succ` matches the
        flow (for tests)."""
        assert not self.pending, "sources still waiting for augment()"
        for e in range(len(self.head)):
            if self.cap[e]:
                tail, v = self.head[e ^ 1], self.head[e]
                slack = self.tol + 1e-9 * (1 + abs(self.cost[e]) + abs(self.pot[tail]) + abs(self.pot[v]))
                assert self._reduced(e) >= -slack, f"arc {tail}->{v} has reduced cost {self._reduced(e)}"
        for (a, b), e in self.link_arc.items():
            assert (not self.cap[e]) == (self.succ.get(a) == b), f"flow on {a}->{b} does not match succ"

    # -- helpers

    def _node(self, det, is_out):
        u = len(self.pot)
        self.arcs_of.append([])
        # the arc to the sink starts with reduced cost 0
        self.pot.append(self.pot[SINK])
        self.det.append(det)
        self.is_out.append(is_out)
        self.sink_arc.append(self._arc(u, SINK, 0.0))
        return u

    def _arc(self, u, v, cost):
        e = len(self.head)
        self.arcs_of[u].append(e)
        self.arcs_of[v].append(e + 1)
        self.head.extend((v, u))
        self.cap.extend((1, 0))
        self.cost.extend((cost, -cost))
        return e

    def _set_flow(self, e, flow):
        self.cap[e], self.cap[e ^ 1] = 1 - flow, flow

    def _reduced(self, e):
        return self.cost[e] + self.pot[self.head[e ^ 1]] - self.pot[self.head[e]]


def min_cost_links(links):
    """Of the links (source, target, gain), the ones with the largest total
    gain, at most one into and one out of each detection (all gains must be
    positive)."""
    network = FlowNetwork(tol=1e-12 * max((gain for _, _, gain in links), default=0.0))
    for a, b, gain in links:
        network.set_link(a, b, gain)
    network.augment()
    return [link for link in links if network.succ.get(link[0]) == link[1]]


class MinCostFlowTracker(GlobalSolverTracker):
    """Chooses the links of all tracks at once, with the largest total gain
    (min-cost flow); the network is updated after each edit, not built
    again."""

    name = "mincost"
    label = "Min-cost flow (global optimum)"

    def _solver_reset(self):
        self._network = FlowNetwork(tol=REL_TOL * self.params.max_score)

    def _solver_apply(self, changes, optimal):
        self._network.update(changes)
        if optimal:
            # only sources of removed detections take back their unit, and
            # nothing but the sink is left for them
            self._network.augment()

    def _solver_optimise(self):
        self._network.augment()
        return self._network.succ
