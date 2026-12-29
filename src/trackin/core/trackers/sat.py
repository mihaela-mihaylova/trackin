"""Globally optimal tracking as weighted MaxSAT.

Ported from ``2026-combinatorial-tracking/code_clean/scripts/sat_tracking.py``.
Every candidate link gets a boolean variable. Hard clauses allow each
detection at most one incoming and one outgoing link; each link is a soft
clause weighted by its gain. (The original also gives every detection a start
and an end variable, which only fill these constraints up to exactly one, so
they are left out.)

Links with the same source or the same target compete, directly or through
other links; all others can be chosen independently. The links therefore fall
into independent groups, and each group is solved on its own, which gives the
same optimum as one formula for the whole movie, many times faster. After an
edit only the groups whose links changed are solved again. Without gap closing
the groups are small (links between two frames among neighbouring cells), and
most are a single link that needs no solver. With ``max_gap`` > 0 the jumps
connect nearly everything into one group. Each group is therefore made smaller
before it is solved (see data_reduction.py). Movies where many links are about
equally good can still be slow; the min-cost tracker finds the same optimum in
seconds.

Fixed links get an extra weight larger than any possible total gain, so they
are always part of the solution whenever they can be satisfied together.
"""

from __future__ import annotations

import importlib.util

from ..detection import DetId
from .base import GlobalSolverTracker, LinkKey, WeightedLink
from .data_reduction import solve_in_parts


def max_sat_links(links: list[WeightedLink]) -> list[WeightedLink]:
    """The links, at most one into and one out of each detection, with the
    largest total gain, as found by the RC2 MaxSAT solver."""
    from pysat.card import CardEnc, EncType
    from pysat.examples.rc2 import RC2
    from pysat.formula import WCNF, IDPool

    vpool = IDPool()
    in_vars: dict[DetId, list[int]] = {}
    out_vars: dict[DetId, list[int]] = {}
    link_vars = []
    for link in links:
        a, b, _ = link
        var = vpool.id(("L", a, b))
        in_vars.setdefault(b, []).append(var)
        out_vars.setdefault(a, []).append(var)
        link_vars.append((var, link))

    wcnf = WCNF()
    for lits in (*in_vars.values(), *out_vars.values()):
        if len(lits) > 1:
            wcnf.extend(CardEnc.atmost(lits=lits, bound=1, vpool=vpool, encoding=EncType.pairwise).clauses)
    for var, (_, _, gain) in link_vars:
        wcnf.append([var], weight=gain)

    # adapt: treat the soft links out of (into) a detection as one choice;
    # minz: shrink cores. Plain RC2 can take minutes on a group of a hundred
    # links with many distinct gains that these options solve at once.
    with RC2(wcnf, adapt=True, minz=True) as rc2:
        model = rc2.compute()
    if model is None:
        raise RuntimeError("MaxSAT solver found no solution; the hard clauses are always satisfiable")
    true = {v for v in model if v > 0}
    return [link for var, link in link_vars if var in true]


# A side of a detection: (False, det) is its outgoing side, (True, det) its
# incoming side. Two links are in the same group when a chain of links joins
# them through shared sides.
Side = tuple[bool, DetId]


class SatTracker(GlobalSolverTracker):
    name = "sat"
    label = "MaxSAT (global optimum)"

    @classmethod
    def availability(cls) -> str | None:
        if importlib.util.find_spec("pysat") is None:
            return "requires python-sat (pip install trackin[sat])"
        return None

    def _solver_reset(self) -> None:
        self._out: dict[DetId, dict[DetId, float]] = {}
        self._in: dict[DetId, dict[DetId, float]] = {}
        self._chosen: dict[DetId, DetId] = {}
        # sides whose group has to be solved again
        self._touched: dict[Side, None] = {}

    def _solver_apply(self, changes: dict[LinkKey, float | None], optimal: bool) -> None:
        for (a, b), weight in changes.items():
            if weight is None:
                for index, u, v in ((self._out, a, b), (self._in, b, a)):
                    index[u].pop(v, None)
                    if not index[u]:
                        del index[u]
                if self._chosen.get(a) == b:
                    del self._chosen[a]
            else:
                self._out.setdefault(a, {})[b] = weight
                self._in.setdefault(b, {})[a] = weight
            if not optimal:
                self._touched[(False, a)] = None
                self._touched[(True, b)] = None

    def _solver_optimise(self) -> dict[DetId, DetId]:
        seen: set[Side] = set()
        for side in self._touched:
            if side in seen:
                continue
            sources = self._group_sources(side, seen)
            links = [(a, b, w) for a in sources for b, w in self._out.get(a, {}).items()]
            for a in sources:
                self._chosen.pop(a, None)
            if len(links) > 1:
                links = solve_in_parts(links, max_sat_links)
            # (a group of one link has nothing to decide: its gain is positive)
            self._chosen.update((a, b) for a, b, _ in links)
        self._touched = {}
        return self._chosen

    def _group_sources(self, start: Side, seen: set[Side]) -> list[DetId]:
        """The sources of the group of links that ``start`` belongs to."""
        sources = []
        stack = [start]
        seen.add(start)
        while stack:
            is_in, det = stack.pop()
            if is_in:
                neighbours = [(False, a) for a in self._in.get(det, ())]
            else:
                sources.append(det)
                neighbours = [(True, b) for b in self._out.get(det, ())]
            for side in neighbours:
                if side not in seen:
                    seen.add(side)
                    stack.append(side)
        return sources
