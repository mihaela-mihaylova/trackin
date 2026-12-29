"""Data reduction: make a global solver's problem smaller before it starts, by
taking the links that are clearly part of the best choice and splitting the
rest into independent groups.

A link A -> B is clearly part of a best choice when its gain is at least
A's best other outgoing link plus B's best other incoming link. Taking it
rules out at most those two, so no choice without it is better. After it is
taken, the other links out of A and into B are dropped, which can make more
links clear; this repeats until nothing changes.

The links left over often fall apart into many small groups. Links in
different groups never have the same source or the same target, so choosing
one does not rule out the other, and each group is solved on its own. The
result has the same total gain as solving all links at once. When two
choices have the same total gain, it may be the other one.
"""

from __future__ import annotations

from collections.abc import Callable

from ..detection import DetId
from .base import WeightedLink


def best_two(gains):
    """The largest and second largest of the gains (0 where there are none)."""
    first = second = 0.0
    for gain in gains:
        if gain > first:
            first, second = gain, first
        elif gain > second:
            second = gain
    return first, second


def best_other(gain, best):
    """The largest gain other than this one, from (largest, second largest)."""
    first, second = best
    return second if gain == first else first


def take_obvious_links(links: list[WeightedLink]) -> tuple[list[WeightedLink], list[WeightedLink]]:
    """The links that are clearly part of a best choice, and the links left
    over once those and the links they rule out are dropped."""
    out: dict[DetId, dict[DetId, float]] = {}
    into: dict[DetId, dict[DetId, float]] = {}
    for a, b, gain in links:
        out.setdefault(a, {})[b] = gain
        into.setdefault(b, {})[a] = gain

    taken = []
    changed = True
    while changed:
        changed = False
        best_out = {a: best_two(targets.values()) for a, targets in out.items()}
        best_in = {b: best_two(sources.values()) for b, sources in into.items()}
        for a in list(out):
            for b, gain in list(out.get(a, {}).items()):
                # the best values come from the start of this round; links
                # dropped since only make the other links worth less, so a
                # link that passes this check would also pass a fresh one
                if gain < best_other(gain, best_out[a]) + best_other(gain, best_in[b]):
                    continue
                taken.append((a, b, gain))
                for target in out.pop(a):
                    into[target].pop(a)
                    if not into[target]:
                        del into[target]
                for source in into.pop(b, {}):
                    out[source].pop(b)
                    if not out[source]:
                        del out[source]
                changed = True
                break  # a has no links left
    rest = [(a, b, gain) for a, targets in out.items() for b, gain in targets.items()]
    return taken, rest


def link_groups(links: list[WeightedLink]) -> list[list[WeightedLink]]:
    """The links split into groups: links with the same source or the same
    target are in one group, directly or through other links."""
    # a detection can be a source in one group and a target in another, so
    # the two are kept apart: (False, det) as a source, (True, det) as a target
    parent: dict = {}

    def root(side):
        parent.setdefault(side, side)
        while parent[side] != side:
            parent[side] = parent[parent[side]]
            side = parent[side]
        return side

    for a, b, _ in links:
        parent[root((False, a))] = root((True, b))
    groups: dict = {}
    for link in links:
        groups.setdefault(root((False, link[0])), []).append(link)
    return list(groups.values())


def solve_in_parts(
    links: list[WeightedLink],
    solve: Callable[[list[WeightedLink]], list[WeightedLink]],
) -> list[WeightedLink]:
    """The links, at most one into and one out of each detection, with the
    largest total gain: the obvious ones, and `solve`'s choice in each
    group of the rest (a group of one link is taken as it is)."""
    chosen, rest = take_obvious_links(links)
    for group in link_groups(rest):
        chosen.extend(solve(group) if len(group) > 1 else group)
    return chosen
