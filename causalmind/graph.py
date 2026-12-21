"""Causal graph utilities: d-separation, backdoor criterion, adjustment-set search.

The graph is the *assumed* causal structure supplied to the engine (by domain experts,
discovery, or an LLM that proposes edges for human review). Everything downstream is
conditional on it, and the report says so.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations


class CausalGraph:
    def __init__(self, edges):
        self._parents = defaultdict(set)
        self._children = defaultdict(set)
        self.nodes = set()
        for a, b in edges:
            self._children[a].add(b)
            self._parents[b].add(a)
            self.nodes.update((a, b))

    # --- basic relations
    def parents(self, n):
        return set(self._parents.get(n, ()))

    def children(self, n):
        return set(self._children.get(n, ()))

    def ancestors(self, n):
        seen, stack = set(), list(self.parents(n))
        while stack:
            x = stack.pop()
            if x not in seen:
                seen.add(x)
                stack.extend(self.parents(x))
        return seen

    def descendants(self, n):
        seen, stack = set(), list(self.children(n))
        while stack:
            x = stack.pop()
            if x not in seen:
                seen.add(x)
                stack.extend(self.children(x))
        return seen

    def edges(self):
        return sorted((a, b) for a, cs in self._children.items() for b in cs)

    def without_outgoing(self, node) -> "CausalGraph":
        return CausalGraph([(a, b) for a, b in self.edges() if a != node])

    # --- d-separation via the moralized ancestral graph
    def d_separated(self, xs, ys, zs=()) -> bool:
        xs, ys, zs = set(xs), set(ys), set(zs)
        relevant = xs | ys | zs
        keep = set(relevant)
        for n in relevant:
            keep |= self.ancestors(n)
        adj = {n: set() for n in keep}
        for child in keep:
            ps = [p for p in self.parents(child) if p in keep]
            for p in ps:
                adj[p].add(child)
                adj[child].add(p)
            for p, q in combinations(ps, 2):
                adj[p].add(q)
                adj[q].add(p)
        seen, stack = set(), [x for x in xs if x not in zs]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            if x in ys:
                return False
            seen.add(x)
            stack.extend(m for m in adj[x] if m not in zs and m not in seen)
        return True

    # --- identification
    def is_valid_backdoor(self, treatment, outcome, adjust) -> bool:
        adjust = set(adjust)
        if adjust & self.descendants(treatment):
            return False
        if treatment in adjust or outcome in adjust:
            return False
        return self.without_outgoing(treatment).d_separated({treatment}, {outcome}, adjust)

    def adjustment_set(self, treatment, outcome, observed=None):
        """Observed parents of the treatment: always a valid backdoor set when every
        parent is observed (checked, not assumed)."""
        observed = set(observed) if observed is not None else self.nodes
        adj = self.parents(treatment) & observed
        if not self.is_valid_backdoor(treatment, outcome, adj):
            raise ValueError(
                f"Parent set {sorted(adj)} is not a valid backdoor set for "
                f"{treatment}->{outcome}; a parent is unobserved."
            )
        return sorted(adj)

    def minimal_adjustment_set(self, treatment, outcome, observed, max_size=6):
        cands = sorted(set(observed) - {treatment, outcome} - self.descendants(treatment))
        for k in range(0, min(max_size, len(cands)) + 1):
            for combo in combinations(cands, k):
                if self.is_valid_backdoor(treatment, outcome, combo):
                    return list(combo)
        return None

    def to_dot(self) -> str:
        lines = ["digraph G {"] + [f'  "{a}" -> "{b}";' for a, b in self.edges()] + ["}"]
        return "\n".join(lines)


OBSERVED = [
    "month", "segment", "region", "tenure_months", "usage_score", "order_volume",
    "price_increase", "late_delivery", "product_defect", "ticket_count", "slow_support",
    "churned",
]

_EDGES = [
    ("segment", "usage_score"), ("segment", "order_volume"),
    ("segment", "price_increase"), ("usage_score", "price_increase"), ("month", "price_increase"),
    ("region", "late_delivery"), ("order_volume", "late_delivery"), ("month", "late_delivery"),
    ("segment", "product_defect"), ("tenure_months", "product_defect"), ("month", "product_defect"),
    ("product_defect", "ticket_count"), ("late_delivery", "ticket_count"),
    ("order_volume", "ticket_count"),
    ("ticket_count", "slow_support"), ("segment", "slow_support"),
    ("price_increase", "churned"), ("late_delivery", "churned"),
    ("product_defect", "churned"), ("slow_support", "churned"),
    ("segment", "churned"), ("region", "churned"), ("tenure_months", "churned"),
    ("usage_score", "churned"), ("month", "churned"),
]


def assumed_company_graph() -> CausalGraph:
    """The analyst's causal graph over *observed* variables.

    It deliberately omits any unmeasured account-level factor: real graphs are never
    complete, and CausalMind has to cope with that (sensitivity analysis + experiments).
    """
    return CausalGraph(_EDGES)
