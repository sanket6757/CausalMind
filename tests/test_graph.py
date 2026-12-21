from causalmind.graph import CausalGraph, assumed_company_graph, OBSERVED


def test_chain_fork_collider_dseparation():
    chain = CausalGraph([("a", "b"), ("b", "c")])
    assert not chain.d_separated({"a"}, {"c"})
    assert chain.d_separated({"a"}, {"c"}, {"b"})
    fork = CausalGraph([("z", "x"), ("z", "y")])
    assert not fork.d_separated({"x"}, {"y"})
    assert fork.d_separated({"x"}, {"y"}, {"z"})
    collider = CausalGraph([("x", "c"), ("y", "c")])
    assert collider.d_separated({"x"}, {"y"})
    assert not collider.d_separated({"x"}, {"y"}, {"c"})      # conditioning opens it


def test_backdoor_rejects_mediators_and_missing_confounders():
    g = CausalGraph([("z", "t"), ("z", "y"), ("t", "m"), ("m", "y")])
    assert g.is_valid_backdoor("t", "y", {"z"})
    assert not g.is_valid_backdoor("t", "y", set())            # confounded
    assert not g.is_valid_backdoor("t", "y", {"z", "m"})       # mediator blocks the effect
    assert g.minimal_adjustment_set("t", "y", ["z", "m"]) == ["z"]


def test_adjustment_set_errors_when_parent_unobserved():
    g = CausalGraph([("u", "t"), ("u", "y"), ("t", "y")])
    try:
        g.adjustment_set("t", "y", observed={"t", "y"})
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_company_graph_adjustment_sets_are_valid():
    g = assumed_company_graph()
    for t in ["price_increase", "late_delivery", "product_defect", "slow_support"]:
        adj = g.adjustment_set(t, "churned", OBSERVED)
        assert g.is_valid_backdoor(t, "churned", adj)
        assert not set(adj) & g.descendants(t)


def test_slow_support_is_adjusted_for_tickets_not_defect():
    g = assumed_company_graph()
    assert g.adjustment_set("slow_support", "churned") == ["segment", "ticket_count"]
