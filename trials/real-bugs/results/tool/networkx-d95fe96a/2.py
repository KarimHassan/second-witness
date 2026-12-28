import itertools

import networkx as nx
import numpy as np
import pytest

from networkx.algorithms.approximation.steinertree import steiner_tree

METHODS = ["kou", "mehlhorn"]


def _total(T, weight="weight"):
    return sum(d.get(weight, 1) for _, _, d in T.edges(data=True))


def _edges(T):
    return {frozenset(e[:2]) for e in T.edges()}


def _assert_valid_tree(G, T, terminals):
    assert set(terminals) <= set(T.nodes)
    assert set(T.nodes) <= set(G.nodes)
    assert nx.is_tree(T)
    for u, v in T.edges():
        assert G.has_edge(u, v)


def _optimal_weight(G, terminals):
    # The optimal Steiner tree is an MST of the subgraph induced by its own
    # node set, so try every set of extra non-terminal nodes.
    others = [n for n in G if n not in terminals]
    best = np.inf
    for k in range(len(others) + 1):
        for extra in itertools.combinations(others, k):
            H = G.subgraph(list(terminals) + list(extra))
            if nx.is_connected(H):
                best = min(best, _total(nx.minimum_spanning_tree(H)))
    return best


@pytest.mark.parametrize("method", METHODS)
def test_path_graph_connects_terminals_through_intermediate_nodes(method):
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5)])
    T = steiner_tree(G, [0, 3], method=method)
    _assert_valid_tree(G, T, [0, 3])
    assert _edges(T) == {frozenset((0, 1)), frozenset((1, 2)), frozenset((2, 3))}
    assert _total(T) == 9  # 2 + 3 + 4


@pytest.mark.parametrize("method", METHODS)
def test_star_uses_non_terminal_hub(method):
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1), (0, 2, 1), (0, 3, 1)])
    G.add_weighted_edges_from([(1, 2, 3), (2, 3, 3), (1, 3, 3)])
    T = steiner_tree(G, [1, 2, 3], method=method)
    _assert_valid_tree(G, T, [1, 2, 3])
    assert _edges(T) == {frozenset((0, i)) for i in (1, 2, 3)}
    assert _total(T) == 3  # 1 + 1 + 1


@pytest.mark.parametrize("method", METHODS)
def test_metric_closure_prefers_direct_terminal_edges(method):
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1), (0, 2, 1), (0, 3, 1)])
    G.add_weighted_edges_from([(1, 2, 1.9), (2, 3, 1.9), (1, 3, 1.9)])
    T = steiner_tree(G, [1, 2, 3], method=method)
    _assert_valid_tree(G, T, [1, 2, 3])
    # Terminal distances are min(1.9, 1 + 1) = 1.9; the MST takes two of them.
    assert _total(T) == pytest.approx(3.8)  # 1.9 + 1.9


@pytest.mark.parametrize("method", METHODS)
def test_two_terminals_give_weighted_shortest_path(method):
    G = nx.Graph()
    G.add_weighted_edges_from([("a", "b", 10), ("a", "c", 2), ("c", "d", 2), ("d", "b", 2)])
    T = steiner_tree(G, ["a", "b"], method=method)
    _assert_valid_tree(G, T, ["a", "b"])
    assert _total(T) == 6  # 2 + 2 + 2, which is less than 10


@pytest.mark.parametrize("method", METHODS)
def test_all_nodes_terminal_gives_minimum_spanning_tree(method):
    G = nx.Graph()
    G.add_weighted_edges_from(
        [(0, 1, 1), (1, 2, 2), (2, 3, 3), (3, 0, 4), (0, 2, 5)]
    )
    T = steiner_tree(G, [0, 1, 2, 3], method=method)
    _assert_valid_tree(G, T, [0, 1, 2, 3])
    assert _total(T) == 6  # 1 + 2 + 3


@pytest.mark.parametrize("method", METHODS)
def test_custom_weight_attribute_is_used(method):
    G = nx.Graph()
    G.add_edge(0, 1, cost=10, weight=1)
    G.add_edge(0, 2, cost=1, weight=10)
    G.add_edge(2, 1, cost=1, weight=10)
    T = steiner_tree(G, [0, 1], weight="cost", method=method)
    _assert_valid_tree(G, T, [0, 1])
    assert _edges(T) == {frozenset((0, 2)), frozenset((2, 1))}
    assert _total(T, "cost") == 2  # 1 + 1


@pytest.mark.parametrize("method", METHODS)
def test_missing_weight_attribute_defaults_to_one(method):
    G = nx.Graph()
    G.add_edge(0, 1)  # counts as 1
    G.add_edge(1, 2)  # counts as 1
    G.add_edge(0, 2, weight=2.5)
    T = steiner_tree(G, [0, 2], method=method)
    _assert_valid_tree(G, T, [0, 2])
    assert _edges(T) == {frozenset((0, 1)), frozenset((1, 2))}  # 1 + 1 < 2.5


@pytest.mark.parametrize("method", METHODS)
def test_multigraph_uses_minimum_weight_parallel_edge(method):
    G = nx.MultiGraph()
    G.add_edge(0, 1, weight=5)
    G.add_edge(0, 1, weight=2)
    G.add_edge(1, 2, weight=3)
    G.add_edge(1, 2, weight=7)
    T = steiner_tree(G, [0, 2], method=method)
    _assert_valid_tree(G, T, [0, 2])
    assert T.number_of_edges() == 2
    assert sorted(d["weight"] for _, _, d in T.edges(data=True)) == [2, 3]


@pytest.mark.parametrize("method", METHODS)
def test_single_terminal_is_spanned(method):
    G = nx.path_graph(4)
    T = steiner_tree(G, [2], method=method)
    assert 2 in T.nodes
    assert T.number_of_edges() == 0  # one node needs no edges


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", range(30))
def test_random_graphs_respect_approximation_bound(method, seed):
    rng = np.random.default_rng(seed)
    n = 8
    G = nx.Graph()
    # A random spanning tree keeps the graph connected.
    for v in range(1, n):
        G.add_edge(int(rng.integers(v)), v, weight=int(rng.integers(1, 20)))
    for u, v in itertools.combinations(range(n), 2):
        if not G.has_edge(u, v) and rng.random() < 0.35:
            G.add_edge(u, v, weight=int(rng.integers(1, 20)))
    k = int(rng.integers(2, 6))
    terminals = [int(x) for x in rng.choice(n, size=k, replace=False)]

    T = steiner_tree(G, terminals, method=method)

    _assert_valid_tree(G, T, terminals)
    for u, v, d in T.edges(data=True):
        assert d.get("weight", G[u][v]["weight"]) == G[u][v]["weight"]
    got = sum(G[u][v]["weight"] for u, v in T.edges())
    opt = _optimal_weight(G, terminals)
    # An optimal tree has l <= k leaves (all are terminals), so
    # 2 - 2/l <= 2 - 2/k.
    assert opt <= got <= (2 - 2 / k) * opt + 1e-9


def test_default_method_handles_components_with_terminals():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (3, 4, 2), (4, 5, 2)])
    T = steiner_tree(G, [0, 2, 3, 5])
    assert nx.is_forest(T)
    assert nx.number_connected_components(T) == 2
    assert _edges(T) == {frozenset(e) for e in [(0, 1), (1, 2), (3, 4), (4, 5)]}
    assert _total(T) == 6  # 1 + 1 + 2 + 2


def test_mehlhorn_component_without_terminal_raises_key_error():
    G = nx.Graph([(0, 1), (2, 3)])
    with pytest.raises(KeyError):
        steiner_tree(G, [0, 1], method="mehlhorn")


def test_kou_disconnected_graph_raises():
    G = nx.Graph([(0, 1), (2, 3)])
    with pytest.raises(nx.NetworkXError):
        steiner_tree(G, [0, 2], method="kou")


@pytest.mark.parametrize("method", METHODS)
def test_directed_graph_not_implemented(method):
    G = nx.DiGraph([(0, 1), (1, 2)])
    with pytest.raises(nx.NetworkXNotImplemented):
        steiner_tree(G, [0, 2], method=method)


def test_unsupported_method_raises_value_error():
    with pytest.raises(ValueError):
        steiner_tree(nx.path_graph(3), [0, 2], method="not-a-method")


# LOOKS WRONG: "l is the minimum number of leaf nodes across all possible Steiner trees", I would expect leaves of an optimal (minimum) Steiner tree, because over all spanning trees l can be 2 (a path), giving a factor of 1 that these approximations cannot guarantee.
# LOOKS WRONG: the function is said to return a tree spanning the terminals, but mehlhorn is said to support multiple components, where I would expect a forest to be documented because no single tree can span terminals in different components.
# LOOKS WRONG: "kou" is described as computing the MST of the terminal metric closure, I would also expect expansion into shortest paths in G, a second MST and pruning of non-terminal leaves, because closure edges need not be edges of G.
