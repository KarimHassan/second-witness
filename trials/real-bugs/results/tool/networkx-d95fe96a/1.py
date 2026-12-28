import itertools

import networkx as nx
import numpy as np
import pytest

from networkx.algorithms.approximation.steinertree import steiner_tree

METHODS = ["kou", "mehlhorn"]
ALL_METHODS = [None, "kou", "mehlhorn"]


def _graph(edges, attr="weight"):
    G = nx.Graph()
    G.add_weighted_edges_from(edges, weight=attr)
    return G


def _edge_set(T):
    return {frozenset(e[:2]) for e in T.edges()}


def _edges(*pairs):
    return {frozenset(p) for p in pairs}


def _total(G, T, attr="weight"):
    return sum(G[u][v].get(attr, 1) for u, v in T.edges())


def _assert_steiner_tree(G, T, terminals):
    assert set(terminals) <= set(T.nodes)
    assert set(T.nodes) <= set(G.nodes)
    assert all(G.has_edge(u, v) for u, v in T.edges())
    assert nx.is_tree(T)
    # A non-terminal leaf only adds weight; the Kou procedure removes them.
    assert all(n in terminals for n in T.nodes if T.degree(n) == 1)


def _optimum(G, terminals):
    """Exact minimum: best MST over all choices of extra (Steiner) nodes."""
    others = [n for n in G if n not in terminals]
    best = float("inf")
    for k in range(len(others) + 1):
        for extra in itertools.combinations(others, k):
            H = G.subgraph(list(terminals) + list(extra))
            if nx.is_connected(H):
                best = min(best, nx.minimum_spanning_tree(H).size(weight="weight"))
    return best


def _random_graph(seed, n=8):
    rng = np.random.default_rng(seed)
    G = nx.Graph()
    # A random spanning tree guarantees connectivity.
    for v in range(1, n):
        G.add_edge(v, int(rng.integers(v)), weight=int(rng.integers(1, 21)))
    for u, v in itertools.combinations(range(n), 2):
        if not G.has_edge(u, v) and rng.random() < 0.35:
            G.add_edge(u, v, weight=int(rng.integers(1, 21)))
    return G, rng


@pytest.mark.parametrize("method", ALL_METHODS)
def test_two_terminals_give_shortest_path(method):
    G = _graph([(0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 3, 10)])
    T = steiner_tree(G, [0, 3], method=method)
    # path 0-1-2-3 costs 1+1+1 = 3 < 10 (direct edge)
    assert _edge_set(T) == _edges((0, 1), (1, 2), (2, 3))
    assert _total(G, T) == 3


@pytest.mark.parametrize("method", ALL_METHODS)
def test_star_uses_non_terminal_hub(method):
    G = _graph(
        [(0, 1, 1), (0, 2, 1), (0, 3, 1), (1, 2, 10), (2, 3, 10), (1, 3, 10)]
    )
    T = steiner_tree(G, [1, 2, 3], method=method)
    # three spokes: 1+1+1 = 3
    assert _edge_set(T) == _edges((0, 1), (0, 2), (0, 3))
    assert _total(G, T) == 3


@pytest.mark.parametrize("method", ALL_METHODS)
def test_terminal_edges_shorter_than_hub_paths(method):
    G = _graph(
        [(0, 1, 1), (0, 2, 1), (0, 3, 1), (1, 2, 1.9), (2, 3, 1.9), (1, 3, 1.9)]
    )
    T = steiner_tree(G, [1, 2, 3], method=method)
    _assert_steiner_tree(G, T, [1, 2, 3])
    # terminal distances are min(1.9, 1+1) = 1.9; MST takes two: 2*1.9 = 3.8
    # optimum is the star (3) with l = 3; 3.8/3 = 1.267 <= 2 - 2/3 = 1.333
    assert _total(G, T) == pytest.approx(3.8)
    assert 0 not in T


@pytest.mark.parametrize("method", ALL_METHODS)
def test_non_terminal_branches_are_not_included(method):
    G = _graph([("a", "b", 2), ("b", "c", 3), ("b", "d", 1), ("d", "e", 1)])
    T = steiner_tree(G, ["a", "c"], method=method)
    # a-b-c: 2+3 = 5
    assert set(T.nodes) == {"a", "b", "c"}
    assert _edge_set(T) == _edges(("a", "b"), ("b", "c"))


@pytest.mark.parametrize("method", ALL_METHODS)
def test_all_nodes_terminal_gives_minimum_spanning_tree(method):
    G = _graph([(0, 1, 4), (1, 2, 2), (2, 3, 5), (3, 0, 1), (0, 2, 3)])
    T = steiner_tree(G, [0, 1, 2, 3], method=method)
    # Kruskal: (3,0)=1, (1,2)=2, (0,2)=3 -> 6
    assert _edge_set(T) == _edges((3, 0), (1, 2), (0, 2))
    assert _total(G, T) == 6


@pytest.mark.parametrize("method", METHODS)
def test_custom_weight_attribute(method):
    G = nx.Graph()
    G.add_edge(0, 1, cost=1, weight=100)
    G.add_edge(1, 2, cost=1, weight=100)
    G.add_edge(0, 2, cost=5, weight=1)
    T = steiner_tree(G, [0, 2], weight="cost", method=method)
    # by cost: 1+1 = 2 < 5
    assert _edge_set(T) == _edges((0, 1), (1, 2))


@pytest.mark.parametrize("method", METHODS)
def test_missing_weight_defaults_to_one(method):
    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2)])
    G.add_edge(0, 2, weight=2.5)
    T = steiner_tree(G, [0, 2], method=method)
    # 1+1 = 2 < 2.5
    assert _edge_set(T) == _edges((0, 1), (1, 2))


@pytest.mark.parametrize("method", METHODS)
def test_missing_weight_is_not_zero(method):
    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2)])
    G.add_edge(0, 2, weight=1.5)
    T = steiner_tree(G, [0, 2], method=method)
    # 1.5 < 1+1 = 2
    assert _edge_set(T) == _edges((0, 2))


@pytest.mark.parametrize("method", METHODS)
def test_multigraph_uses_minimum_weight_parallel_edge(method):
    G = nx.MultiGraph()
    G.add_edge(0, 1, weight=9)
    G.add_edge(0, 1, weight=2)
    G.add_edge(1, 2, weight=3)
    G.add_edge(1, 2, weight=8)
    G.add_edge(0, 2, weight=7)
    T = steiner_tree(G, [0, 2], method=method)
    # cheapest parallel edges: 2+3 = 5 < 7
    assert _edge_set(T) == _edges((0, 1), (1, 2))
    assert T.number_of_edges() == 2
    assert sorted(d["weight"] for *_, d in T.edges(data=True)) == [2, 3]


@pytest.mark.parametrize("method", ALL_METHODS)
@pytest.mark.parametrize("seed", range(30))
def test_random_graphs_are_valid_and_within_bound(seed, method):
    G, rng = _random_graph(seed)
    k = int(rng.integers(2, 6))
    terminals = [int(x) for x in rng.choice(8, size=k, replace=False)]
    T = steiner_tree(G, terminals, method=method)
    _assert_steiner_tree(G, T, terminals)
    opt = _optimum(G, terminals)
    cost = _total(G, T)
    # l <= number of terminals k, so 2 - 2/l <= 2 - 2/k
    assert opt - 1e-9 <= cost <= (2 - 2 / k) * opt + 1e-9


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", range(10))
def test_random_graphs_two_terminals_are_optimal(seed, method):
    G, _ = _random_graph(seed)
    T = steiner_tree(G, [0, 7], method=method)
    # l = 2 gives factor 2 - 2/2 = 1: exactly the shortest path length
    assert _total(G, T) == nx.dijkstra_path_length(G, 0, 7)


@pytest.mark.parametrize("method", [None, "mehlhorn"])
def test_mehlhorn_handles_components_each_with_terminals(method):
    G = _graph([(0, 1, 1), (1, 2, 1), (10, 11, 2), (11, 12, 2), (12, 13, 2)])
    T = steiner_tree(G, [0, 2, 10, 12], method=method)
    # one path per component: (1+1) + (2+2) = 6; node 13 is not needed
    assert _edge_set(T) == _edges((0, 1), (1, 2), (10, 11), (11, 12))
    assert _total(G, T) == 6
    assert 13 not in T


def test_mehlhorn_component_without_terminal_raises_key_error():
    G = _graph([(0, 1, 1), (2, 3, 1)])
    with pytest.raises(KeyError):
        steiner_tree(G, [0, 1], method="mehlhorn")


def test_kou_disconnected_graph_raises():
    G = _graph([(0, 1, 1), (2, 3, 1)])
    with pytest.raises(nx.NetworkXError):
        steiner_tree(G, [0, 2], method="kou")


@pytest.mark.parametrize("method", ALL_METHODS)
def test_directed_graph_raises(method):
    G = nx.DiGraph([(0, 1), (1, 2)])
    with pytest.raises(nx.NetworkXNotImplemented):
        steiner_tree(G, [0, 2], method=method)


def test_unsupported_method_raises_value_error():
    G = nx.path_graph(3)
    with pytest.raises(ValueError):
        steiner_tree(G, [0, 2], method="dijkstra")


# LOOKS WRONG: Mehlhorn builds a complete terminal graph weighted by shortest path distances; I would expect only pairs with adjacent closest-terminal regions, weighted by the shortest connecting path through those regions, as in the cited paper.
# LOOKS WRONG: the function returns a Steiner "tree", yet mehlhorn supports terminals in several components; I would expect "forest" there, since no tree can span disconnected nodes.
# LOOKS WRONG: Kou is described as ending at the MST of the metric closure; I would expect the further steps of expanding to paths in G, taking an MST and pruning non-terminal leaves, or the result need not lie within G.
# LOOKS WRONG: l is the minimum leaf count over "all possible Steiner trees"; I would expect over all minimum Steiner trees, which is what the Kou bound refers to.

# NOT SETTLED: the returned graph's contents beyond its structure; should it keep G's graph, node and edge attributes and, for multigraphs, the original edge keys?
