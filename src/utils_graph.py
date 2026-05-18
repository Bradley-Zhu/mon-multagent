"""Directed graph helpers for GLTR experiments."""


def node_index(nodes):
    return {name: idx for idx, name in enumerate(nodes)}


def incoming_neighbors(nodes, directed_edges):
    index = node_index(nodes)
    incoming = {idx: [] for idx in range(len(nodes))}
    for src, dst in directed_edges:
        incoming[index[dst]].append(index[src])
    return incoming


def undirected_adjacency(nodes, directed_edges):
    index = node_index(nodes)
    adjacency = {idx: set() for idx in range(len(nodes))}
    for src, dst in directed_edges:
        i = index[src]
        j = index[dst]
        adjacency[i].add(j)
        adjacency[j].add(i)
    return adjacency


def directed_paths(nodes, directed_edges, max_edges=3):
    """Enumerate short directed paths and return them as node-index regions."""
    index = node_index(nodes)
    outgoing = {idx: [] for idx in range(len(nodes))}
    for src, dst in directed_edges:
        outgoing[index[src]].append(index[dst])

    paths = set()

    def extend(path, remaining):
        if len(path) > 1:
            paths.add(tuple(path))
        if remaining == 0:
            return
        for nxt in outgoing[path[-1]]:
            if nxt in path:
                continue
            extend(path + [nxt], remaining - 1)

    for start in range(len(nodes)):
        extend([start], int(max_edges))
    return paths


def default_candidate_regions(nodes, directed_edges, include_full=True):
    """Return local regions from a directed workflow/dependency graph.

    Regions are represented as tuples of node indices. The collection includes
    single nodes, directed edges as two-node regions, short directed paths,
    skeleton ego networks, and optionally the full graph.
    """
    adjacency = undirected_adjacency(nodes, directed_edges)
    regions = set()

    for i in range(len(nodes)):
        regions.add((i,))

    for i, neighbors in adjacency.items():
        for j in neighbors:
            regions.add(tuple(sorted((i, j))))

    for i, neighbors in adjacency.items():
        ego = tuple(sorted(set([i]) | set(neighbors)))
        regions.add(ego)

    for path in directed_paths(nodes, directed_edges, max_edges=3):
        regions.add(tuple(sorted(path)))

    if include_full:
        regions.add(tuple(range(len(nodes))))

    return sorted(regions, key=lambda region: (len(region), region))


def region_names(regions, nodes):
    return [[nodes[idx] for idx in region] for region in regions]
