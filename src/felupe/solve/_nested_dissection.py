# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components, dijkstra


def _graph(A):
    """Return the compressed adjacency graph of the symmetrized structure of a sparse
    matrix, the indices of the compressed vertices and their weights. Rows with the
    same structure (incl. the diagonal), e.g. of the components of a point, are
    compressed to one vertex."""

    A = csr_array(A)
    n = A.shape[0]
    ones = np.ones(A.nnz, dtype=np.int8)
    G = csr_array((ones, A.indices, A.indptr), shape=A.shape)
    diagonal = csr_array((np.ones(n, np.int8), (range(n), range(n))), shape=A.shape)
    G = csr_array(G + G.T + diagonal)
    G.sort_indices()
    G.data[:] = 1

    # rows with equal hash values (of random weights) have the same structure
    weights = np.random.default_rng(0).random((n, 2))
    keys = np.column_stack([np.diff(G.indptr), G @ weights])
    _, vertices = np.unique(keys, axis=0, return_inverse=True)
    vertices = vertices.ravel()
    m = vertices.max(initial=-1) + 1

    # the numbers of entries of the vertices (float, i.e. without an overflow)
    Q = csr_array((np.ones(n), (np.arange(n), vertices)), shape=(n, m))
    C = csr_array(Q.T @ G @ Q)
    C.setdiag(0)
    C.eliminate_zeros()
    C.data = np.ones(C.nnz)

    return C, vertices, np.bincount(vertices, minlength=m).astype(float)


def _separator(G, w, landmarks, balance):
    """Return a vertex separator of a connected graph as boolean mask (or None). The
    candidates are the boundaries of the level sets of breadth-first searches from
    landmarks, which are spread over the graph by farthest point sampling."""

    distances = []
    nearest = dijkstra(G, unweighted=True, indices=np.argmin(np.diff(G.indptr)))

    for _ in range(landmarks):
        j = np.argmax(nearest)

        if distances and nearest[j] == 0:
            break

        distances.append(dijkstra(G, unweighted=True, indices=j))
        nearest = np.minimum(nearest, distances[-1])

    X = np.column_stack(distances).astype(np.intp)
    p = X.shape[1]
    m = X.max() + 2
    offsets = np.arange(p) * m

    # the largest levels of the neighbours
    largest = np.maximum.reduceat(X[G.indices], G.indptr[:-1], axis=0)
    W = np.broadcast_to(w.reshape(-1, 1), X.shape)

    def histogram(levels, mask):
        "Sum the weights per level for all candidates."
        index = (levels + offsets)[mask]
        return np.bincount(index, W[mask], minlength=m * p).reshape(p, m)

    # the weights of the separators of the thresholds t, i.e. of the boundaries of the
    # parts x < t (x < t <= largest), and of the parts before (x < t) and after them
    boundary = largest > X
    separator = histogram(X + 1, boundary) - histogram(largest + 1, boundary)
    separator = np.cumsum(separator, axis=1)
    before = np.cumsum(histogram(X + 1, np.ones(X.shape, dtype=bool)), axis=1)
    smaller_part = np.minimum(before - separator, w.sum() - before)

    # the smallest separator relative to the smaller part with a minimum balance
    valid = smaller_part >= balance * w.sum()
    score = np.full(separator.shape, np.inf)
    score[valid] = separator[valid] / smaller_part[valid]

    candidate, t = np.unravel_index(np.argmin(score), score.shape)

    if not np.isfinite(score[candidate, t]):
        return None

    return (X[:, candidate] < t) & (largest[:, candidate] >= t)


def nested_dissection(A, leaf=64, landmarks=16, balance=0.3, dense=10.0):
    r"""Return a nested dissection ordering of a sparse matrix, see [1]_.

    Parameters
    ----------
    A : scipy.sparse.sparray or scipy.sparse.spmatrix
        The sparse square matrix. Only its structure is used, which is symmetrized.
    leaf : int, optional
        The maximum number of rows of a subgraph which is not dissected any further.
        Default is 64.
    landmarks : int, optional
        The number of landmarks (and breadth-first searches) per subgraph. Default is
        16.
    balance : float, optional
        The minimum fraction of the rows of the smaller part of a dissected subgraph.
        Default is 0.3.
    dense : float, optional
        Rows with more entries than this factor times the median number of entries per
        row are ordered last, e.g. the center points of multi-point constraints.
        Default is 10.0.

    Returns
    -------
    ndarray
        The permutation ``perm`` (new -> old), i.e. ``A[perm][:, perm]`` is the
        reordered matrix.

    Notes
    -----
    The graph of the symmetrized structure of the matrix is compressed, i.e. rows with
    the same structure (e.g. the components of a point) are one vertex. A connected
    graph is dissected recursively by a vertex separator into two parts. Both parts
    are ordered first, then the separator. The separator is the smallest (relative to
    the smaller part) of the boundaries of the level sets of breadth-first searches,
    which start from landmarks spread over the graph by farthest point sampling. The
    ordering uses only the structure of the matrix, i.e. no coordinates of the points.

    References
    ----------
    .. [1] A. George, "Nested dissection of a regular finite element mesh", SIAM
       Journal on Numerical Analysis, vol. 10, no. 2, pp. 345–363, 1973, doi:
       `10.1137/0710032 <https://doi.org/10.1137/0710032>`_.
    """

    G, vertices, weights = _graph(A)

    # dense vertices are ordered last
    degree = np.diff(G.indptr)
    is_dense = degree > max(dense * np.median(degree) if len(degree) else 0, 16)
    graph = np.flatnonzero(~is_dense)

    order = [np.flatnonzero(is_dense)]
    stack = [(G[graph][:, graph], graph)]

    # the stack of subgraphs (or separators, which are ordered after their parts)
    while stack:
        H, index = stack.pop()

        if H is None:
            order.append(index)
            continue

        if weights[index].sum() <= leaf or len(index) < 3:
            order.append(index)
            continue

        num, labels = connected_components(H, directed=False)

        if num > 1:
            parts = [np.flatnonzero(labels == label) for label in range(num)]

        else:
            separator = _separator(H, weights[index], landmarks, balance)

            if separator is None:
                order.append(index)
                continue

            stack.append((None, index[separator]))
            parts = [np.flatnonzero(~separator)]

        stack.extend((H[part][:, part], index[part]) for part in parts[::-1])

    # the dense vertices are ordered last, the rows of a vertex are kept together
    rank = np.empty(len(vertices), dtype=np.intp)
    order = np.concatenate(order[1:] + order[:1])
    rank[order] = np.arange(len(order))

    return np.argsort(rank[vertices], kind="stable")
