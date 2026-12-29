# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
import pytest

import felupe as fem


def test_gausslegendre():
    q11 = fem.GaussLegendre(order=1, dim=1)
    assert q11.points.shape == (2, 1)
    assert q11.weights.sum() == 2

    for permute in [False, True]:
        q12 = fem.GaussLegendre(order=1, dim=2, permute=permute)
        assert q12.points.shape == (4, 2)
        assert np.isclose(q12.weights.sum(), 4)

        q13 = fem.GaussLegendre(order=1, dim=3, permute=permute)
        assert q13.points.shape == (8, 3)
        assert np.isclose(q13.weights.sum(), 8)

        q23 = fem.GaussLegendre(order=2, dim=3, permute=permute)
        assert q23.points.shape == (27, 3)
        assert np.isclose(q23.weights.sum(), 8)

    q23 = fem.GaussLegendre(order=2, dim=3)
    q23.plot(off_screen=True)
    q23.plot(off_screen=True, weighted=True)

    with pytest.warns(DeprecationWarning):
        q23inv = q23.inv()

    assert q23inv.points.shape == q23.points.shape
    assert np.allclose(q23.weights, q23inv.weights)

    with pytest.raises(ValueError):
        fem.GaussLegendre(order=1, dim=4)


def test_gausslegendre_permute():
    # the ordering of the quadrature points matches the ordering of the cell points
    for dim in [1, 2, 3]:
        for order in [1, 2, 3, 4]:
            q = fem.GaussLegendre(order=order, dim=dim)
            element = fem.ArbitraryOrderLagrangeElement(order=order, dim=dim)

            for a, b in zip(q.points.T, element.points.T):
                assert np.array_equal(
                    np.argsort(a, kind="stable"), np.argsort(b, kind="stable")
                )


def test_gausslegendre_boundary():
    with pytest.raises(ValueError):
        q11 = fem.GaussLegendreBoundary(order=1, dim=1)
        assert q11.points.shape == (2, 1)
        assert q11.weights.sum() == 2

    for permute in [False, True]:
        q12 = fem.GaussLegendreBoundary(order=1, dim=2, permute=permute)
        assert q12.points.shape == (2, 2)
        assert np.isclose(q12.weights.sum(), 2)

        q13 = fem.GaussLegendreBoundary(order=1, dim=3, permute=permute)
        assert q13.points.shape == (4, 3)
        assert np.isclose(q13.weights.sum(), 4)

        q23 = fem.GaussLegendreBoundary(order=2, dim=3, permute=permute)
        assert q23.points.shape == (9, 3)
        assert np.isclose(q23.weights.sum(), 4)

    q23 = fem.GaussLegendreBoundary(order=2, dim=3)
    with pytest.warns(DeprecationWarning):
        q23inv = q23.inv()

    assert q23inv.points.shape == q23.points.shape
    assert np.allclose(q23.weights, q23inv.weights)

    with pytest.raises(ValueError):
        fem.GaussLegendreBoundary(order=1, dim=4)


def test_gausslobatto():
    for order in [0, 1, 2, 3, 4, 5]:
        for dim in [1, 2, 3]:
            fem.GaussLobatto(order=order, dim=dim)

    with pytest.raises(ValueError):
        fem.GaussLobatto(order=1, dim=4)

    with pytest.raises(ValueError):
        fem.GaussLobatto(order=9, dim=4)


def test_gausslobatto_boundary():
    for order in [0, 1, 2, 3, 4, 5]:
        for dim in [2, 3]:
            fem.GaussLobattoBoundary(order=order, dim=dim)

    with pytest.raises(ValueError):
        fem.GaussLobattoBoundary(order=1, dim=4)

    with pytest.raises(ValueError):
        fem.GaussLobattoBoundary(order=9, dim=4)


def test_triangle():
    q = fem.TriangleQuadrature(order=1)
    assert q.points.shape == (1, 2)
    assert q.weights.sum() == 1 / 2

    q = fem.TriangleQuadrature(order=2)
    assert q.points.shape == (3, 2)
    assert q.weights.sum() == 1 / 2

    q = fem.TriangleQuadrature(order=3)
    assert q.points.shape == (4, 2)
    assert q.weights.sum() == 1 / 2

    # a negative weight (the size of its point is positive)
    q.plot(off_screen=True, weighted=True)

    with pytest.raises(NotImplementedError):
        fem.TriangleQuadrature(order=4)


def test_tetra():
    q = fem.TetrahedronQuadrature(order=1)
    assert q.points.shape == (1, 3)
    assert q.weights.sum() == 1 / 6

    q = fem.TetrahedronQuadrature(order=2)
    assert q.points.shape == (4, 3)
    assert q.weights.sum() == 1 / 6

    q = fem.TetrahedronQuadrature(order=3)
    assert q.points.shape == (5, 3)
    assert q.weights.sum() == 1 / 6

    # a negative weight (the size of its point is positive)
    q.plot(off_screen=True, weighted=True)

    with pytest.raises(NotImplementedError):
        fem.TetrahedronQuadrature(order=6)


def test_tetra_exactness():
    from itertools import product
    from math import factorial

    for order, npoints in zip([1, 2, 3, 4, 5], [1, 4, 5, 14, 14]):
        q = fem.TetrahedronQuadrature(order=order)
        assert q.points.shape == (npoints, 3)

        # all quadrature points are located inside the tetrahedron
        assert np.all(q.points >= 0)
        assert np.all(q.points.sum(axis=1) <= 1)

        # all monomials x^i y^j z^k with i + j + k <= order are integrated exactly
        for i, j, k in product(range(order + 1), repeat=3):
            if i + j + k <= order:
                x, y, z = q.points.T
                value = np.sum(q.weights * x**i * y**j * z**k)
                exact = (
                    factorial(i)
                    * factorial(j)
                    * factorial(k)
                    / factorial(i + j + k + 3)
                )
                assert np.isclose(value, exact, rtol=1e-12, atol=0)


def test_triangle_boundary():
    for order, npoints in zip([1, 2, 3, 5], [1, 2, 2, 3]):
        q = fem.TriangleBoundaryQuadrature(order=order)
        assert q.points.shape == (npoints, 2)
        assert q.dim == 2
        assert np.allclose(q.points[:, 1], 0)
        assert np.isclose(q.weights.sum(), 1)
        assert np.isclose(q.weights @ q.points[:, 0] ** order, 1 / (order + 1))
        assert np.all(q.weights > 0)


def test_tetra_boundary():
    for order, npoints in zip([1, 2, 3, 5], [1, 3, 4, 7]):
        q = fem.TetrahedronBoundaryQuadrature(order=order)
        assert q.points.shape == (npoints, 3)
        assert q.dim == 3
        assert np.allclose(q.points[:, 2], 0)
        assert np.isclose(q.weights.sum(), 1 / 2)

    with pytest.raises(NotImplementedError):
        fem.TetrahedronBoundaryQuadrature(order=4)


def test_sphere():
    q = fem.BazantOh(n=21)
    assert q.points.shape == (21, 3)
    assert np.isclose(q.weights.sum(), 1)


if __name__ == "__main__":
    test_gausslegendre()
    test_gausslegendre_permute()
    test_gausslegendre_boundary()
    test_gausslobatto_boundary()
    test_gausslobatto()
    test_triangle()
    test_tetra()
    test_tetra_exactness()
    test_triangle_boundary()
    test_tetra_boundary()
    test_sphere()
