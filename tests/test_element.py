# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np

import felupe as fem


def test_vertex1():
    vertex1 = fem.element.Vertex()

    r = [0]

    h = vertex1.function(r)
    dhdr = vertex1.gradient(r)
    d2hdrdr = vertex1.hessian(r)

    assert h[0] == 1.0
    assert np.all(dhdr[0] == 0.0)
    assert np.all(d2hdrdr == 0.0)


def test_line2():
    line2 = fem.element.Line()

    r = [-1]

    h = line2.function(r)
    dhdr = line2.gradient(r)
    d2hdrdr = line2.hessian(r)

    assert h[0] == 1
    assert np.all(dhdr[0] == -0.5)
    assert np.all(d2hdrdr == 0.0)

    line2.plot(off_screen=True)


def test_line_lagrange():
    line6 = fem.element.ArbitraryOrderLagrange(order=5, dim=1)

    r = [-1]

    h = line6.function(r)
    dhdr = line6.gradient(r)
    d2hdrdr = line6.hessian(r)

    assert np.isclose(h[0], 1)
    assert np.isclose(dhdr[0, 0], -5.70833333)
    assert np.isclose(d2hdrdr[0, 0, 0], 23.4375)

    line6.plot(off_screen=True)


def test_quad0():
    quad0 = fem.element.ConstantQuad()

    r = [-1, -1]

    h = quad0.function(r)
    dhdr = quad0.gradient(r)
    d2hdrdr = quad0.hessian(r)

    assert h[0] == 1
    assert np.all(dhdr[0] == 0)
    assert np.all(d2hdrdr == 0.0)


def test_quad4():
    quad4 = fem.element.Quad()

    r = [-1, -1]

    h = quad4.function(r)
    dhdr = quad4.gradient(r)
    d2hdrdr = quad4.hessian(r)

    assert h[0] == 1
    assert np.all(dhdr[0] == -0.5)
    assert d2hdrdr.shape == (4, 2, 2)

    quad4.plot(off_screen=True)


def test_quad8():
    quad8 = fem.element.QuadraticQuad()

    r = [-1, -1]

    h = quad8.function(r)
    dhdr = quad8.gradient(r)
    d2hdrdr = quad8.hessian(r)

    assert h[0] == 1
    assert np.all(dhdr[0] == -1.5)
    assert d2hdrdr.shape == (8, 2, 2)


def test_quad9():
    quad9 = fem.element.BiQuadraticQuad()

    r = [-1, -1]

    h = quad9.function(r)
    dhdr = quad9.gradient(r)
    d2hdrdr = quad9.hessian(r)

    assert h[0] == 1
    assert np.all(dhdr[0] == -1.5)
    assert d2hdrdr.shape == (9, 2, 2)


def test_hex0():
    hex0 = fem.element.ConstantHexahedron()

    r = [-1, -1, -1]

    h = hex0.function(r)
    dhdr = hex0.gradient(r)
    d2hdrdr = hex0.hessian(r)

    assert h[0] == 1
    assert np.all(dhdr[0] == 0)
    assert np.all(d2hdrdr == 0)


def test_hex8():
    hex8 = fem.element.Hexahedron()

    r = [-1, -1, -1]

    h = hex8.function(r)
    dhdr = hex8.gradient(r)
    d2hdrdr = hex8.hessian(r)

    assert h[0] == 1
    assert np.all(dhdr[0] == -0.5)
    assert d2hdrdr.shape == (8, 3, 3)


def test_hex20():
    hex20 = fem.element.QuadraticHexahedron()

    r = [-1, -1, -1]

    h = hex20.function(r)
    dhdr = hex20.gradient(r)

    assert h[0] == 1
    assert np.all(dhdr[0] == -1.5)

    hex20.plot(off_screen=True)


def test_hex27():
    hex27 = fem.element.TriQuadraticHexahedron()

    r = [-1, -1, -1]

    h = hex27.function(r)
    dhdr = hex27.gradient(r)
    d2hdrdr = hex27.hessian(r)

    assert h[0] == 1
    assert np.all(dhdr[0] == -1.5)
    assert d2hdrdr.shape == (27, 3, 3)

    hex27.plot(off_screen=True)


def test_tri3():
    tri3 = fem.element.Triangle()

    r = [0, 0]

    h = tri3.function(r)
    dhdr = tri3.gradient(r)
    d2hdrdr = tri3.hessian(r)

    assert h[0] == 1
    assert np.all(dhdr[0] == -1)
    assert np.all(d2hdrdr == 0)


def test_tri6():
    tri6 = fem.element.QuadraticTriangle()

    r = [0, 0]

    h = tri6.function(r)
    dhdr = tri6.gradient(r)

    assert h[0] == 1
    assert np.all(dhdr[0] == -3)


def test_gradients():
    "The gradients are the central differences of the (polynomial) shape functions."

    elements = [
        fem.Line(),
        fem.Quad(),
        fem.QuadraticQuad(),
        fem.BiQuadraticQuad(),
        fem.Hexahedron(),
        fem.QuadraticHexahedron(),
        fem.TriQuadraticHexahedron(),
        fem.Triangle(),
        fem.TriangleMINI(),
        fem.QuadraticTriangle(),
        fem.Tetra(),
        fem.TetraMINI(),
        fem.QuadraticTetra(),
        fem.ArbitraryOrderLagrangeElement(order=3, dim=2),
    ]

    for element in elements:
        dim = element.points.shape[1]
        x = np.array([0.1, 0.2, 0.3])[:dim]
        dx = 1e-4 * np.eye(dim)

        h = element.function
        dhdr = np.stack([(h(x + d) - h(x - d)) / 2e-4 for d in dx], axis=1)

        assert np.allclose(element.gradient(x), dhdr)


def test_hessians():
    "The hessians are the central differences of the gradients of all elements."

    elements = [
        fem.Vertex(),
        fem.Line(),
        fem.ConstantQuad(),
        fem.Quad(),
        fem.QuadraticQuad(),
        fem.BiQuadraticQuad(),
        fem.ConstantHexahedron(),
        fem.Hexahedron(),
        fem.QuadraticHexahedron(),
        fem.TriQuadraticHexahedron(),
        fem.Triangle(),
        fem.TriangleMINI(),
        fem.QuadraticTriangle(),
        fem.Tetra(),
        fem.TetraMINI(),
        fem.QuadraticTetra(),
        fem.ArbitraryOrderLagrangeElement(order=3, dim=2),
        fem.ArbitraryOrderLagrangeElement(order=2, dim=3),
    ]

    for element in elements:
        dim = element.points.shape[1]
        x = np.array([0.1, 0.2, 0.3])[:dim]
        dx = 1e-4 * np.eye(dim)

        dhdr = element.gradient
        d2hdrdr = np.stack([(dhdr(x + d) - dhdr(x - d)) / 2e-4 for d in dx], axis=2)

        hess = element.hessian(x)
        assert hess.shape == (len(element.function(x)), dim, dim)
        assert np.allclose(hess, d2hdrdr)
        assert np.allclose(hess, np.swapaxes(hess, 1, 2))


def test_tri_mini():
    trim = fem.element.TriangleMINI()

    r = [0, 0]

    h = trim.function(r)
    dhdr = trim.gradient(r)
    d2hdrdr = trim.hessian(r)

    assert h[0] == 1
    assert h[-1] == 0  # check bubble
    assert np.all(dhdr[0] == -1)
    assert d2hdrdr.shape == (4, 2, 2)


def test_tet4():
    tet4 = fem.element.Tetra()

    r = [0, 0, 0]

    h = tet4.function(r)
    dhdr = tet4.gradient(r)
    d2hdrdr = tet4.hessian(r)

    assert h[0] == 1
    assert np.all(dhdr[0] == -1)
    assert np.all(d2hdrdr == 0)


def test_tet10():
    tet10 = fem.element.QuadraticTetra()

    r = [0, 0, 0]

    h = tet10.function(r)
    dhdr = tet10.gradient(r)

    assert h[0] == 1
    assert np.all(dhdr[0] == -3)


def test_tet_mini():
    tetm = fem.element.TetraMINI()

    r = [0, 0, 0]

    h = tetm.function(r)
    dhdr = tetm.gradient(r)
    d2hdrdr = tetm.hessian(r)

    assert h[0] == 1
    assert h[-1] == 0  # check bubble
    assert np.all(dhdr[0] == -1)
    assert d2hdrdr.shape == (5, 3, 3)


def test_mini_bubble_point():
    "The bubble points of the MINI elements are the centroids of the elements."

    for element in [fem.TriangleMINI(), fem.TetraMINI()]:
        vertices = element.points[:-1]
        bubble = element.points[-1]
        dim = vertices.shape[1]

        assert np.allclose(bubble, vertices.mean(axis=0))

        # the gradient of the bubble is zero at its maximum
        assert np.allclose(element.gradient(bubble)[-1], 0)

        # the default (normalized) bubble is one at the bubble point
        assert np.isclose(element.function(bubble)[-1], 1)

        # the bubble is scaled by the multiplier
        element = type(element)(bubble_multiplier=1.0)
        assert np.isclose(element.function(bubble)[-1], 1 / (dim + 1) ** (dim + 1))


def test_aol():
    aol32 = fem.element.ArbitraryOrderLagrange(order=3, dim=2)
    aol23 = fem.element.ArbitraryOrderLagrange(order=2, dim=3)

    r = [-1, -1]

    h = aol32.function(r)
    dhdr = aol32.gradient(r)

    assert h[0] == 1

    r = [-1, -1, -1]

    h = aol23.function(r)
    dhdr = aol23.gradient(r)

    assert h[0] == 1


if __name__ == "__main__":
    test_vertex1()

    test_line2()
    test_line_lagrange()

    test_quad0()
    test_quad4()
    test_quad8()
    test_quad9()

    test_hex0()
    test_hex8()
    test_hex20()
    test_hex27()

    test_tri3()
    test_tri6()

    test_gradients()

    test_tri_mini()
    test_tet_mini()

    test_tet4()
    test_tet10()

    test_aol()
