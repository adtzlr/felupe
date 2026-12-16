# SPDX-License-Identifier: GPL-3.0-or-later

import warnings

import numpy as np
import pytest

import felupe as fem


def test_region():

    mesh = fem.Point()
    r = fem.RegionVertex(mesh)

    assert r.h.flags["C_CONTIGUOUS"]

    mesh = fem.Rectangle()
    r = fem.RegionQuad(mesh, uniform=True)

    assert r.h.flags["C_CONTIGUOUS"]
    assert r.dhdX.flags["C_CONTIGUOUS"]

    r.plot(off_screen=True)

    r = fem.RegionQuadBoundary(mesh)
    r = fem.RegionQuadBoundary(mesh, ensure_3d=True)
    r = fem.RegionConstantQuad(mesh)

    mesh2 = fem.mesh.convert(mesh, 2, True, False, False)
    r = fem.RegionQuadraticQuad(mesh2)
    f = fem.FieldsMixed(r)

    r = fem.RegionQuadraticQuadBoundary(mesh2, ensure_3d=True)

    assert r.h.flags["C_CONTIGUOUS"]
    assert r.dhdX.flags["C_CONTIGUOUS"]

    mesh3 = fem.mesh.convert(mesh, 2, True, True, False)
    r = fem.RegionQuad(mesh3)
    r = fem.RegionQuadraticQuad(mesh3)
    r = fem.RegionBiQuadraticQuad(mesh3)
    f = fem.FieldsMixed(r)

    r = fem.RegionBiQuadraticQuadBoundary(mesh3)

    assert r.h.flags["C_CONTIGUOUS"]
    assert r.dhdX.flags["C_CONTIGUOUS"]

    mesh.cell_type = "some_fancy_cell_type"
    with pytest.raises(NotImplementedError):
        r = fem.RegionBoundary(
            mesh, fem.Quad(), fem.GaussLegendreBoundary(order=1, dim=2)
        )

    mesh = fem.Cube()
    r = fem.RegionHexahedron(mesh)
    r = fem.RegionHexahedronBoundary(mesh)
    r = fem.RegionHexahedronBoundary(mesh, only_surface=False)
    r = fem.RegionHexahedronBoundary(mesh, mask=[0, 3])
    r = fem.RegionHexahedronBoundary(mesh, only_surface=False, mask=[0, 3])

    m = r.mesh_faces()

    assert np.allclose(m.points, mesh.points)
    assert m.cell_type == "quad"

    r = fem.RegionConstantHexahedron(mesh)

    mesh2 = fem.mesh.convert(mesh, 2, True, False, False)
    r = fem.RegionQuadraticHexahedron(mesh2)
    f = fem.FieldsMixed(r)

    r = fem.RegionQuadraticHexahedronBoundary(mesh2)

    mesh3 = fem.mesh.convert(mesh, 2, True, True, True)
    r = fem.RegionHexahedron(mesh3)
    r = fem.RegionQuadraticHexahedron(mesh3)
    r = fem.RegionTriQuadraticHexahedron(mesh3)
    f = fem.FieldsMixed(r)

    r = fem.RegionTriQuadraticHexahedronBoundary(mesh3)

    assert r.h.flags["C_CONTIGUOUS"]
    assert r.dhdX.flags["C_CONTIGUOUS"]

    mesh = fem.Cube(n=3).triangulate()
    r = fem.RegionTetraBoundary(mesh)
    r = fem.RegionTetraBoundary(mesh, only_surface=False)
    r = fem.RegionTetraBoundary(mesh, mask=mesh.x == 1)

    m = r.mesh_faces()

    assert np.allclose(m.points, mesh.points)
    assert m.cell_type == "triangle"
    assert np.isclose(r.dV.sum(), 1)
    assert np.allclose(r.normals, [[[1]], [[0]], [[0]]])

    mesh = fem.Cube(n=3).triangulate().add_midpoints_edges()
    r = fem.RegionQuadraticTetraBoundary(mesh)
    r = fem.RegionQuadraticTetraBoundary(mesh, only_surface=False)
    r = fem.RegionQuadraticTetraBoundary(mesh, mask=mesh.x == 1)

    m = r.mesh_faces()

    assert np.allclose(m.points, mesh.points)
    assert m.cell_type == "triangle6"
    assert np.isclose(r.dV.sum(), 1)
    assert np.allclose(r.normals, [[[1]], [[0]], [[0]]])

    mesh = fem.Rectangle(n=3).triangulate()
    r = fem.RegionTriangleBoundary(mesh)
    r = fem.RegionTriangleBoundary(mesh, only_surface=False)
    r = fem.RegionTriangleBoundary(mesh, ensure_3d=True)
    r = fem.RegionTriangleBoundary(mesh, mask=mesh.x == 1)

    m = r.mesh_faces()

    assert np.allclose(m.points, mesh.points)
    assert m.cell_type == "line"
    assert np.isclose(r.dV.sum(), 1)
    assert np.allclose(r.normals, [[[1]], [[0]]])

    mesh = fem.Rectangle(n=3).triangulate().add_midpoints_edges()
    r = fem.RegionQuadraticTriangleBoundary(mesh)
    r = fem.RegionQuadraticTriangleBoundary(mesh, only_surface=False)
    r = fem.RegionQuadraticTriangleBoundary(mesh, ensure_3d=True)
    r = fem.RegionQuadraticTriangleBoundary(mesh, mask=mesh.x == 1)

    m = r.mesh_faces()

    assert np.allclose(m.points, mesh.points)
    assert m.cell_type == "line3"
    assert np.isclose(r.dV.sum(), 1)
    assert np.allclose(r.normals, [[[1]], [[0]]])

    triangle = fem.Triangle()
    points = triangle.points
    cells = np.arange(3).reshape(1, -1)
    mesh = fem.Mesh(points, cells, "triangle")
    r = fem.RegionTriangle(mesh)

    mesh2 = fem.mesh.convert(mesh, 2, True, False, False)
    r = fem.RegionTriangle(mesh2)
    r = fem.RegionQuadraticTriangle(mesh2)
    f = fem.FieldsMixed(r)

    assert r.h.flags["C_CONTIGUOUS"]
    assert r.dhdX.flags["C_CONTIGUOUS"]

    tetra = fem.Tetra()
    points = tetra.points
    cells = np.arange(4).reshape(1, -1)
    mesh = fem.Mesh(points, cells, "tetra")
    r = fem.RegionTetra(mesh)

    mesh2 = fem.mesh.convert(mesh, 2, True, False, False)
    r = fem.RegionTetra(mesh2)
    r = fem.RegionQuadraticTetra(mesh2)
    f = fem.FieldsMixed(r)

    triangle = fem.TriangleMINI()
    points = triangle.points
    cells = np.arange(4).reshape(1, -1)
    mesh = fem.Mesh(points, cells, "triangle-mini")
    r = fem.RegionTriangleMINI(mesh)
    f = fem.FieldsMixed(r)

    tetra = fem.TetraMINI()
    points = tetra.points
    cells = np.arange(5).reshape(1, -1)
    mesh = fem.Mesh(points, cells, "tetra-mini")
    r = fem.RegionTetraMINI(mesh)
    f = fem.FieldsMixed(r)

    assert r.h.flags["C_CONTIGUOUS"]
    assert r.dhdX.flags["C_CONTIGUOUS"]

    order = 5
    dim = 3
    u = np.linspace(-1, 1, order + 1)
    z, y, x = np.meshgrid(u, u, u, indexing="ij")
    points = np.vstack((x.ravel(), y.ravel(), z.ravel())).T
    cells = np.arange(len(points)).reshape(1, -1)
    mesh = fem.Mesh(points, cells, "lagrange")
    r = fem.RegionLagrange(mesh, order, dim, permute=False)
    assert not np.any(r.dV <= 0)

    order = 5
    dim = 2
    mesh = fem.mesh.RectangleArbitraryOrderQuad(order=order)
    r = fem.RegionLagrange(mesh, order, dim)
    assert not np.any(r.dV <= 0)

    order = 5
    dim = 3
    mesh = fem.mesh.CubeArbitraryOrderHexahedron(order=order)
    r = fem.RegionLagrange(mesh, order, dim)
    assert not np.any(r.dV <= 0)


def test_region_negative_volumes_cells():
    "Reversed cells raise an error, which is fixed by orient_cells() (#1321)."

    mesh = fem.Rectangle()
    mesh.cells = mesh.cells[:, ::-1]

    with pytest.raises(fem.NegativeVolumeError, match="orient_cells"):
        region = fem.RegionQuad(mesh)

    # a subclass of ValueError
    with pytest.raises(ValueError):
        region = fem.RegionQuad(mesh)

    # the check may be disabled
    region = fem.RegionQuad(mesh, check_volumes=False)
    assert np.isclose(region.dV.sum(), -1)

    # the check is enabled again on reload
    with pytest.raises(fem.NegativeVolumeError):
        region.reload(check_volumes=True)

    region.reload(mesh.orient_cells())
    assert np.isclose(region.dV.sum(), 1)

    # boundary regions of reversed meshes (with inward normals) raise too
    mesh = fem.Cube(n=3)
    mesh.update(points=mesh.points * np.array([-1, 1, 1]))

    with pytest.raises(fem.NegativeVolumeError):
        fem.RegionHexahedronBoundary(mesh)

    boundary = fem.RegionHexahedronBoundary(mesh, check_volumes=False)
    normals = fem.RegionHexahedronBoundary(mesh.orient_cells()).normals
    assert np.allclose(boundary.normals, -normals)


def test_region_negative_weights():
    "Negative weights of a quadrature don't raise for correct meshes (#1320)."

    mesh = fem.Cube(n=3).triangulate()
    quadrature = fem.TetrahedronQuadrature(order=3)
    assert np.any(quadrature.weights < 0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        region = fem.RegionTetra(mesh, quadrature=quadrature)
        assert np.isclose(region.dV.sum(), 1)

    mesh = fem.Rectangle(n=3).triangulate()
    quadrature = fem.TriangleQuadrature(order=3)
    assert np.any(quadrature.weights < 0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        region = fem.RegionTriangle(mesh, quadrature=quadrature)
        assert np.isclose(region.dV.sum(), 1)

    # the normals of a boundary region don't change their sign by negative weights
    quadrature = fem.TetrahedronBoundaryQuadrature(order=3)
    assert np.any(quadrature.weights < 0)

    for mesh, region_class in [
        (fem.Cube(n=3).triangulate(), fem.RegionTetraBoundary),
        (
            fem.Cube(n=3).triangulate().add_midpoints_edges(),
            fem.RegionQuadraticTetraBoundary,
        ),
        (
            fem.Cube(n=3).triangulate().add_midpoints_volumes(),
            fem.RegionTetraMINIBoundary,
        ),
    ]:
        # the default quadratures have positive weights, i.e. positive areas
        region = region_class(mesh, mask=mesh.x == 1)
        assert np.all(region.dV > 0)

        other = region_class(mesh, quadrature=quadrature, mask=mesh.x == 1)
        assert np.any(other.dV < 0)
        assert np.isclose(other.dV.sum(), 1)
        assert np.allclose(other.normals, [[[1]], [[0]], [[0]]])
        assert np.allclose(other.dA / other.dV, other.normals)

    # reversed cells are detected, and the hint of the error fixes them
    mesh = fem.Cube(n=3).triangulate()
    mesh.update(points=mesh.points * np.array([-1, 1, 1]))
    quadrature = fem.TetrahedronQuadrature(order=3)

    with pytest.raises(fem.NegativeVolumeError, match="region.reload"):
        region = fem.RegionTetra(mesh, quadrature=quadrature)

    region = fem.RegionTetra(mesh.orient_cells(), quadrature=quadrature)
    assert np.isclose(region.dV.sum(), 1)


def test_region_distorted_cells():
    "Distorted cells raise an error without the hint of orient_cells() (#1320)."

    mesh = fem.Rectangle(n=3)
    mesh.points[4] = [0.05, 0.05]  # the center-point moved into the first cell

    with pytest.raises(fem.NegativeVolumeError) as error:
        fem.RegionQuad(mesh)

    message = str(error.value)
    assert message.startswith("Negative or zero volumes for 1 cells \n [0]")
    assert "distorted" in message
    assert "orient_cells" not in message

    # orient_cells() doesn't fix a distorted cell
    with pytest.raises(fem.NegativeVolumeError, match="distorted"):
        mesh.orient_cells()

    # degenerated cells (zero volumes) raise too
    mesh = fem.Rectangle(n=3)
    mesh.points[[1, 4, 7]] = mesh.points[[0, 3, 6]]

    with pytest.raises(fem.NegativeVolumeError, match="distorted"):
        fem.RegionQuad(mesh)

    with np.errstate(divide="ignore", invalid="ignore"):
        region = fem.RegionQuad(mesh, check_volumes=False)


def test_region_dual_no_check():
    "Dual regions (without gradients, all points at zero) are not checked (#1321)."

    regions = [
        fem.RegionQuad(fem.Rectangle(n=3)),
        fem.RegionQuadraticQuad(fem.Rectangle(n=3).add_midpoints_edges()),
        fem.RegionHexahedron(fem.Cube(n=3)),
        fem.RegionQuadraticHexahedron(fem.Cube(n=3).add_midpoints_edges()),
        fem.RegionTriQuadraticHexahedron(
            fem.Cube(n=3)
            .add_midpoints_edges()
            .add_midpoints_faces()
            .add_midpoints_volumes()
        ),
        fem.RegionQuadraticTetra(fem.Cube(n=3).triangulate().add_midpoints_edges()),
        fem.RegionQuadraticTriangle(
            fem.Rectangle(n=3).triangulate().add_midpoints_edges()
        ),
        fem.RegionTetraMINI(fem.Cube(n=3).triangulate().add_midpoints_volumes()),
        fem.RegionTriangleMINI(fem.Rectangle(n=3).triangulate().add_midpoints_faces()),
    ]

    for region in regions:
        field = fem.FieldsMixed(region, n=3)

        for f in field.fields[1:]:
            assert not f.region.evaluate_gradient


def test_container_warning():

    mesh = fem.MeshContainer([fem.Rectangle()])
    element = fem.Quad()
    quadrature = fem.GaussLegendre(order=1, dim=2)
    with pytest.raises(TypeError):
        region = fem.Region(mesh, element, quadrature)

    mesh = fem.MeshContainer([fem.Rectangle()])
    with pytest.raises(TypeError):
        region = fem.RegionQuad(mesh)

    mesh = fem.MeshContainer([fem.Rectangle().add_midpoints_edges()])
    with pytest.raises(TypeError):
        region = fem.RegionQuadraticQuad(mesh)

    mesh = fem.MeshContainer([fem.Rectangle().triangulate()])
    with pytest.raises(TypeError):
        region = fem.RegionTriangle(mesh)

    mesh = fem.MeshContainer([fem.Cube()])
    with pytest.raises(TypeError):
        region = fem.RegionHexahedron(mesh)

    mesh = fem.MeshContainer([fem.Cube().add_midpoints_edges()])
    with pytest.raises(TypeError):
        region = fem.RegionQuadraticHexahedron(mesh)

    mesh = fem.MeshContainer([fem.Cube().triangulate()])
    with pytest.raises(TypeError):
        region = fem.RegionTetra(mesh)


def test_region_boundary_reload():
    "The quantities of a boundary region are kept by copy, astype and reload."

    for mesh, region_class in [
        (fem.Cube(n=3), fem.RegionHexahedronBoundary),
        (fem.Cube(n=3).triangulate(), fem.RegionTetraBoundary),
        (
            fem.Cube(n=3).triangulate().add_midpoints_edges(),
            fem.RegionQuadraticTetraBoundary,
        ),
        (
            fem.Cube(n=3).triangulate().add_midpoints_volumes(),
            fem.RegionTetraMINIBoundary,
        ),
        (fem.Rectangle(n=4), fem.RegionQuadBoundary),
        (fem.Rectangle(n=4).triangulate(), fem.RegionTriangleBoundary),
        (
            fem.Rectangle(n=4).triangulate().add_midpoints_edges(),
            fem.RegionQuadraticTriangleBoundary,
        ),
        (
            fem.Rectangle(n=4).triangulate().add_midpoints_faces(),
            fem.RegionTriangleMINIBoundary,
        ),
    ]:
        mask = mesh.points[:, 0] == 1
        region = region_class(mesh, mask=mask)

        dV = region.dV.sum()
        dA = region.dA.copy()
        normals = region.normals.copy()
        tangents = [tangent.copy() for tangent in region.tangents]

        for other in [
            region.copy(),
            region.astype(np.float64),
            region.astype(np.float32),
        ]:
            assert np.isclose(other.dV.sum(), dV)
            assert np.allclose(other.dA, dA)
            assert np.allclose(other.normals, normals)
            assert np.allclose(other.dA / other.dV, other.normals)

        region.reload()

        assert np.isclose(region.dV.sum(), dV)
        assert np.allclose(region.dA, dA)
        assert np.allclose(region.normals, normals)
        assert all(np.allclose(new, old) for new, old in zip(region.tangents, tangents))
        assert np.allclose(region.dA / region.dV, region.normals)

    # a pressure of one on the face x=1 of a unit cube integrates to a force of -1
    def force(region):
        field = fem.FieldContainer([fem.Field(region, dim=3)])
        vector = fem.SolidBodyPressure(field, pressure=1.0).assemble.vector().toarray()
        return vector.reshape(-1, 3).sum(axis=0)

    for mesh, region_class in [
        (fem.Cube(n=3), fem.RegionHexahedronBoundary),
        (fem.Cube(n=3).triangulate(), fem.RegionTetraBoundary),
        (
            fem.Cube(n=3).triangulate().add_midpoints_edges(),
            fem.RegionQuadraticTetraBoundary,
        ),
        (
            fem.Cube(n=3).triangulate().add_midpoints_volumes(),
            fem.RegionTetraMINIBoundary,
        ),
    ]:
        region = region_class(mesh, mask=mesh.points[:, 0] == 1)
        reference = force(region)

        assert np.allclose(reference, [-1.0, 0.0, 0.0])
        assert np.allclose(force(region.copy()), reference)
        assert np.allclose(force(region.astype(np.float32)), reference)

        region.reload()

        assert np.allclose(force(region), reference)


def test_region_boundary_mini():
    """The gradients of the boundary regions of MINI elements contain the bubble, i.e.
    they are equal to the gradients of the regions at the points of the faces."""

    for mesh, region_class, boundary_class, linear_class, quadrature in [
        (
            fem.Cube(n=3).triangulate().add_midpoints_volumes(),
            fem.RegionTetraMINI,
            fem.RegionTetraMINIBoundary,
            fem.RegionTetraBoundary,
            fem.TetrahedronBoundaryQuadrature(order=2),
        ),
        (
            fem.Rectangle(n=3).triangulate().add_midpoints_faces(),
            fem.RegionTriangleMINI,
            fem.RegionTriangleMINIBoundary,
            fem.RegionTriangleBoundary,
            fem.TriangleBoundaryQuadrature(order=2),
        ),
    ]:
        dim = mesh.dim
        values = np.random.default_rng(0).random((mesh.npoints, dim))

        # the rotated cells of the last face of each cell are the cells of the mesh
        region = region_class(mesh, quadrature=quadrature)
        boundary = boundary_class(mesh, only_surface=False)
        linear = linear_class(mesh, quadrature=quadrature, only_surface=False)

        grad = fem.Field(region, dim=dim, values=values).grad()
        grad_boundary = fem.Field(boundary, dim=dim, values=values).grad()
        grad_linear = fem.Field(linear, dim=dim, values=values).grad()

        shape = (*grad.shape, dim + 1)
        assert np.allclose(grad_boundary.reshape(shape)[..., -1], grad)
        assert not np.allclose(grad_linear, grad_boundary)

        # the bubble doesn't change the faces
        assert np.allclose(boundary.dA, linear.dA)
        assert np.allclose(boundary.normals, linear.normals)
        assert boundary.mesh.cells.shape[1] == dim + 2
        assert linear.mesh.cells.shape[1] == dim + 1


def test_region_mini_geometry():
    """The geometry of a MINI element is interpolated by its linear shape functions,
    i.e. the geometric gradients don't depend on the coordinates of the bubble points
    and the regions are invariant w.r.t. a translation of the mesh."""

    for mesh, region_class, linear_class, cell_type in [
        (
            fem.Cube(n=3).triangulate(),
            fem.RegionTetraMINI,
            fem.RegionTetra,
            "tetra5",
        ),
        (
            fem.Rectangle(n=3).triangulate(),
            fem.RegionTriangleMINI,
            fem.RegionTriangle,
            "triangle4",
        ),
    ]:
        if mesh.cell_type == "tetra":
            mesh_mini = mesh.add_midpoints_volumes(cell_type=cell_type)
        else:
            mesh_mini = mesh.add_midpoints_faces(cell_type=cell_type)

        region = region_class(mesh_mini)
        linear = linear_class(mesh, quadrature=region.quadrature)

        assert np.allclose(region.dXdr, linear.dXdr)
        assert np.allclose(region.dV, linear.dV)
        assert np.allclose(region.dhdX[:-1], linear.dhdX)

        # the bubble points don't change the geometry
        mesh_moved = mesh_mini.copy()
        mesh_moved.points[mesh.npoints :] += 0.1
        region_moved = region_class(mesh_moved)

        assert np.allclose(region_moved.dhdX, region.dhdX)

        # translation of the mesh (a NegativeVolumeError was raised before)
        mesh_translated = mesh_mini.copy()
        mesh_translated.points += 100.0
        region_translated = region_class(mesh_translated)

        assert np.allclose(region_translated.dhdX, region.dhdX)
        assert np.allclose(region_translated.dV, region.dV)

        # the boundary regions
        boundary = region_class.__name__.replace("MINI", "MINIBoundary")
        boundary_class = getattr(fem, boundary)
        dA = boundary_class(mesh_mini).dA
        dA_translated = boundary_class(mesh_translated).dA

        assert np.allclose(dA_translated, dA)

        # the orientation of the cells
        mesh_oriented = mesh_translated.orient_cells()

        assert np.allclose(mesh_oriented.cells, mesh_translated.cells)

        # the hessian (the second derivative of the geometry is zero)
        region_hess = region_class(mesh_mini, hess=True)
        linear_hess = linear_class(mesh, quadrature=region.quadrature, hess=True)

        assert np.allclose(region_hess.d2hdXdX[:-1], linear_hess.d2hdXdX)
        assert np.allclose(
            region_hess.d2hdXdX[-1],
            np.einsum(
                "IJqc,IKqc,JLqc->KLqc",
                region_hess.d2hdrdr[-1],
                region_hess.drdX,
                region_hess.drdX,
            ),
        )


def test_region_quadratic_hessian():
    "The hessians of quadratic fields are exact on straight-sided quadratic cells."

    for region in [
        fem.RegionQuadraticTriangle(
            fem.Rectangle(n=3).triangulate().add_midpoints_edges(), hess=True
        ),
        fem.RegionQuadraticTetra(
            fem.Cube(n=3).triangulate().add_midpoints_edges(), hess=True
        ),
        fem.RegionQuadraticHexahedron(fem.Cube(n=3).add_midpoints_edges(), hess=True),
    ]:
        X = region.mesh.points
        dim = X.shape[1]

        # u = X_0² + X_0 X_1 (+ X_1 X_2)
        values = X[:, 0] ** 2 + X[:, 0] * X[:, 1]
        expected = np.zeros((dim, dim))
        expected[0, 0] = 2
        expected[0, 1] = expected[1, 0] = 1

        if dim == 3:
            values += X[:, 1] * X[:, 2]
            expected[1, 2] = expected[2, 1] = 1

        field = fem.Field(region, dim=1, values=values.reshape(-1, 1))
        hess = field.hess()

        assert hess.shape[:3] == (1, dim, dim)
        assert np.allclose(hess[0], expected.reshape(dim, dim, 1, 1))


def test_region_mini_bubble_multiplier():
    """The regions take the default multiplier of the elements. The results don't
    depend on the multiplier, only the values at the bubble points."""

    for mesh, Region, Element in [
        (
            fem.Rectangle(n=3).triangulate().add_midpoints_faces(),
            fem.RegionTriangleMINI,
            fem.TriangleMINI,
        ),
        (
            fem.Cube(n=3).triangulate().add_midpoints_volumes(),
            fem.RegionTetraMINI,
            fem.TetraMINI,
        ),
    ]:
        default = Element().bubble_multiplier
        assert Region(mesh).element.bubble_multiplier == default

        Boundary = getattr(fem, Region.__name__.replace("MINI", "MINIBoundary"))
        assert Boundary(mesh).element.bubble_multiplier == default
        assert Boundary(mesh, bubble_multiplier=1.0).element.bubble_multiplier == 1.0

        results = []
        for multiplier in [None, 1.0]:
            region = Region(mesh, bubble_multiplier=multiplier)
            field = fem.FieldsMixed(region, n=3, planestrain=mesh.dim == 2)
            boundaries = fem.dof.uniaxial(field, clamped=True, move=0.2)
            umat = fem.NearlyIncompressible(fem.NeoHooke(mu=1), bulk=5000)
            solid = fem.SolidBody(umat, field)
            fem.Job([fem.Step([solid], boundaries=boundaries)]).evaluate(verbose=0)

            force = solid.assemble.vector().toarray().ravel()
            dof1 = boundaries["move"].points * field[0].dim
            results.append((force[dof1].sum(), field[0].values.copy()))

        assert np.isclose(results[0][0], results[1][0])

        # the values at the bubble points are scaled by the inverse multiplier
        nbubbles = mesh.ncells
        bubbles = [values[-nbubbles:] for _, values in results]
        assert np.allclose(bubbles[0] * default, bubbles[1])


def test_region_templates_class_attributes():
    # the cell type, the element and the default quadrature of the templates are
    # available without a region
    hexahedron = fem.Cube(n=3)
    quad = fem.Rectangle(n=3)
    triangle = quad.triangulate()
    tetra = hexahedron.triangulate()

    meshes = {
        fem.RegionConstantQuad: quad,
        fem.RegionQuad: quad,
        fem.RegionQuadraticQuad: quad.add_midpoints_edges(),
        fem.RegionBiQuadraticQuad: quad.add_midpoints_edges().add_midpoints_faces(),
        fem.RegionQuadBoundary: quad,
        fem.RegionQuadraticQuadBoundary: quad.add_midpoints_edges(),
        fem.RegionBiQuadraticQuadBoundary: (
            quad.add_midpoints_edges().add_midpoints_faces()
        ),
        fem.RegionConstantHexahedron: hexahedron,
        fem.RegionHexahedron: hexahedron,
        fem.RegionHexahedronBoundary: hexahedron,
        fem.RegionQuadraticHexahedron: hexahedron.add_midpoints_edges(),
        fem.RegionQuadraticHexahedronBoundary: hexahedron.add_midpoints_edges(),
        fem.RegionTriQuadraticHexahedron: hexahedron.add_midpoints_edges()
        .add_midpoints_faces()
        .add_midpoints_volumes(),
        fem.RegionTriQuadraticHexahedronBoundary: hexahedron.add_midpoints_edges()
        .add_midpoints_faces()
        .add_midpoints_volumes(),
        fem.RegionTriangle: triangle,
        fem.RegionTetra: tetra,
        fem.RegionTriangleBoundary: triangle,
        fem.RegionTetraBoundary: tetra,
        fem.RegionTriangleMINI: triangle.add_midpoints_faces(),
        fem.RegionTetraMINI: tetra.add_midpoints_volumes(),
        fem.RegionTriangleMINIBoundary: triangle.add_midpoints_faces(),
        fem.RegionTetraMINIBoundary: tetra.add_midpoints_volumes(),
        fem.RegionQuadraticTriangle: triangle.add_midpoints_edges(),
        fem.RegionQuadraticTriangleBoundary: triangle.add_midpoints_edges(),
        fem.RegionQuadraticTetra: tetra.add_midpoints_edges(),
        fem.RegionQuadraticTetraBoundary: tetra.add_midpoints_edges(),
        fem.RegionVertex: fem.mesh.Point(),
        fem.RegionTruss: fem.mesh.Line(n=3),
    }

    for Region, mesh in meshes.items():
        element = Region.Element()
        quadrature = Region.Quadrature()

        assert isinstance(element, fem.Element)
        assert element.cell_type == Region.cell_type

        # new instances of the default quadrature
        assert Region.Quadrature() is not quadrature

        # a region with the default quadrature
        region = Region(mesh)
        assert isinstance(region.element, Region.Element)
        assert type(region.quadrature) is type(quadrature)
        assert np.allclose(region.quadrature.points, quadrature.points)
        assert np.allclose(region.quadrature.weights, quadrature.weights)

        # a given quadrature is used
        region = Region(mesh, quadrature=quadrature)
        assert region.quadrature is quadrature

    # the bubble-multiplier of the MINI-elements
    element = fem.RegionTriangleMINI.Element(bubble_multiplier=0.5)
    assert element.bubble_multiplier == 0.5

    region = fem.RegionTetraMINI(tetra.add_midpoints_volumes(), bubble_multiplier=0.5)
    assert region.element.bubble_multiplier == 0.5


if __name__ == "__main__":
    test_region()
    test_region_negative_volumes_cells()
    test_region_negative_weights()
    test_region_distorted_cells()
    test_region_dual_no_check()
    test_container_warning()
    test_region_boundary_reload()
    test_region_boundary_mini()
    test_region_templates_class_attributes()
