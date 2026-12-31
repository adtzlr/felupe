# SPDX-License-Identifier: GPL-3.0-or-later

import pathlib
import tempfile
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import felupe as fem


def test_meshes(tmp_path):
    m = fem.Mesh(
        points=np.array(
            [
                [0, 0],
                [1, 0],
                [0, 1],
            ]
        ),
        cells=np.array([[0, 1, 2]]),
        cell_type="triangle",
    )

    n = m.copy()
    n.update(points=m.points, cells=m.cells, cell_type="my-fancy-cell-type")

    assert n.cell_type == "my-fancy-cell-type"

    fem.mesh.convert(m, order=0)
    fem.mesh.convert(m, order=0, calc_points=True)
    fem.mesh.convert(m, order=2)
    fem.mesh.convert(m, order=2, calc_midfaces=True)
    m.convert(order=2)

    m = fem.Mesh(
        points=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        cells=np.array([[0, 1, 2, 3]]),
        cell_type="tetra",
    )

    m.dual()
    fem.mesh.dual(m, disconnect=False, calc_points=False)
    fem.mesh.dual(m, disconnect=False, calc_points=True)
    fem.mesh.dual(m, disconnect=True, calc_points=False)
    fem.mesh.dual(m, disconnect=True, calc_points=True)

    rect = fem.Rectangle(n=5).add_midpoints_edges()
    rect_dual = rect.dual(points_per_cell=1, disconnect=False)
    assert rect_dual.npoints == 19

    fem.mesh.convert(m, order=0)
    fem.mesh.convert(m, order=0, calc_points=True)
    fem.mesh.convert(m, order=2)
    fem.mesh.convert(m, order=2, calc_midfaces=True)

    m = fem.mesh.Line(n=5)
    assert m.points.shape == (5, 1)
    assert m.cells.shape == (4, 2)

    mr = fem.mesh.revolve(m, n=11, phi=180, axis=2)
    mr = m.revolve(n=11, phi=180, axis=2)
    assert mr.ncells == 4 * 10

    m = fem.Rectangle(a=(-1.2, -2), b=(2, 3.1), n=(4, 9))
    assert m.points.shape == (4 * 9, 2)
    assert m.cells.shape == (3 * 8, 4)

    fem.mesh.convert(m, order=0)
    fem.mesh.convert(m, order=0, calc_points=True)
    fem.mesh.convert(m, order=2)
    fem.mesh.convert(m, order=2, calc_midfaces=True)

    mm = m.copy()
    mm.cell_type = "fancy"

    with pytest.raises(NotImplementedError):
        fem.mesh.convert(mm, order=2)

    with pytest.raises(NotImplementedError):
        fem.mesh.convert(m, order=1)

    mr1 = fem.mesh.revolve(m, n=11, phi=180, axis=0)
    fem.mesh.revolve(m.points, m.cells, m.cell_type, n=11, phi=180, axis=0)
    fem.mesh.revolve(m.points, m.cells, m.cell_type, n=11, phi=360, axis=0)

    mr2 = fem.mesh.revolve(m, phi=np.linspace(0, 180, 11), axis=0)

    assert np.allclose(mr1.points, mr2.points)

    fem.mesh.revolve(m.points, m.cells, m.cell_type, n=11, phi=361, axis=0)

    fem.mesh.expand(m.points, m.cells, m.cell_type)
    fem.mesh.expand(m.points, m.cells, cell_type=m.cell_type)
    fem.mesh.expand(m.points, cells=m.cells, cell_type=m.cell_type)
    fem.mesh.expand(points=m.points, cells=m.cells, cell_type=m.cell_type)
    fem.mesh.expand(m)
    m.expand()

    me1 = fem.mesh.expand(m, n=3, z=1)
    me2 = fem.mesh.expand(m, n=3, z=1.0)
    me3 = fem.mesh.expand(m, z=np.linspace(0, 1, 3))

    assert np.allclose(me1.points, me2.points)
    assert np.allclose(me2.points, me3.points)

    m = fem.Cube(a=(-1, -2, -0.5), b=(2, 3.1, 1), n=(4, 9, 5))
    assert m.points.shape == (4 * 9 * 5, 3)
    assert m.cells.shape == (3 * 8 * 4, 8)

    fem.mesh.convert(m, order=2, calc_midfaces=True, calc_midvolumes=True)

    with pytest.raises(KeyError):
        fem.mesh.expand(m.points, m.cells, m.cell_type)

    with pytest.raises(KeyError):
        fem.mesh.revolve(m.points, m.cells, m.cell_type)

    m.flip()
    fem.mesh.flip(m, mask=[0, 1])

    fem.mesh.convert(m, order=2, calc_midfaces=True, calc_midvolumes=True)

    fem.mesh.rotate(m, angle_deg=10, axis=0, center=None)
    fem.mesh.rotate(m.points, m.cells, m.cell_type, angle_deg=10, axis=0, center=None)
    fem.mesh.rotate(m, angle_deg=10, axis=1, center=[0, 0, 0])
    m.rotate(angle_deg=10, axis=0, center=None)

    fem.mesh.translate(m, move=1, axis=1)
    fem.mesh.translate(m.points, m.cells, m.cell_type, move=1, axis=1)
    fem.mesh.translate(m, move=1, axis=1)
    m.translate(move=1, axis=1)

    fem.mesh.CubeArbitraryOrderHexahedron()
    fem.mesh.RectangleArbitraryOrderQuad()

    m = fem.Rectangle(n=5)
    m.points = np.vstack((m.points, [10, 10]))
    assert m.points.shape == (26, 2)
    assert m.cells.shape == (16, 4)

    m_dg = m.disconnect()
    assert m_dg.dim == m.dim
    assert m_dg.npoints == m.cells.size

    m_dg = m.disconnect(points_per_cell=2, calc_points=False)
    assert np.allclose(m_dg.points, 0)
    assert m_dg.npoints == m.ncells * 2
    assert m_dg.cell_type is None

    fem.mesh.sweep(m)
    fem.mesh.sweep(m.points, m.cells, m.cell_type, decimals=4)
    m.sweep()

    fem.mesh.merge_duplicate_points(m)
    fem.mesh.merge_duplicate_points(m.points, m.cells, m.cell_type, decimals=4)
    m.merge_duplicate_points()

    fem.mesh.merge_duplicate_cells(m)
    m.merge_duplicate_cells()

    m.as_meshio(point_data={"data": m.points}, cell_data={"cell_data": [m.cells[:, 0]]})
    m.save(tmp_path / "mesh.vtk")

    m.cell_type = None
    with pytest.raises(Exception):
        m.save(tmp_path / "mesh.vtk")

    other_mesh = m.copy()
    other_mesh.update(cells=m.cells[:3])
    mask = m.cells_in(other_mesh)
    assert mask.sum() == 3

    other_mesh = m.translate(1e-6, axis=0)
    other_mesh.update(cells=m.cells[:3])

    with pytest.raises(ValueError):
        m.cells_in(other_mesh, decimals=1)

    with pytest.raises(ValueError):
        m.cells_in(other_mesh, decimals=8)


def test_mirror():
    for kwargs in [
        dict(axis=None, normal=[1, 0, 0]),
        dict(axis=None, normal=[1, 1, 0]),
        dict(axis=None, normal=[1, 1, 1]),
        dict(axis=None, normal=[-1, 1, 0]),
        dict(axis=None, normal=[1, -5, -3]),
        dict(axis=0, normal=[]),
        dict(axis=1, normal=[]),
        dict(axis=2, normal=[]),
    ]:
        axis = kwargs["axis"]

        if axis is None or axis < 1:
            m = fem.mesh.Line()
            r = fem.Region(m, fem.Line(), fem.GaussLegendre(1, 1))
            n = fem.mesh.mirror(m, **kwargs)
            n = m.mirror(**kwargs)
            s = fem.Region(n, fem.Line(), fem.GaussLegendre(1, 1))
            assert np.isclose(r.dV.sum(), s.dV.sum())

        if axis is None or axis < 2:
            m = fem.Rectangle()
            r = fem.RegionQuad(m)
            n = fem.mesh.mirror(m, **kwargs)
            s = fem.RegionQuad(n)
            assert np.isclose(r.dV.sum(), s.dV.sum())

            m = fem.Mesh(
                points=np.array(
                    [
                        [0, 0],
                        [1, 0],
                        [0, 1],
                    ]
                ),
                cells=np.array([[0, 1, 2]]),
                cell_type="triangle",
            )
            r = fem.RegionTriangle(m)
            n = fem.mesh.mirror(m, **kwargs)
            s = fem.RegionTriangle(n)
            assert np.isclose(r.dV.sum(), s.dV.sum())

        m = fem.Cube()
        m.x, m.y, m.z
        r = fem.RegionHexahedron(m)
        n = fem.mesh.mirror(m, **kwargs)
        s = fem.RegionHexahedron(n)
        assert np.isclose(r.dV.sum(), s.dV.sum())

        m = fem.Mesh(
            points=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            cells=np.array([[0, 1, 2, 3]]),
            cell_type="tetra",
        )
        r = fem.RegionTetra(m)
        n = fem.mesh.mirror(m, **kwargs)
        s = fem.RegionTetra(n)
        assert np.isclose(r.dV.sum(), s.dV.sum())


def test_triangulate():
    m = fem.Rectangle(n=3)
    n = fem.mesh.triangulate(m)
    n = m.triangulate()

    rm = fem.RegionQuad(m)
    rn = fem.RegionTriangle(n)

    assert np.isclose(rm.dV.sum(), rn.dV.sum())

    for mode in [0, 3]:
        m = fem.Cube(n=3)
        n = fem.mesh.triangulate(m, mode=mode)

        rm = fem.RegionHexahedron(m)
        rn = fem.RegionTetra(n)

        assert np.isclose(rm.dV.sum(), rn.dV.sum())

    with pytest.raises(NotImplementedError):
        n = fem.mesh.triangulate(m, mode=-1)


def test_runouts():
    m = fem.Rectangle(n=3)

    n = m.add_runouts(values=[0.0], axis=0, centerpoint=[0, 0])
    n = fem.mesh.runouts(m, values=[0.0], axis=0, centerpoint=[0, 0])
    assert n.points[:, 1].max() == m.points[:, 1].max()

    n = fem.mesh.runouts(m, values=[0.1], axis=0, centerpoint=[0, 0])
    assert n.points[:, 1].max() == m.points[:, 1].max() * 1.1

    mask = np.zeros(m.npoints, dtype=bool)
    n = fem.mesh.runouts(m, values=[0.1], axis=0, centerpoint=[0, 0], mask=mask)
    assert n.points[:, 1].max() == m.points[:, 1].max()

    x = [0.5, 0.5]
    n = fem.mesh.runouts(m, values=[0.1], axis=0, centerpoint=x)
    assert (n.points - x)[:, 1].min() == (m.points - x)[:, 1].min() * 1.1
    assert (n.points - x)[:, 1].max() == (m.points - x)[:, 1].max() * 1.1

    n = fem.mesh.runouts(m, values=[0.1], axis=0, centerpoint=x, normalize=True)
    assert (n.points - x)[:, 1].min() == (m.points - x)[:, 1].min()
    assert (n.points - x)[:, 1].max() == (m.points - x)[:, 1].max()


def test_concatenate_stack():
    m = fem.Rectangle(n=3)

    n = fem.mesh.concatenate([m, m, m])

    assert n.npoints == 3 * m.npoints
    assert n.ncells == 3 * m.ncells

    p = fem.mesh.stack([m, m, m])

    assert m.npoints == p.npoints
    assert n.ncells == p.ncells


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32])
def test_merge_duplicate_points(dtype):
    left = fem.Rectangle(n=3)
    right = fem.Rectangle(a=(1, 0), b=(2, 1), n=3)
    mesh = fem.MeshContainer([left, right]).stack()
    mesh.cells = mesh.cells.astype(dtype)

    merged = mesh.merge_duplicate_points()

    assert merged.npoints == mesh.npoints - 3  # shared edge
    assert merged.cells.shape == mesh.cells.shape
    assert merged.cells.dtype == mesh.cells.dtype
    assert np.array_equal(merged.points[merged.cells], mesh.points[mesh.cells])


def test_grid():
    m = fem.Rectangle(b=(10, 3), n=(4, 5))

    x = np.linspace(0, 10, 4)
    y = np.linspace(0, 3, 5)
    n = fem.mesh.Grid(x, y)

    assert np.allclose(m.points, n.points)
    assert np.allclose(m.cells, n.cells)


def test_grid_1d():
    m = fem.mesh.Line(b=10, n=6)

    x = np.linspace(0, 10, 6)
    n = fem.mesh.Grid(x)

    assert np.allclose(m.points, n.points)
    assert np.allclose(m.cells, n.cells)


def test_container():
    mesh_1 = fem.Rectangle()
    mesh_2 = fem.Rectangle(a=(1, 0), b=(2, 1))
    mesh_3 = fem.mesh.triangulate(fem.Rectangle(a=(2, 0), b=(3, 1)))

    for merge in [False, True]:
        container = fem.MeshContainer([mesh_1, mesh_2], merge=merge)

    mesh_1
    container

    print(mesh_1)
    print(container)

    assert container.points.shape[1] == container.dim

    container.append(mesh_3)
    print(container.as_meshio())

    with pytest.raises(TypeError):
        container.stack()

    m_1 = container.pop(0)

    assert m_1.ncells == 1
    assert len(container.cells()) == 2

    print(container.copy())

    container += mesh_1
    container[2]

    for combined in [False, True]:
        print(container.as_meshio(combined=combined))

    container_2 = fem.MeshContainer.from_unstructured_grid(
        mesh_1.as_unstructured_grid(), dim=2
    )

    assert np.allclose(container_2[0].points, mesh_1.points)
    assert np.allclose(container_2[0].cells, mesh_1.cells)

    mesh = container.as_vertex_mesh()

    assert mesh.cells.shape[1] == 1


def test_read(filename="tests/mesh.bdf"):
    mesh = fem.mesh.read(filename=filename, dim=2)[0]
    assert mesh.dim == 2

    mesh = fem.mesh.read(filename=filename, dim=None)[0]
    assert mesh.dim == 3

    mesh = fem.mesh.read(filename=filename, cellblock=0)[0]
    assert mesh.dim == 3


def test_read_nocells(filename="tests/mesh_no-cells.bdf"):
    mesh = fem.mesh.read(filename=filename, dim=2)
    assert mesh[0].dim == 2
    assert mesh[0].ncells == 0
    assert mesh[0].cells.shape == (0, 0)

    mesh = fem.mesh.read(filename=filename, dim=None)
    assert mesh[0].dim == 3
    assert mesh[0].ncells == 0
    assert mesh[0].cells.shape == (0, 0)


def test_mesh_methods():
    mesh = fem.Cube()

    m = mesh.collect_edges()
    assert isinstance(m, fem.Mesh)

    m = mesh.collect_faces()
    assert isinstance(m, fem.Mesh)

    m = mesh.collect_volumes()
    assert isinstance(m, fem.Mesh)

    m = mesh.add_midpoints_edges()
    assert isinstance(m, fem.Mesh)

    m = mesh.add_midpoints_faces()
    assert isinstance(m, fem.Mesh)

    m = mesh.add_midpoints_volumes()
    assert isinstance(m, fem.Mesh)


def test_mesh_midpoints_volumes():
    "The midpoints on the volumes are the centroids of the cells."

    for mesh in [
        fem.Cube(n=3).triangulate(),
        fem.Cube(n=3).triangulate().add_midpoints_edges(),
        fem.Cube(n=3),
        fem.Cube(n=3).add_midpoints_edges(),
    ]:
        vertices = {"tetra": 4, "tetra10": 4, "hexahedron": 8, "hexahedron20": 8}
        n = vertices[mesh.cell_type]
        centroids = mesh.points[mesh.cells[:, :n]].mean(axis=1)

        points, cells, cell_type = fem.mesh.collect_volumes(
            mesh.points, mesh.cells, mesh.cell_type
        )
        assert np.allclose(points, centroids)
        assert np.allclose(mesh.collect_volumes().points, centroids)

        mesh_new = mesh.add_midpoints_volumes()
        assert np.allclose(mesh_new.points[mesh_new.cells[:, -1]], centroids)

    # the bubble points of a tetra-MINI mesh are not located on the boundary
    mesh = fem.Cube(n=3).triangulate().add_midpoints_volumes()
    bubbles = mesh.points[mesh.cells[:, -1]]
    assert np.all(bubbles > 0) and np.all(bubbles < 1)


def test_mesh_fill_between():
    # 2d
    phi = np.linspace(1, 0.5, 11) * np.pi / 2

    line = fem.mesh.Line(n=11)
    bottom = line.copy(points=0.5 * np.vstack([np.cos(phi), np.sin(phi)]).T)
    top = line.copy(points=np.vstack([np.linspace(0, 1, 11), np.linspace(1, 1, 11)]).T)

    face1 = bottom.fill_between(top, n=5)
    face2 = fem.mesh.fill_between(bottom, top, n=5)

    assert np.allclose(face1.points, face2.points)

    region = fem.RegionQuad(face1)

    assert np.all(region.dV > 0)

    # 3d
    face = fem.Rectangle(n=(6, 7))

    bottom = face.copy()
    top = face.copy()

    bottom.points = np.hstack([face.points, np.zeros((face.npoints, 1))])
    top.points = np.hstack([face.points, np.ones((face.npoints, 1))])
    top.points[:, 2] += np.random.rand(top.npoints) / 10

    solid1 = bottom.fill_between(top, n=5)
    solid2 = fem.mesh.fill_between(bottom, top, n=5)

    assert np.allclose(solid1.points, solid2.points)

    region = fem.RegionHexahedron(solid1)

    assert np.all(region.dV > 0)

    # line-meshes embedded in 3d-space give a quad-mesh embedded in 3d-space
    line = fem.mesh.Line(n=3).expand(n=0).expand(n=0)
    surface = line.fill_between(line.translate(1, axis=1), n=3)
    assert surface.cell_type == "quad" and surface.dim == 3

    # errors (#1325)
    rect = fem.Rectangle(n=3)

    with pytest.raises(ValueError, match="quad-meshes embedded in 3d-space"):
        fem.mesh.fill_between(rect, rect.translate(1, axis=1), n=3)  # 2d-space

    with pytest.raises(ValueError, match="2d- and 3d-space"):
        fem.mesh.fill_between(line.copy(points=line.points[:, :2]), line, n=3)

    with pytest.raises(ValueError, match="equal number of points"):
        fem.mesh.fill_between(bottom, fem.Rectangle(n=3).expand(n=0), n=3)

    with pytest.raises(NotImplementedError):
        fem.mesh.fill_between(bottom.triangulate(), top.triangulate(), n=3)


def test_mesh_extrude():
    # straight path: equal to expand
    rect = fem.Rectangle(n=(4, 5))
    path = fem.mesh.Line(b=2, n=7)
    path.update(points=np.pad(path.points, ((0, 0), (2, 0))))

    cube = fem.mesh.extrude(rect.expand(n=1), path)
    assert np.allclose(cube.points, rect.expand(n=7, z=2).points)
    assert np.all(fem.RegionHexahedron(cube).dV > 0)

    # helix with a tilted section, the angle to the path is preserved
    phi = np.linspace(0, 4 * np.pi, 81)
    helix = np.vstack([3 * np.cos(phi), 3 * np.sin(phi), phi / 2]).T
    path = fem.mesh.Line(n=81)
    path.update(points=helix)

    section = (
        fem.Circle(radius=0.5, n=4)
        .expand(n=1)
        .rotate(90, axis=0)
        .rotate(15, axis=2)
        .translate(3, axis=0)
    )

    mesh1 = fem.mesh.extrude(section, path)
    mesh2 = section.extrude(path)
    mesh3 = section.extrude(helix)

    assert isinstance(mesh2, fem.Mesh)
    assert mesh1.cell_type == "hexahedron"
    assert mesh1.npoints == section.npoints * 81
    assert mesh1.ncells == section.ncells * 80
    assert np.allclose(mesh1.points, mesh2.points)
    assert np.allclose(mesh1.points, mesh3.points)
    assert np.all(fem.RegionHexahedron(mesh1).dV > 0)

    def normal(points):
        return np.linalg.svd(points - points.mean(axis=0))[2][-1]

    def angle(points, tangent):
        return np.arccos(abs(normal(points) @ tangent / np.linalg.norm(tangent)))

    first = mesh1.points[: section.npoints]
    last = mesh1.points[-section.npoints :]
    assert np.isclose(
        angle(first, helix[1] - helix[0]), angle(last, helix[-1] - helix[-2])
    )

    # section size is preserved (rigid transport)
    assert np.isclose(np.ptp(first, axis=0) @ [0, 0, 1], np.ptp(section.z))
    assert np.allclose(
        np.linalg.norm(first - first.mean(axis=0), axis=1),
        np.linalg.norm(last - last.mean(axis=0), axis=1),
    )

    # flipped section: cells are flipped to ensure positive volumes
    mesh = section.flip().extrude(path)
    assert np.all(fem.RegionHexahedron(mesh).dV > 0)

    # line-mesh in 2d along a 2d-path with interpolation
    phi = np.linspace(0, np.pi / 2, 21)
    path = fem.mesh.Line(n=21)
    path.update(points=2 * np.vstack([np.cos(phi), np.sin(phi)]).T)

    section = fem.mesh.Line(a=1.8, b=2.2, n=5)
    section.update(points=np.pad(section.points, ((0, 0), (0, 1))))
    other = fem.mesh.Line(a=1.5, b=2.5, n=5)
    other.update(points=np.pad(other.points, ((0, 0), (0, 1))))

    face = fem.mesh.extrude(section, path, other)
    assert face.cell_type == "quad"
    assert face.dim == 2
    assert np.allclose(face.points[: section.npoints], section.points)
    assert np.isclose(
        np.linalg.norm(face.points[-1] - face.points[-section.npoints]), 1.0
    )
    assert np.all(fem.RegionQuad(face).dV > 0)

    face = fem.mesh.extrude(section.flip(), path)
    assert np.all(fem.RegionQuad(face).dV > 0)

    # line-mesh in 3d
    surface = fem.mesh.extrude(section.expand(n=1), path)
    assert surface.cell_type == "quad"
    assert surface.dim == 3

    # errors
    with pytest.raises(TypeError):
        fem.mesh.extrude(fem.Cube(n=3), path)

    with pytest.raises(ValueError):
        fem.mesh.extrude(section, path, fem.mesh.Line(n=4))

    with pytest.raises(TypeError):
        fem.mesh.extrude(section, fem.Rectangle(n=3))

    with pytest.raises(ValueError):
        fem.mesh.extrude(section, path.copy(cells=path.cells[::-1]))

    with pytest.raises(ValueError):
        fem.mesh.extrude(section, [[2, 0]])

    with pytest.raises(ValueError):
        fem.mesh.extrude(section, [[2, 0], [2, 1], [2, 1]])

    with pytest.raises(ValueError):
        fem.mesh.extrude(section, [[2, 0], [2, 1], [2, 0]])

    with pytest.raises(ValueError):
        fem.mesh.extrude(section, [[2, 0], [3, 0]])

    with pytest.raises(ValueError):
        fem.mesh.extrude(fem.Rectangle(n=3), [[0, 0], [1, 0]])

    # a section with an inconsistent orientation of its cells (#1325)
    mixed = fem.Rectangle(n=3).flip(np.array([True, False, False, False]))

    with pytest.raises(ValueError, match="inconsistent orientation"):
        fem.mesh.extrude(mixed, [[0, 0, 0], [0, 0, 1], [0, 0, 2]])


def test_circle():
    centerpoint = [0, 0]
    radius = 1.5
    x0, y0 = centerpoint

    mesh = fem.Circle(
        radius=radius,
        centerpoint=centerpoint,
        n=6,
        sections=[0, 90, 180],
        exponent=2,
        value=0.15,
        decimals=12,
    )

    x, y = mesh.points.T

    r = np.sqrt((x - x0) ** 2 + (y - y0) ** 2)

    assert np.all(r - 1e-10 <= 1.5)

    region = fem.RegionQuad(mesh)

    assert np.all(region.dV > 0)

    boundary = fem.RegionQuadBoundary(mesh)

    assert boundary.mesh.ncells == 50


def test_triangle():
    mesh = fem.mesh.Triangle(
        a=(0, 0),
        b=(1, 0),
        c=(0, 1),
        n=5,
    )

    x, y = mesh.points.T

    region = fem.RegionQuad(mesh)

    assert np.all(region.dV > 0)

    boundary = fem.RegionQuadBoundary(mesh)

    assert boundary.mesh.ncells == 24


def test_view():
    plt = pytest.importorskip("matplotlib.pyplot")

    mesh = fem.Rectangle(n=6)
    view = mesh.view()
    plotter = mesh.plot(off_screen=True)
    img = mesh.screenshot(filename=None, transparent_background=True)
    ax = mesh.imshow()
    plt.close(ax.figure)

    mesh2 = mesh.translate(move=0.8, axis=0)
    container = fem.MeshContainer([mesh, mesh2])
    assert container[0] is container[[0]][0]
    assert container[0] is container[None][0]

    mesh_stacked = container.stack([0])
    mesh_stacked = container.stack()
    plotter = container.plot(off_screen=True)
    plotter = container.plot(off_screen=True, labels=["a", "b"])
    img = container.screenshot(filename=None, transparent_background=True)
    img_colors = container.screenshot(filename=None, colors=["red", "blue"])
    assert img.shape[:2] == img_colors.shape[:2]
    assert not np.array_equal(img[..., :3], img_colors)
    ax = container.imshow()
    plt.close(ax.figure)


def test_mesh_update():
    mesh = fem.Cube(n=11)
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldsMixed(region, n=1)

    boundaries = fem.dof.uniaxial(field, axis=0, sym=False, clamped=True)

    new_points = mesh.rotate(angle_deg=-90, axis=2).points

    # either update the mesh and the region via callback
    mesh.update(points=new_points, callback=region.reload)

    # or update the region separately
    mesh.update(points=new_points)
    region.reload(mesh)

    # add additional point and clear points without cells
    mesh.add_points([2, 0, 0])
    mesh.clear_points_without_cells()


def test_modify_corners():
    fem.Rectangle(n=6).modify_corners()
    fem.Cube(n=6).modify_corners()

    with pytest.raises(TypeError):
        fem.Rectangle(n=6).triangulate().modify_corners()

    with pytest.raises(TypeError):
        fem.Cube(n=6).triangulate().modify_corners()


def test_expand():
    point = fem.Point(a=0.0)
    line = point.expand(n=6, z=1)
    rect = line.expand(n=11, z=2)
    cube = rect.expand(n=16, z=3)

    assert np.allclose(cube.points.max(axis=0), [1, 2, 3])


def test_interpolate_line():
    from scipy.interpolate import CubicSpline

    mesh = fem.mesh.Line(n=5).expand(n=1).expand(n=1)
    t = mesh.x.copy()
    mesh.points[:, 0] = np.sin(np.pi / 2 * t)
    mesh.points[:, 1] = np.cos(np.pi / 2 * t)

    xi = np.linspace(0, 1, 101)
    mesh_new = fem.mesh.interpolate_line(mesh, xi=xi, axis=1)

    assert mesh_new.npoints == len(xi)
    assert len(mesh_new.points_derivative) == len(xi)
    assert np.allclose(mesh_new.points_derivative[:, 1], 0)

    mesh = fem.mesh.Line(n=5).expand(n=1).expand(n=1)
    t = mesh.x.copy()
    mesh.points[:, 0] = np.sin(2 * np.pi * t)
    mesh.points[:, 1] = np.cos(2 * np.pi * t)

    xi = np.linspace(0, 1, 101)
    mesh_new = fem.mesh.interpolate_line(
        mesh, xi=xi, Interpolator=CubicSpline, bc_type="periodic"
    )

    assert mesh_new.npoints == len(xi)
    assert len(mesh_new.points_derivative) == len(xi)


def test_expand_revolve_quadratic():

    mesh = (
        fem.Rectangle(a=(0, 1), b=(1, 2), n=3)
        .add_midpoints_edges()
        .add_midpoints_faces()
    )

    new_mesh = mesh.revolve(n=3, phi=45)
    assert len(new_mesh.cells) == 8

    new_mesh = mesh.revolve(n=11, phi=360)
    assert len(new_mesh.cells) == 4 * 10

    new_mesh = mesh.revolve(phi=[0, 20, 40])
    assert len(new_mesh.cells) == 8

    new_mesh = mesh.expand(z=[0, 1, 2])
    assert len(new_mesh.cells) == 8


def test_revolve_full_turn():
    "A full turn is closed in both directions and for any start angle (#1318)."

    rect = fem.Rectangle(a=(0, 1), b=(1, 2), n=3)
    quad9 = rect.add_midpoints_edges().add_midpoints_faces()

    # quadratic meshes are revolved with an additional layer of points per cell
    for mesh, npoints in [(rect, 9 * 8), (quad9, 25 * 16)]:
        for phi in [
            360,
            -360,
            np.linspace(0, -360, 9),
            np.linspace(90, 450, 9),
        ]:
            new_mesh = mesh.revolve(n=9, phi=phi)

            # the last layer of points is merged with the first one
            assert new_mesh.npoints == npoints
            assert len(np.unique(new_mesh.points.round(10), axis=0)) == npoints
            assert np.unique(new_mesh.cells).size == npoints

            points = fem.math.revolve_points(mesh.points, n=9, phi=phi)
            assert len(points) == mesh.npoints * 8

    # the values of a revolved field are given on the points of the closed mesh
    field = fem.FieldContainer([fem.FieldAxisymmetric(fem.RegionQuad(rect), dim=2)])
    field[0].values[:] = rect.points / 10

    for phi in [-360, np.linspace(0, -360, 9)]:
        new_field = field.revolve(n=9, phi=phi)
        assert np.allclose(new_field[0].values, new_field.region.mesh.points / 10)

    # not a full turn
    assert rect.revolve(n=9, phi=-180).npoints == 9 * 9
    assert rect.revolve(n=9, phi=361).npoints == 9 * 9


def test_tools_positive_volumes():
    "Expanded, revolved and filled meshes have positive volumes (#1319)."

    def volumes(mesh):
        region = {
            "line": lambda m: fem.Region(m, fem.Line(), fem.GaussLegendre(1, dim=1)),
            "quad": fem.RegionQuad,
            "hexahedron": fem.RegionHexahedron,
            "hexahedron27": fem.RegionTriQuadraticHexahedron,
        }[mesh.cell_type](mesh)
        return fem.math.det(region.dXdr)

    rect = fem.Rectangle(a=(0, 1), b=(1, 2), n=3)
    quad9 = rect.add_midpoints_edges().add_midpoints_faces()
    line = fem.mesh.Line(n=4)
    bottom = line.copy(points=np.pad(line.points, ((0, 0), (0, 1))))
    top = line.copy(points=bottom.points + np.array([0, 1]))

    meshes = [
        fem.mesh.expand(fem.Point(), n=3, z=-1),
        fem.mesh.expand(line, n=3, z=-1),
        fem.mesh.expand(rect, n=3, z=-1),
        fem.mesh.expand(rect, z=[0, -0.5, -1]),
        fem.mesh.expand(quad9, n=3, z=-1),
        fem.mesh.revolve(line.translate(1, axis=0), n=5, phi=-90),
        fem.mesh.revolve(rect, n=5, phi=-90, axis=0),
        fem.mesh.revolve(rect, n=5, phi=90, axis=1),
        fem.mesh.revolve(rect, n=9, phi=-360, axis=0),
        fem.mesh.revolve(quad9, n=3, phi=-90, axis=0),
        fem.mesh.revolve(quad9, n=3, phi=-360, axis=0),
        fem.mesh.fill_between(top, bottom, n=3),
        fem.mesh.fill_between(
            rect.expand(n=1, z=0).translate(1, axis=2), rect.expand(n=1, z=0), n=3
        ),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warnings of negative volumes

        for mesh in meshes:
            assert np.all(volumes(mesh) > 0)

    # the sweep direction is reversed, the cells in the base plane are unchanged
    cells = fem.mesh.expand(rect, n=3, z=1).cells
    assert np.all(
        fem.mesh.expand(rect, n=3, z=-1).cells == cells[:, [4, 5, 6, 7, 0, 1, 2, 3]]
    )

    cells = fem.mesh.revolve(rect, n=5, phi=90).cells
    assert np.all(
        fem.mesh.revolve(rect, n=5, phi=-90).cells == cells[:, [4, 5, 6, 7, 0, 1, 2, 3]]
    )

    # meshes embedded in a higher-dimensional space are not changed
    curve = fem.mesh.revolve(fem.Point(a=1), n=5, phi=-90)
    assert np.all(fem.mesh.expand(curve, n=3, z=-1).cells == curve.expand(n=3).cells)


def test_orient_cells():
    "Reversed cells of all supported cell types are reoriented (#1321)."

    def region(mesh):
        return {
            "triangle4": fem.RegionTriangleMINI,
            "tetra5": fem.RegionTetraMINI,
            "triangle": fem.RegionTriangle,
            "triangle6": fem.RegionQuadraticTriangle,
            "tetra": fem.RegionTetra,
            "tetra10": fem.RegionQuadraticTetra,
            "quad": fem.RegionQuad,
            "quad8": fem.RegionQuadraticQuad,
            "quad9": fem.RegionBiQuadraticQuad,
            "hexahedron": fem.RegionHexahedron,
            "hexahedron20": fem.RegionQuadraticHexahedron,
            "hexahedron27": fem.RegionTriQuadraticHexahedron,
        }[mesh.cell_type](mesh)

    rect = fem.Rectangle(n=3)
    cube = fem.Cube(n=3)

    meshes = [
        rect.triangulate(),
        rect.triangulate().add_midpoints_edges(),
        rect.triangulate().add_midpoints_faces(cell_type="triangle4"),  # MINI
        cube.triangulate(),
        cube.triangulate().add_midpoints_edges(),
        cube.triangulate().add_midpoints_volumes(cell_type="tetra5"),  # MINI
        rect,
        rect.add_midpoints_edges(),
        rect.add_midpoints_edges().add_midpoints_faces(),
        cube,
        cube.add_midpoints_edges(),
        cube.add_midpoints_edges().add_midpoints_faces().add_midpoints_volumes(),
    ]

    for mesh in meshes:
        volume = region(mesh).dV.sum()

        # all cells are reversed by a mirrored coordinate
        points = mesh.points.copy()
        points[:, 0] *= -1
        mirrored = mesh.copy(points=points)

        with pytest.raises(fem.NegativeVolumeError):
            region(mirrored)

        oriented, mask = mirrored.orient_cells(return_mask=True)
        assert np.all(mask)
        assert np.allclose(oriented.points, mirrored.points)
        assert np.isclose(region(oriented).dV.sum(), volume)

        # some cells are reversed
        cells = oriented.cells.copy()
        cells[::2] = mirrored.cells[::2]
        mixed = mirrored.copy(cells=cells)

        oriented, mask = mixed.orient_cells(return_mask=True)
        assert np.all(mask[::2]) and not np.any(mask[1::2])
        assert np.isclose(region(oriented).dV.sum(), volume)

        # a correct mesh is not changed
        assert np.all(mesh.orient_cells().cells == mesh.cells)

    # another order of the points than the one of the cell type is not a reflection
    mesh = cube.triangulate().add_midpoints_edges()
    mesh.update(cells=mesh.cells[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]])

    with pytest.raises(fem.NegativeVolumeError, match="convention"):
        mesh.orient_cells()

    # embedded meshes have no orientation
    with pytest.raises(ValueError):
        rect.copy(points=np.pad(rect.points, ((0, 0), (0, 1)))).orient_cells()

    # line-meshes are not supported
    with pytest.raises(NotImplementedError):
        fem.mesh.Line(n=4).orient_cells()

    with pytest.raises(NotImplementedError):
        fem.Mesh(cube.points, cube.cells[:, :6], "wedge").orient_cells()

    with pytest.raises(NotImplementedError, match="bubble"):
        cube.triangulate().add_midpoints_volumes().orient_cells()  # cell type None

    # an element whose reflection doesn't map its points onto its points
    element = SimpleNamespace(points=np.array([[0, 0], [1, 0], [0.5, 1]]))

    with pytest.raises(NotImplementedError):
        fem.mesh._orient._reflection(element)


def test_subdivide():

    mesh = fem.Rectangle(n=3)
    mesh.subdivide()
    mesh.triangulate().subdivide()

    fem.mesh.subdivide(fem.Cube(n=3))
    fem.Cube(n=3).triangulate().subdivide()

    with pytest.raises(NotImplementedError):
        fem.mesh.subdivide(fem.mesh.Line(n=3))


def test_get_set_xyz():

    mesh = fem.Cube(n=3)

    x = mesh.x
    y = mesh.y
    z = mesh.z

    mesh.x *= 10 * x
    mesh.y *= 10 * y
    mesh.z *= 10 * z


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_meshes(tmp_path=pathlib.Path(tmp))

    test_mirror()
    test_triangulate()
    test_runouts()
    test_concatenate_stack()
    test_grid()
    test_grid_1d()
    test_container()
    test_read(filename="mesh.bdf")
    test_mesh_methods()
    test_read_nocells(filename="mesh_no-cells.bdf")
    test_mesh_fill_between()
    test_mesh_extrude()
    test_circle()
    test_triangle()
    test_view()
    test_mesh_update()
    test_modify_corners()
    test_expand()
    test_interpolate_line()
    test_expand_revolve_quadratic()
    test_revolve_full_turn()
    test_tools_positive_volumes()
    test_orient_cells()
    test_subdivide()
    test_get_set_xyz()
