# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
import pytest
from scipy.linalg import expm

import felupe as fem


def pre_contact_mixed(point, values):
    mesh = fem.mesh.Cube(n=3)
    mesh.points = np.vstack((mesh.points, point))
    mesh.update(cells=mesh.cells)

    region = fem.RegionHexahedron(mesh)
    dV = region.dV

    fields = fem.FieldsMixed(region, n=3)
    fields[0].values[-1] = values
    F, p, J = fields.extract()

    nh = fem.NeoHooke(mu=1.0, bulk=2.0)
    umat = fem.ThreeFieldVariation(nh)

    f0 = lambda x: np.isclose(x, 0)
    f1 = lambda x: np.isclose(x, 1)
    f2 = lambda x: np.isclose(x, 2)

    boundaries = {}
    boundaries["left"] = fem.Boundary(fields[0], fx=f0)
    boundaries["right"] = fem.Boundary(fields[0], fx=f2, skip=(1, 0, 0))
    boundaries["move"] = fem.Boundary(fields[0], fx=f2, skip=(0, 1, 1), value=0.5)

    bnd = fem.Boundary(fields[0], fx=f1).points
    cpoint = -1

    CONT = fem.ContactRigidPlane(
        fields, points=bnd, centerpoint=cpoint, normal=[1, 0, 0], friction=np.inf
    )

    CONT = fem.ContactRigidPlane(
        fields, points=f1(mesh.x), centerpoint=cpoint, normal=[1, 0, 0], friction=np.inf
    )

    try:
        CONT.plot()
    except ModuleNotFoundError:
        pass

    for f in [None, fields]:
        K_CONT = CONT.assemble.matrix(f)
        r_CONT = CONT.assemble.vector(f)

    linearform = fem.IntegralForm(umat.gradient([F, p, J])[:-1], fields, dV)
    r = linearform.assemble()

    r_CONT.resize(*r.shape)
    r = r + r_CONT

    bilinearform = fem.IntegralForm(umat.hessian([F, p, J]), fields, dV, fields)
    K = bilinearform.assemble()

    K_CONT.resize(*K.shape)
    K = K + K_CONT


def test_contact_mixed():
    pre_contact_mixed(point=[2, 0, 0], values=[0, 0, 0])
    pre_contact_mixed(point=[2, 0, 0], values=[-5, 0, 0])


def test_contact_isolated():
    mesh = fem.mesh.Line(n=3)
    mesh.update(cells=mesh.cells[:1])
    mesh.points = np.pad(mesh.points, ((0, 0), (0, 2)))
    mesh.points[-1] = np.array([1, 0.5, 0.5])
    mesh.dim = 3
    mesh.ndof = 9

    element = fem.Line()
    quadrature = fem.GaussLegendre(order=0, dim=1)
    region = fem.Region(mesh, element, quadrature, grad=False)
    field = fem.FieldContainer([fem.Field(region, dim=3)])

    # constraint

    field[0].values[-1] = [-0.6, 0, -0.6]

    # in x
    mpc = fem.MultiPointConstraint(
        field, points=[0, 1], centerpoint=2, skip=(0, 1, 1), multiplier=1e3
    )
    r = mpc.assemble.vector().toarray()
    K = mpc.assemble.matrix().toarray()

    assert np.allclose(r[[0, 3, 6]].ravel(), [600, 600, -1200])
    assert np.allclose(
        K[[0, 0, 3, 3, 6, 6, 6], [0, 6, 3, 6, 0, 3, 6]].ravel(),
        [1000, -1000, 1000, -1000, -1000, -1000, 2000],
    )

    # contact
    field[0].values[-1] = [-1.1, 0, -0.6]

    # in x
    contact = fem.ContactRigidPlane(
        field, points=[0, 1], centerpoint=2, multiplier=1e3, normal=[-1, 0, 0]
    )
    r = contact.assemble.vector().toarray()
    K = contact.assemble.matrix().toarray()

    assert np.allclose(r[[0, 3, 6]].ravel(), [100, 600, -700])
    assert np.allclose(
        K[[0, 0, 3, 3, 6, 6, 6], [0, 6, 3, 6, 0, 3, 6]].ravel(),
        [1000, -1000, 1000, -1000, -1000, -1000, 2000],
    )

    # contact with partial active points
    field[0].values[-1] = [-0.6, 0, -0.6]

    # in x
    contact = fem.ContactRigidPlane(
        field, points=[0, 1], centerpoint=2, multiplier=1e3, normal=[-1, 0, 0]
    )
    r = contact.assemble.vector().toarray()
    K = contact.assemble.matrix().toarray()

    assert np.allclose(r[[3, 6]].ravel(), [100, -100])
    assert np.allclose(
        K[[3, 3, 6, 6], [3, 6, 3, 6]].ravel(), [1000, -1000, -1000, 1000]
    )

    mesh.points[-2, 2] = -100

    # in z
    contact = fem.ContactRigidPlane(
        field, points=[0, 1], centerpoint=2, multiplier=1e3, normal=[0, 0, -1]
    )
    r = contact.assemble.vector().toarray()
    K = contact.assemble.matrix().toarray()

    assert np.allclose(r[[2, 8]].ravel(), [100, -100])
    assert np.allclose(
        K[[2, 2, 8, 8], [2, 8, 2, 8]].ravel(), [1000, -1000, -1000, 1000]
    )


def test_contact_plot_2d():
    mesh = fem.Rectangle(n=3)
    mesh.add_points([[0.8, 0.8]])

    field = fem.FieldContainer([fem.FieldPlaneStrain(fem.RegionQuad(mesh), dim=2)])
    solid = fem.SolidBody(fem.LinearElastic(E=2.1e5, nu=0.3), field)
    plane = fem.ContactRigidPlane(field, [0, 1], -1, items=[solid], normal=[0, 1, 0])

    v = plane.assemble.vector()
    m = plane.assemble.matrix()

    assert plane.multipliers is not None

    try:
        plotter = mesh.plot(off_screen=True)
        plane.plot(plotter=plotter, line_width=8)
    except ModuleNotFoundError:
        pass

    contact = fem.ContactRigidPlane(
        field, points=[], centerpoint=-1, multiplier=1e3, normal=[-1, 0]
    )

    try:
        contact.plot(sym=(True, False))

        plane.mesh.x -= 1

        plotter = mesh.plot(off_screen=True)
        plane.plot(plotter=plotter, sym=(True, False))

    except ModuleNotFoundError:
        pass


def test_contact_coulomb_sliding_limit():
    mesh = fem.mesh.Line(n=3)
    mesh.update(cells=mesh.cells[:1])
    mesh.points = np.pad(mesh.points, ((0, 0), (0, 2)))
    mesh.points[-1] = np.array([1, 0.5, 0.5])
    mesh.dim = 3
    mesh.ndof = 9

    element = fem.Line()
    quadrature = fem.GaussLegendre(order=0, dim=1)
    region = fem.Region(mesh, element, quadrature, grad=False)
    field = fem.FieldContainer([fem.Field(region, dim=3)])

    contact = fem.ContactRigidPlane(
        field,
        points=[0, 1],
        centerpoint=2,
        multiplier=1e3,
        multiplier_tangential=1e2,
        normal=[-1, 0, 0],
        friction=0.1,
    )

    # initialize contact reference in compression (the state variables are only
    # updated after a converged increment)
    field[0].values[-1] = [-1.1, 0.0, 0.0]
    contact.assemble.vector()
    contact.results.update_statevars()

    # apply tangential relative motion: both points are in sliding regime
    field[0].values[-1] = [-1.1, 0.5, 0.0]
    r = contact.assemble.vector().toarray()
    K = contact.assemble.matrix().toarray()

    # Coulomb limits
    assert np.allclose(r[[1, 4, 7]].ravel(), [-10, -50, 60])


def contact_model(dim, friction, items=False, **kwargs):
    "A contact with a converged state in contact and a trial state of the center."

    rng = np.random.default_rng(0)

    if dim == 3:
        mesh = fem.Cube(n=4)
        mesh.add_points([0.5, 0.5, 1.0])
        region = fem.RegionHexahedron(mesh)
        normal = [0.1, -0.2, -1.0]
    else:
        mesh = fem.Rectangle(n=6)
        mesh.add_points([0.5, 1.0])
        region = fem.RegionQuad(mesh)
        normal = [0.2, -1.0]

    displacement = fem.Field(region, dim=dim)
    field = fem.FieldContainer([displacement])
    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=2.0), field)
    points = np.arange(mesh.npoints - 1)[np.isclose(mesh.points[:-1, -1], 1.0)]

    contact = fem.ContactRigidPlane(
        field,
        points,
        centerpoint=-1,
        normal=normal,
        friction=friction,
        multiplier=50.0,
        multiplier_tangential=20.0,
        items=[solid] if items else None,
        **kwargs,
    )

    # converged state with a pressed center-point
    displacement.values[-1, -1] = -0.05
    displacement.values[:-1] += 0.01 * rng.standard_normal((mesh.npoints - 1, dim))
    contact.assemble.vector(field)
    contact.results.update_statevars()

    # trial state with an additional normal and tangential movement
    displacement.values[-1] += np.append(0.03 * rng.standard_normal(dim - 1), -0.04)
    displacement.values[:-1] += 0.01 * rng.standard_normal((mesh.npoints - 1, dim))

    return field, solid, contact


def stiffness_fd(contact, field, h=1e-7):
    "Return the stiffness matrix by central finite differences of the vector."

    values = field[0].values
    values0 = values.copy()
    K = np.zeros((values.size, values.size))

    for i in range(values.size):
        values[:] = values0
        values.ravel()[i] += h
        rp = contact.assemble.vector(field).toarray().ravel()
        values[:] = values0
        values.ravel()[i] -= h
        rm = contact.assemble.vector(field).toarray().ravel()
        K[:, i] = (rp - rm) / (2 * h)

    values[:] = values0

    return K


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("friction", [0.0, 0.05, 0.3, np.inf])
@pytest.mark.parametrize("elastic_slip", [None, 1e-3, 2e-2])
def test_contact_consistent_stiffness(dim, friction, elastic_slip):
    "The stiffness matrix is the derivative of the vector (stick and slip)."

    field, solid, contact = contact_model(dim, friction, elastic_slip=elastic_slip)

    K = contact.assemble.matrix(field).toarray()
    r = contact.assemble.vector(field).toarray().ravel()

    active = contact.results.active
    active_old = contact.results.statevars["active"]

    # points in contact at the beginning of the increment and new points
    assert np.any(active & active_old)
    assert np.any(active & ~active_old)

    if 0 < friction < 0.1 and elastic_slip != 2e-2:
        assert np.any(contact.results.slip)

    # the vector does not change the state variables
    assert np.allclose(contact.assemble.vector(field).toarray().ravel(), r)

    K_fd = stiffness_fd(contact, field)
    assert np.allclose(K, K_fd, rtol=0, atol=1e-6 * np.abs(K_fd).max())

    # the stiffness matrix of frictional contact is not symmetric
    if friction > 0:
        assert not np.allclose(K, K.T)

    contact.symmetric = True
    K_sym = contact.assemble.matrix(field).toarray()
    assert np.allclose(K_sym, K_sym.T)
    assert np.allclose(K_sym, (K + K.T) / 2)


def test_contact_elastic_slip():
    "Points stick for an elastic slip below the allowable elastic slip."

    for elastic_slip in [1e-3, 2e-2]:
        field, solid, contact = contact_model(
            dim=3, friction=0.3, elastic_slip=elastic_slip
        )
        contact.assemble.vector(field)

        active = contact.results.active
        slip = contact.results.slip
        P = contact.projection_tangential

        # elastic slip of the trial reference gap vectors
        dx = contact.results._statevars["dx"]
        e = np.linalg.norm((dx - contact.results.dx_ref) @ P, axis=1)

        assert np.all(e[active & ~slip] <= elastic_slip * (1 + 1e-8))
        assert np.allclose(e[active & slip], elastic_slip)

    # the stick-slip state does not depend on the friction coefficient
    states = []
    for friction in [0.1, 1.0]:
        field, solid, contact = contact_model(
            dim=3, friction=friction, elastic_slip=0.02
        )
        contact.assemble.vector(field)
        states.append(contact.results.slip.copy())

    assert np.any(states[0])
    assert np.all(states[0] == states[1])

    with pytest.raises(ValueError):
        contact_model(dim=3, friction=0.3, elastic_slip=0.0)


def test_contact_statevars():
    "The state variables are only updated after a converged increment."

    field, solid, contact = contact_model(dim=3, friction=0.1)

    statevars = {k: v.copy() for k, v in contact.results.statevars.items()}
    r = contact.assemble.vector(field).toarray()

    # a trial evaluation does not change the state variables
    field[0].values[-1] += [0.1, 0.0, -0.01]
    contact.assemble.vector(field)
    field[0].values[-1] -= [0.1, 0.0, -0.01]

    for key, value in statevars.items():
        assert np.allclose(contact.results.statevars[key], value)

    assert np.allclose(contact.assemble.vector(field).toarray(), r)

    # checkpoint, update and restore
    checkpoint = contact.checkpoint()
    contact.results.update_statevars()
    assert not np.allclose(contact.results.statevars["dx"], statevars["dx"])

    contact.restore(checkpoint)
    for key, value in statevars.items():
        assert np.allclose(contact.results.statevars[key], value)

    assert np.allclose(contact.assemble.vector(field).toarray(), r)


def test_contact_multipliers():
    "The stiffness-based multipliers are evaluated at the points in contact."

    field, solid, contact = contact_model(
        dim=3, friction=0.1, items=True, multiplier_update="increment"
    )
    dim = 3

    K = solid.assemble.matrix(field)
    multipliers = contact.contact_multipliers()

    dof = field[0].indices.dof[contact.points]
    blocks = np.array([K[d.reshape(-1, 1), d].toarray() for d in dof])
    stiffness = blocks.sum(axis=0)

    normal = np.sum(stiffness * contact.projection_normal) / len(contact.points)
    tangential = np.sum(stiffness * contact.projection_tangential) / (
        len(contact.points) * (dim - 1)
    )

    assert np.isclose(multipliers.normal, 50.0 * normal)
    assert np.isclose(multipliers.tangential, 20.0 * tangential)

    # the multipliers are constant within an increment
    contact.assemble.vector(field)
    multipliers = contact.multipliers

    field[0].values[:-1] *= 1.5
    solid.assemble.matrix(field)
    contact.assemble.vector(field)
    assert contact.multipliers is multipliers

    # and they are updated after a converged increment
    contact.results.update_statevars()
    contact.assemble.vector(field)
    assert contact.multipliers is not multipliers
    assert not np.isclose(contact.multipliers.normal, multipliers.normal)

    # multipliers which are updated in each evaluation
    contact.multiplier_update = "iteration"
    multipliers = contact.multipliers
    contact.assemble.vector(field)
    assert contact.multipliers is not multipliers

    # multipliers which are evaluated only once
    contact.multiplier_update = "once"
    multipliers = contact.multipliers
    contact.results.update_statevars()
    contact.assemble.vector(field)
    assert contact.multipliers is multipliers

    # the multipliers are re-evaluated on demand
    contact.multipliers = None
    contact.assemble.vector(field)
    assert contact.multipliers is not multipliers

    # the multipliers are evaluated only once by default
    assert contact_model(dim=3, friction=0.1)[2].multiplier_update == "once"

    with pytest.raises(ValueError):
        contact_model(dim=3, friction=0.1, multiplier_update="never")


def test_contact_multipliers_merged_field():
    """The items are assembled with their own fields, if they have no stiffness matrix,
    e.g. a solid body in a merged field with a vertex as center-point."""

    mesh = fem.Cube(n=4)
    field_body = fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh), dim=3)])

    # the center-point of the plane, as a vertex of its own field
    vertex = fem.Mesh(np.array([[0.5, 0.5, 1.0]]), np.array([[0]]), "vertex")
    field_point = fem.FieldContainer([fem.Field(fem.RegionVertex(vertex), dim=3)])
    field = fem.field.merge([field_body, field_point])

    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=5.0), field_body)
    points = field.region.mesh.points
    center = field_point[0].region.mesh.cells[0, 0]
    top = np.flatnonzero(np.isclose(points[:, 2], 1.0))
    top = top[top != center]

    contact = fem.ContactRigidPlane(
        field, points=top, centerpoint=center, normal=[0, 0, -1], items=[solid]
    )

    mask = np.arange(len(points)) == center
    boundaries = {
        "bottom": fem.Boundary(field[0], mask=np.isclose(points[:, 2], 0.0)),
        "press": fem.Boundary(field[0], mask=mask, skip=(1, 1, 0)),
        "guide": fem.Boundary(field[0], mask=mask, skip=(0, 0, 1)),
    }
    step = fem.Step(
        items=[solid, contact],
        ramp={boundaries["press"]: -np.linspace(0, 0.1, 3)},
        boundaries=boundaries,
    )
    fem.Job(steps=[step]).evaluate(x0=field, verbose=0)

    # the field of the solid body is not replaced by the field of the contact
    assert solid.field is field_body
    assert np.all(contact.results.statevars["active"])

    # the multipliers are the same as with a solid body which was assembled before
    solid.results.stiffness = None
    multipliers = contact.contact_multipliers()

    solid.assemble.matrix()
    assert np.isclose(multipliers.normal, contact.contact_multipliers().normal)
    assert solid.field is field_body


def test_contact_multipliers_mixed():
    """The dual fields of items with mixed fields are condensed for the multipliers,
    i.e. the volumetric part of a nearly incompressible solid body is included."""

    def multipliers(mesh, region, mixed, merge=False):
        if mixed:
            field_body = fem.FieldsMixed(region, n=3)
        else:
            field_body = fem.FieldContainer([fem.Field(region, dim=3)])

        # the center-point of the plane, as a vertex of its own field
        vertex = fem.Mesh(np.array([[0.5, 0.5, 1.0]]), np.array([[0]]), "vertex")
        field_point = fem.FieldContainer([fem.Field(fem.RegionVertex(vertex), dim=3)])
        field = fem.field.merge([field_body, field_point])

        if mixed:
            umat = fem.NearlyIncompressible(fem.NeoHooke(mu=1.0), bulk=5000.0)
            solid = fem.SolidBody(umat, field_body)
        else:
            solid = fem.SolidBodyNearlyIncompressible(
                fem.NeoHooke(mu=1.0), field_body, bulk=5000.0
            )

        points = field.region.mesh.points
        center = field_point[0].region.mesh.cells[0, 0]
        top = np.flatnonzero(np.isclose(points[:, 2], 1.0))
        top = top[top != center]

        contact = fem.ContactRigidPlane(
            field, points=top, centerpoint=center, normal=[0, 0, -1], items=[solid]
        )
        return solid, contact, contact.contact_multipliers()

    # constant dual fields per cell: equal to the condensed solid body
    mesh = fem.Cube(n=4)
    region = fem.RegionHexahedron(mesh)
    condensed = multipliers(mesh, region, mixed=False)[2]
    solid, contact, mixed = multipliers(mesh, region, mixed=True)

    assert np.isclose(mixed.normal, condensed.normal)
    assert np.isclose(mixed.tangential, condensed.tangential)

    # the volumetric part is much stiffer than the isochoric part
    K = solid.results.stiffness
    nu = solid.field.fieldsizes[0]
    dof = contact.field[0].indices.dof[contact.points]
    Kuu = K[:nu, :nu]
    uncondensed = np.mean([Kuu[d[2], d[2]] for d in dof])
    assert mixed.normal > 100 * uncondensed

    condensed_blocks = fem.mechanics._contact._base._condensed_blocks

    # continuous dual fields (MINI and quadratic tetrahedrons): the dense static
    # condensation
    mesh = fem.Cube(n=3).triangulate()
    quadratic = fem.RegionQuadraticTetra(mesh.convert(order=2))
    bubble = fem.mesh.add_midpoints_volumes(mesh, cell_type_new="tetra5")
    mini = fem.RegionTetraMINI(bubble)

    for region in [quadratic, mini]:
        solid, contact, mixed = multipliers(region.mesh, region, mixed=True)

        K = solid.results.stiffness.toarray()
        nu = solid.field.fieldsizes[0]
        S = K[:nu, :nu] - K[:nu, nu:] @ np.linalg.solve(K[nu:, nu:], K[nu:, :nu])
        dof = contact.field[0].indices.dof[contact.points]
        reference = np.mean([S[d[2], d[2]] for d in dof])

        assert np.isclose(mixed.normal, reference)

        # all diagonal blocks
        blocks = np.array([K[np.ix_(d, d)] for d in dof])
        blocks -= condensed_blocks(solid.results.stiffness, solid.field, dof)
        assert np.allclose(blocks, [S[np.ix_(d, d)] for d in dof])

    # the columns are solved in chunks
    stiffness = solid.results.stiffness
    blocks = condensed_blocks(stiffness, solid.field, dof)
    assert np.allclose(condensed_blocks(stiffness, solid.field, dof, size=1), blocks)

    # a solid body with a single field is not changed
    blocks = condensed_blocks(K, fem.FieldContainer([solid.field[0]]), dof)
    assert np.allclose(blocks, 0.0)


def test_contact_condensed_blocks():
    """The other fields are not condensed without stiffness or for a singular
    stiffness matrix of the other fields."""

    from types import SimpleNamespace

    from scipy.sparse import csr_matrix

    condensed_blocks = fem.mechanics._contact._base._condensed_blocks
    field = SimpleNamespace(fieldsizes=[3, 2])
    dof = np.array([[0, 1, 2]])

    stiffness = np.eye(5)
    stiffness[:3, 3:] = 1.0
    stiffness[3:, :3] = 1.0

    # an invertible stiffness matrix of the other fields
    blocks = condensed_blocks(csr_matrix(stiffness), field, dof)
    assert np.allclose(blocks, 2.0)

    # explicitly stored zeros are no stiffness: not coupled
    zeros = csr_matrix(stiffness)
    zeros[3, 3] = zeros[4, 4] = 0.0
    assert zeros.nnz > zeros.count_nonzero()
    assert np.allclose(condensed_blocks(zeros, field, dof), 0.0)

    # a singular stiffness matrix of the other fields: not condensed
    singular = stiffness.copy()
    singular[3:, 3:] = 1.0
    assert np.allclose(condensed_blocks(csr_matrix(singular), field, dof), 0.0)


@pytest.mark.parametrize("multiplier_update", ["once", "increment"])
def test_contact_multipliers_state(multiplier_update):
    """The multipliers are stored in the state of the contact, i.e. the next increment
    doesn't need the stiffness matrices of the items."""

    def model():
        mesh = fem.Cube(n=4)
        mesh.add_points([0.5, 0.5, 1.0])
        displacement = fem.Field(fem.RegionHexahedron(mesh), dim=3)
        field = fem.FieldContainer([displacement])
        solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=5.0), field)
        contact = fem.ContactRigidPlane(
            field,
            points=np.arange(mesh.npoints - 1)[mesh.z[:-1] == 1],
            centerpoint=-1,
            normal=[0, 0, -1],
            friction=0.3,
            items=[solid],
            multiplier_update=multiplier_update,
        )
        center = np.zeros(mesh.npoints, dtype=bool)
        center[-1] = True
        boundaries = {
            "bottom": fem.Boundary(displacement, fz=0),
            "z": fem.Boundary(displacement, mask=center, skip=(1, 1, 0)),
            "x": fem.Boundary(displacement, mask=center, skip=(0, 1, 1)),
            "y": fem.Boundary(displacement, mask=center, skip=(1, 0, 1)),
        }
        press = fem.Step(
            [solid, contact],
            ramp={boundaries["z"]: fem.math.linsteps([0, -0.1], num=2)},
            boundaries=boundaries,
        )
        drag = fem.Step(
            [solid, contact],
            ramp={boundaries["x"]: fem.math.linsteps([0, 0.2], num=2)},
            boundaries=boundaries,
        )
        return field, solid, contact, press, drag

    # reference: the stiffness matrix of the solid body is kept
    field_ref, solid_ref, contact_ref, press, drag = model()
    fem.Job(steps=[press, drag]).evaluate(verbose=0)

    # the stiffness matrix of the solid body is dropped after the first step
    field, solid, contact, press, drag = model()
    initial = contact.contact_multipliers()
    fem.Job(steps=[press]).evaluate(verbose=0)

    # the multipliers were evaluated on the first evaluation ("once") or after the
    # last converged increment ("increment")
    multipliers = contact.multipliers

    if multiplier_update == "once":
        assert multipliers == initial
    else:
        assert multipliers != initial
        assert multipliers == contact.contact_multipliers()

    solid.results.stiffness = None
    fem.Job(steps=[drag]).evaluate(x0=field, verbose=0)

    assert np.all(contact.results.statevars["active"])
    assert np.allclose(field[0].values, field_ref[0].values, rtol=1e-12, atol=1e-14)
    assert contact.multipliers == contact_ref.multipliers

    # the multipliers are updated after a converged increment ("increment"), not
    # before the next, or never ("once")
    multipliers = contact.multipliers
    field[0].values[:-1] *= 1.5
    solid.assemble.matrix()
    contact.assemble.vector()
    assert contact.multipliers is multipliers

    contact.results.update_statevars()

    if multiplier_update == "once":
        assert contact.multipliers is multipliers
    else:
        assert contact.multipliers is not multipliers


def cylinder_model(dim, friction, inside=False, **kwargs):
    "A cylinder contact with a converged state in contact and a trial state."

    rng = np.random.default_rng(1)

    if dim == 3:
        mesh = fem.Cube(n=4)
        region_class = fem.RegionHexahedron
        if inside:
            center, radius, axis = [0.5, 0.5, 0.5], 0.62, [0.1, 0.0, 1.0]
        else:
            center, radius, axis = [0.5, 0.5, 1.75], 0.8, [1.0, 0.3, 0.0]
    else:
        mesh = fem.Rectangle(n=6)
        region_class = fem.RegionQuad
        axis = None
        center, radius = ([0.5, 0.5], 0.62) if inside else ([0.5, 1.75], 0.8)

    mesh.add_points(center)
    displacement = fem.Field(region_class(mesh), dim=dim)
    field = fem.FieldContainer([displacement])
    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=2.0), field)
    npoints = mesh.npoints - 1

    contact = fem.ContactRigidCylinder(
        field,
        points=np.arange(npoints),
        centerpoint=-1,
        radius=radius,
        axis=axis,
        inside=inside,
        friction=friction,
        multiplier=50.0,
        multiplier_tangential=20.0,
        **kwargs,
    )

    # converged state
    if not inside:
        displacement.values[-1, -1] = -0.05
    displacement.values[:-1] += 0.01 * rng.standard_normal((npoints, dim))
    contact.assemble.vector(field)
    contact.results.update_statevars()

    # trial state
    move = 0.02 * rng.standard_normal(dim)
    if inside:
        move[0] = 0.12
    else:
        move[-1] = -0.1 if dim == 2 else -0.04
    displacement.values[-1] += move
    displacement.values[:-1] += 0.01 * rng.standard_normal((npoints, dim))

    return field, solid, contact


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("friction", [0.0, 0.05, np.inf])
@pytest.mark.parametrize("elastic_slip", [None, 2e-2])
def test_contact_cylinder_consistent_stiffness(dim, inside, friction, elastic_slip):
    "The stiffness matrix of the cylinder is consistent with curvature='trial'."

    field, solid, contact = cylinder_model(
        dim, friction, inside, elastic_slip=elastic_slip, curvature="trial"
    )

    K = contact.assemble.matrix(field).toarray()

    active = contact.results.active
    active_old = contact.results.statevars["active"]

    # points in contact at the beginning of the increment and new points
    assert np.any(active & active_old)
    assert np.any(active & ~active_old)

    K_fd = stiffness_fd(contact, field)
    assert np.allclose(K, K_fd, rtol=0, atol=1e-6 * np.abs(K_fd).max())


def test_contact_cylinder_curvature():
    "The curvature term is evaluated with the converged gaps by default."

    field, solid, contact = cylinder_model(dim=3, friction=0.0)
    K = contact.assemble.matrix(field).toarray()

    contact.curvature = "trial"
    K_trial = contact.assemble.matrix(field).toarray()

    contact.curvature = None
    K_none = contact.assemble.matrix(field).toarray()

    # the curvature term of the trial state is negative (outside contact)
    assert not np.allclose(K_trial, K_none)
    assert np.trace(K_trial) < np.trace(K_none)

    # the converged gaps are smaller, the new points have no curvature term
    assert np.trace(K_trial) < np.trace(K) < np.trace(K_none)

    # the vector does not depend on the curvature term
    r = contact.assemble.vector(field).toarray()
    contact.curvature = "converged"
    assert np.allclose(contact.assemble.vector(field).toarray(), r)

    with pytest.raises(ValueError):
        cylinder_model(dim=3, friction=0.0, curvature="consistent")


def test_contact_cylinder_plane():
    "A cylinder with a large radius is equal to a plane."

    def evaluate(kind, radius=1e3):
        mesh = fem.Cube(n=3)
        mesh.add_points([0.5, 0.5, 1.0 + (radius if kind == "cylinder" else 0)])
        displacement = fem.Field(fem.RegionHexahedron(mesh), dim=3)
        field = fem.FieldContainer([displacement])
        points = np.arange(mesh.npoints - 1)[mesh.z[:-1] == 1]
        kwargs = dict(friction=0.3, multiplier=1e2, multiplier_tangential=10.0)

        if kind == "cylinder":
            contact = fem.ContactRigidCylinder(
                field, points, -1, radius=radius, axis=[0, 1, 0], **kwargs
            )
        else:
            contact = fem.ContactRigidPlane(
                field, points, -1, normal=[0, 0, -1], **kwargs
            )

        displacement.values[-1] = [0.0, 0.0, -0.05]
        contact.assemble.vector(field)
        contact.results.update_statevars()
        displacement.values[-1] = [0.02, 0.01, -0.06]

        r = contact.assemble.vector(field).toarray()
        K = contact.assemble.matrix(field).toarray()

        return r, K

    r_plane, K_plane = evaluate("plane")
    r_cylinder, K_cylinder = evaluate("cylinder")

    assert np.allclose(r_cylinder, r_plane, rtol=0, atol=1e-2 * np.abs(r_plane).max())
    assert np.allclose(K_cylinder, K_plane, rtol=0, atol=1e-2 * np.abs(K_plane).max())


def test_contact_cylinder_errors():
    "Invalid parameters of a cylinder raise errors."

    mesh = fem.Rectangle(n=3)
    mesh.add_points([0.5, 1.5])
    field = fem.FieldContainer([fem.Field(fem.RegionQuad(mesh), dim=2)])

    with pytest.raises(ValueError):
        fem.ContactRigidCylinder(field, [0, 1], -1, radius=0.0)

    with pytest.raises(ValueError):
        fem.ContactRigidCylinder(field, [0, 1], -1, radius=0.5, axis=[1, 0, 0])

    with pytest.raises(ValueError):
        fem.ContactRigidCylinder(field, [0, 1], -1, radius=0.5, axis=[0, 0, 0])

    mesh = fem.Cube(n=3)
    mesh.add_points([0.5, 0.5, 1.5])
    field = fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh), dim=3)])

    with pytest.raises(ValueError):
        fem.ContactRigidCylinder(field, [0, 1], -1, radius=0.5)


def test_contact_cylinder_plot():
    "Plot cylinders in 2d and 3d."

    for dim, inside in [(2, False), (3, False), (3, True)]:
        field, solid, contact = cylinder_model(dim, 0.1, inside=inside)

        try:
            contact.plot()
            plotter = field.region.mesh.plot(off_screen=True)
            contact.plot(plotter=plotter)
            contact.plot(plotter=plotter, sym=(True, False, False)[:dim])
            contact.plot(plotter=plotter, deformed=False, show_line=False)
        except ModuleNotFoundError:
            pass


def test_contact_base():
    "The geometry of a rigid surface must be defined by a subclass."

    mesh = fem.Rectangle(n=3)
    mesh.add_points([0.5, 1.5])
    field = fem.FieldContainer([fem.Field(fem.RegionQuad(mesh), dim=2)])

    with pytest.raises(TypeError):
        fem.mechanics.ContactRigidBase(field, points=[0, 1], centerpoint=-1)


class ContactRigidCircle(fem.mechanics.ContactRigidBase):
    "A custom rigid circle (sphere), like in the example of the base class."

    def __init__(self, field, points, centerpoint, radius, **kwargs):
        self.radius = radius
        super().__init__(field, points, centerpoint, **kwargs)

    def _kinematics(self, dx):
        distance = np.linalg.norm(dx, axis=1)
        normal = dx / distance.reshape(-1, 1)
        nn = np.einsum("ai,aj->aij", normal, normal)
        curvature = (np.eye(dx.shape[1]) - nn) / distance.reshape(-1, 1, 1)
        return distance - self.radius, normal, curvature


@pytest.mark.parametrize("friction", [0.0, 0.3])
def test_contact_custom_surface(friction):
    "A custom rigid surface of a subclass gives the same results as a rigid cylinder."

    rng = np.random.default_rng(3)

    mesh = fem.Rectangle(n=6)
    mesh.add_points([0.5, 1.75])
    displacement = fem.Field(fem.RegionQuad(mesh), dim=2)
    field = fem.FieldContainer([displacement])
    npoints = mesh.npoints - 1

    kwargs = dict(
        field=field,
        points=np.arange(npoints),
        centerpoint=-1,
        radius=0.8,
        friction=friction,
        multiplier=50.0,
        multiplier_tangential=20.0,
    )
    contacts = [fem.ContactRigidCylinder(**kwargs), ContactRigidCircle(**kwargs)]

    # converged state
    displacement.values[-1, -1] = -0.05
    displacement.values[:-1] += 0.01 * rng.standard_normal((npoints, 2))

    for contact in contacts:
        contact.assemble.vector(field)
        contact.results.update_statevars()

    # trial state
    displacement.values[-1] += [0.02, -0.1]
    displacement.values[:-1] += 0.01 * rng.standard_normal((npoints, 2))

    vectors = [contact.assemble.vector(field).toarray() for contact in contacts]
    matrices = [contact.assemble.matrix().toarray() for contact in contacts]

    assert np.any(contacts[0].results.active)
    assert np.allclose(*vectors)
    assert np.allclose(*matrices)


def test_contact_cylinder_job():
    "A rubber strip is indented and dragged by a cylinder (with cutbacks)."

    mesh = fem.Rectangle(b=(3, 1), n=(31, 9))
    mesh.add_points([0.8, 1.5])
    displacement = fem.FieldPlaneStrain(fem.RegionQuad(mesh), dim=2)
    field = fem.FieldContainer([displacement])
    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=5.0), field)

    contact = fem.ContactRigidCylinder(
        field,
        points=np.arange(mesh.npoints - 1)[mesh.y[:-1] == 1],
        centerpoint=-1,
        radius=0.5,
        friction=0.3,
        multiplier=10.0,
        elastic_slip=5e-3,
        items=[solid],
    )

    center = np.zeros(mesh.npoints, dtype=bool)
    center[-1] = True

    boundaries = {
        "bottom": fem.Boundary(displacement, fy=0),
        "move-y": fem.Boundary(displacement, mask=center, skip=(1, 0)),
        "move-x": fem.Boundary(displacement, mask=center, skip=(0, 1)),
    }
    ramp = {
        boundaries["move-y"]: fem.math.linsteps([0, -0.15, -0.15], num=[2, 6]),
        boundaries["move-x"]: fem.math.linsteps([0, 0, 0.6], num=[2, 6]),
    }
    step = fem.Step([solid, contact], ramp=ramp, boundaries=boundaries)

    cutback = fem.CutbackPlugin()
    fem.Job([step], plugins=[cutback]).evaluate(verbose=0)

    assert np.any(contact.results.active)

    # the reaction force of the center-point (pressed downwards, dragged forwards)
    r = contact.assemble.vector(field).toarray().reshape(-1, 2)
    assert r[-1, 1] < 0
    assert r[-1, 0] > 0


def test_contact_points_without_cells_merged_field():
    """The center-point is removed from the points without cells of the top-level field
    container, if the contact is created on the field container of a merged body."""

    # the center-point and an unused point are appended to the mesh of the first body
    mesh1 = fem.Cube(n=3)
    mesh1.update(points=np.vstack([mesh1.points, [0.5, 0.5, 2.0], [0.5, 0.5, 3.0]]))
    mesh2 = fem.Cube(a=(1, 0, 0), b=(2, 1, 1), n=3)

    for kwargs in [
        dict(normal=[0, 0, 1]),
        dict(radius=0.5, axis=[0, 1, 0]),
    ]:
        field1 = fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh1), dim=3)])
        field2 = fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh2), dim=3)])
        field = fem.field.merge([field1, field2])

        # the merged points are re-ordered
        points = field.region.mesh.points
        center, unused = [
            np.flatnonzero(np.all(np.isclose(points, [0.5, 0.5, z]), axis=1))[0]
            for z in [2.0, 3.0]
        ]
        top = np.flatnonzero(np.isclose(points[:, 2], 1.0) & (points[:, 0] <= 1))

        assert center in field.region.mesh.points_without_cells

        if "normal" in kwargs:
            fem.ContactRigidPlane(field1, top, center, **kwargs)
        else:
            fem.ContactRigidCylinder(field1, top, center, **kwargs)

        for mesh in [field.region.mesh, field1.region.mesh]:
            assert center not in mesh.points_without_cells
            assert unused in mesh.points_without_cells

        # the degrees of freedom of the center-point are active
        dof0, dof1 = fem.dof.partition(field, {})
        assert np.all(np.isin(3 * center + np.arange(3), dof1))
        assert np.all(np.isin(3 * unused + np.arange(3), dof0))


def rotation_model(kind, dim, friction, inside=False, **kwargs):
    """A contact with a rotation-point, with a converged state in contact and a trial
    state, both with rotations about varying axes."""

    rng = np.random.default_rng(1)
    axis = None

    if dim == 3:
        mesh = fem.Cube(n=4)
        region_class = fem.RegionHexahedron
        normal = [0.1, -0.2, -1.0]
        center, radius, axis = [0.5, 0.5, 1.75], 0.8, [1.0, 0.3, 0.0]
        if inside:
            center, radius, axis = [0.5, 0.5, 0.5], 0.62, [0.1, 0.0, 1.0]
    else:
        mesh = fem.Rectangle(n=6)
        region_class = fem.RegionQuad
        normal = [0.2, -1.0]
        center, radius = ([0.5, 0.5], 0.62) if inside else ([0.5, 1.75], 0.8)

    if kind == "plane":
        center = [0.5, 1.0] if dim == 2 else [0.5, 0.5, 1.0]

    npoints = mesh.npoints
    mesh.add_points([center, center])
    displacement = fem.Field(region_class(mesh), dim=dim)
    field = fem.FieldContainer([displacement])
    values = displacement.values

    kwargs = dict(
        centerpoint=-2,
        rotationpoint=-1,
        friction=friction,
        multiplier=50.0,
        multiplier_tangential=20.0,
        **kwargs,
    )

    if kind == "plane":
        points = np.flatnonzero(np.isclose(mesh.points[:npoints, -1], 1.0))
        contact = fem.ContactRigidPlane(field, points, normal=normal, **kwargs)
    else:
        points = np.arange(npoints)
        contact = fem.ContactRigidCylinder(
            field, points, radius=radius, axis=axis, inside=inside, **kwargs
        )

    def rotate():
        # the second value of the rotation-point is not used in 2d
        return 0.1 * rng.standard_normal(dim) * ([1, 0] if dim == 2 else 1)

    # converged state
    if not inside:
        values[-2, -1] = -0.05
    values[:npoints] += 0.01 * rng.standard_normal((npoints, dim))
    values[-1] = rotate()
    contact.assemble.vector(field)
    contact.results.update_statevars()

    # trial state
    move = 0.02 * rng.standard_normal(dim)
    if inside:
        move[0] = 0.12
    else:
        move[-1] = -0.1 if dim == 2 else -0.04
    values[-2] += move
    values[:npoints] += 0.01 * rng.standard_normal((npoints, dim))
    values[-1] += rotate()

    return field, contact


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kind", ["plane", "cylinder", "tube"])
@pytest.mark.parametrize("friction", [0.0, 0.05, np.inf])
@pytest.mark.parametrize("elastic_slip", [None, 2e-2])
def test_contact_rotation_consistent_stiffness(dim, kind, friction, elastic_slip):
    "The stiffness matrix with a rotation-point is the derivative of the vector."

    kwargs = dict(elastic_slip=elastic_slip)
    if kind != "plane":
        kwargs.update(curvature="trial", inside=kind == "tube")

    field, contact = rotation_model(kind, dim, friction, **kwargs)

    K = contact.assemble.matrix(field).toarray()

    active = contact.results.active
    active_old = contact.results.statevars["active"]

    # points in contact at the beginning of the increment and new points
    assert np.any(active & active_old)
    assert np.any(active & ~active_old)

    K_fd = stiffness_fd(contact, field)
    assert np.allclose(K, K_fd, rtol=0, atol=1e-6 * np.abs(K_fd).max())

    contact.symmetric = True
    K_sym = contact.assemble.matrix(field).toarray()
    assert np.allclose(K_sym, (K + K.T) / 2)


@pytest.mark.parametrize("curvature", ["converged", None])
def test_contact_rotation_curvature(curvature):
    "The coupling to the rotation-point is consistent for all kinds of the curvature."

    field, contact = rotation_model("cylinder", 3, 0.3, curvature=curvature)

    K = contact.assemble.matrix(field).toarray()
    K_fd = stiffness_fd(contact, field)
    atol = 1e-6 * np.abs(K_fd).max()

    assert np.allclose(K[:, -3:], K_fd[:, -3:], rtol=0, atol=atol)
    assert np.allclose(K[-3:, :], K_fd[-3:, :], rtol=0, atol=atol)
    assert not np.allclose(K, K_fd, rtol=0, atol=atol)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kind", ["plane", "cylinder"])
def test_contact_rotation_equilibrium(dim, kind):
    "The forces and the moment of the rigid surface are in equilibrium."

    field, contact = rotation_model(kind, dim, 0.3)
    r = contact.assemble.vector(field).toarray().reshape(-1, dim)
    r = np.pad(r, ((0, 0), (0, 3 - dim)))
    x = field.region.mesh.points + field[0].values
    x = np.pad(x - x[-2], ((0, 0), (0, 3 - dim)))

    moment = contact.results.moment

    assert np.linalg.norm(moment) > 1e-3
    assert np.allclose(r[:-1].sum(axis=0), 0)
    assert np.allclose(np.cross(x[:-2], r[:-2]).sum(axis=0), -moment)

    if dim == 2:
        # the residual of the angle is the moment, the second value is not used
        assert np.allclose(r[-1], [moment[2], 0, 0])


@pytest.mark.parametrize("kind", ["plane", "cylinder"])
def test_contact_rotation_rigid(kind):
    "The contact forces are rotated by a rotation of the points and the surface."

    field, contact = rotation_model(kind, 3, 0.3)
    values = field[0].values
    X = field.region.mesh.points

    r = contact.assemble.vector(field).toarray().reshape(-1, 3)
    moment = contact.results.moment
    contact.results.update_statevars()

    # hold the converged state: the forces are equal and the residual of the
    # rotation-point is the moment (no increment of the rotation)
    r_hold = contact.assemble.vector(field).toarray().reshape(-1, 3)
    assert np.allclose(r_hold[:-1], r[:-1])
    assert np.allclose(r_hold[-1], moment)

    # rotate all points and the surface about the center-point
    vector = np.array([0.4, -0.7, 0.3])
    R = expm(np.cross(np.eye(3), vector))

    x = X + values
    values[:-1] = x[-2] + (x[:-1] - x[-2]) @ R.T - X[:-1]
    values[-1] += vector

    r_rotated = contact.assemble.vector(field).toarray().reshape(-1, 3)

    assert np.allclose(r_rotated[:-1], r[:-1] @ R.T)
    assert np.allclose(contact.results.moment, R @ moment)


@pytest.mark.parametrize("dim", [2, 3])
def test_contact_rotation_locked(dim):
    "A rotation-point without a rotation gives the results of a contact without one."

    mesh = fem.Rectangle(n=6) if dim == 2 else fem.Cube(n=4)
    center = [0.5, 1.45] if dim == 2 else [0.5, 0.5, 1.45]
    npoints = mesh.npoints
    mesh.add_points([center, center])
    region = fem.RegionQuad(mesh) if dim == 2 else fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=dim)])
    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=2.0), field)

    contacts = [
        fem.ContactRigidCylinder(
            field,
            np.arange(npoints),
            centerpoint=-2,
            radius=0.5,
            axis=[0, 1, 0] if dim == 3 else None,
            friction=0.3,
            items=[solid],
            rotationpoint=rotationpoint,
        )
        for rotationpoint in [None, -1]
    ]

    for move in [-0.02, -0.05]:
        field[0].values[-2] = np.append(np.full(dim - 1, -move / 2), move)
        r = [c.assemble.vector(field).toarray() for c in contacts]
        K = [c.assemble.matrix(field).toarray() for c in contacts]

        assert np.any(contacts[0].results.active)
        assert np.allclose(r[0][:-dim], r[1][:-dim])
        assert np.allclose(K[0][:-dim, :-dim], K[1][:-dim, :-dim])

        for contact in contacts:
            contact.results.update_statevars()


def test_contact_rotation_multipliers():
    "The normal vectors of a rotated plane are used for the multipliers."

    def multipliers(rotated):
        mesh = fem.Cube(n=3)
        mesh.add_points([[1.0, 0.5, 0.5], [1.0, 0.5, 0.5]])
        displacement = fem.Field(fem.RegionHexahedron(mesh), dim=3)
        field = fem.FieldContainer([displacement])
        solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=50.0), field)

        # a plane with the normal vector -x, either given or by a rotation of -y
        points = np.flatnonzero(mesh.x[:-2] == 1)
        kwargs = dict(centerpoint=-2, rotationpoint=-1, items=[solid])
        normal = [0, -1, 0] if rotated else [-1, 0, 0]
        contact = fem.ContactRigidPlane(field, points, normal=normal, **kwargs)

        if rotated:
            displacement.values[-1, 2] = -np.pi / 2

        return contact.contact_multipliers()

    assert np.allclose(multipliers(rotated=True), multipliers(rotated=False))


def rolling_model(friction=0.5):
    "A cylinder on a strip and the boundaries of its center- and rotation-point."

    mesh = fem.Rectangle(b=(3, 0.5), n=(31, 6))
    mesh.add_points([[1.0, 1.0], [1.0, 1.0]])
    displacement = fem.FieldPlaneStrain(fem.RegionQuad(mesh), dim=2)
    field = fem.FieldContainer([displacement])
    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=5.0), field)

    contact = fem.ContactRigidCylinder(
        field,
        points=np.isclose(mesh.y, 0.5),
        centerpoint=-2,
        rotationpoint=-1,
        radius=0.5,
        friction=friction,
        multiplier=30.0,
        elastic_slip=5e-3,
    )

    center = np.zeros(mesh.npoints, dtype=bool)
    rotation = np.zeros(mesh.npoints, dtype=bool)
    center[-2] = rotation[-1] = True

    boundaries = {
        "fixed": fem.Boundary(displacement, fy=0),
        "x": fem.Boundary(displacement, mask=center, skip=(0, 1)),
        "y": fem.Boundary(displacement, mask=center, skip=(1, 0)),
        "r": fem.Boundary(displacement, mask=rotation, skip=(0, 1)),
    }
    press = fem.Step(
        [solid, contact],
        boundaries=boundaries,
        ramp={boundaries["y"]: fem.math.linsteps([0, -0.05], num=3)},
    )

    return field, solid, contact, boundaries, press


@pytest.mark.parametrize("case", ["locked", "towed", "driven"])
def test_contact_rotation_rolling(case):
    "A cylinder is dragged (locked rotation) or rolls (free or prescribed rotation)."

    field, solid, contact, boundaries, press = rolling_model()

    move, free, table = {
        "locked": ("x", None, [0, 1]),
        "towed": ("x", "r", [0, 1]),
        "driven": ("r", "x", [0, -2]),
    }[case]

    step = fem.Step(
        [solid, contact],
        boundaries={k: v for k, v in boundaries.items() if k != free},
        ramp={boundaries[move]: fem.math.linsteps(table, num=40)},
    )
    fem.Job([press, step], plugins=[fem.CutbackPlugin()]).evaluate(verbose=0)

    x, angle = field[0].values[-2:, 0]
    normal, tangential = np.abs(
        contact.assemble.vector(field).toarray().reshape(-1, 2)[-2, ::-1]
    )
    assert normal > 0.1

    if case == "locked":
        assert np.isclose(x, 1) and angle == 0
        assert tangential > 0.45 * normal
        assert contact.results.moment[2] > 0

    else:
        # rolling without slipping: no resistance and no moment
        assert not np.any(contact.results.slip)
        assert x > 0.9 and angle < -1.9
        assert np.isclose(x, -contact.radius * angle, rtol=0.05)
        assert tangential < 1e-2 * normal
        assert abs(contact.results.moment[2]) < 1e-2 * normal * contact.radius

        c, s = np.cos(angle), np.sin(angle)
        R = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        assert np.allclose(contact.results.rotation, R)


def test_contact_rotation_torque():
    "A torque at the rotation-point is in equilibrium with the friction forces."

    field, solid, contact, boundaries, press = rolling_model()
    torque = fem.PointLoad(field, points=[-1])

    boundaries = {k: v for k, v in boundaries.items() if k != "r"}
    table = fem.math.linsteps([0, -0.02], num=2, axis=0, axes=2)
    step = fem.Step(
        [solid, contact, torque], boundaries=boundaries, ramp={torque: table}
    )
    fem.Job([press, step]).evaluate(verbose=0)

    # the center-point is fixed and the cylinder is braked by the strip
    assert np.isclose(contact.results.moment[2], -0.02)
    assert -0.1 < field[0].values[-1, 0] < 0


def test_contact_rotation_checkpoint():
    "The rotation is part of the checkpoint."

    field, contact = rotation_model("cylinder", 3, 0.3)
    checkpoint = contact.checkpoint()
    rotation = contact.results.statevars["rotation"].copy()
    r = contact.assemble.vector(field).toarray()

    contact.results.update_statevars()
    assert not np.allclose(contact.results.statevars["rotation"], rotation)

    contact.restore(checkpoint)
    assert np.allclose(contact.results.statevars["rotation"], rotation)
    assert np.allclose(contact.results.rotation, rotation)
    assert np.allclose(contact.assemble.vector(field).toarray(), r)


def test_contact_rotation_errors():
    "Invalid rotation-points raise errors."

    mesh = fem.Rectangle(n=3)
    mesh.add_points([[0.5, 1.5], [0.5, 1.5]])
    field = fem.FieldContainer([fem.Field(fem.RegionQuad(mesh), dim=2)])

    for rotationpoint in [-2, mesh.npoints - 2, 0]:
        with pytest.raises(ValueError):
            fem.ContactRigidCylinder(
                field, [0, 1], -2, radius=0.5, rotationpoint=rotationpoint
            )

    fem.ContactRigidCylinder(field, [0, 1], -2, radius=0.5, rotationpoint=-1)
    assert len(mesh.points_without_cells) == 0

    # rotations are not available for 1d-meshes
    mesh = fem.mesh.Line(n=3)
    mesh.add_points([[1.5], [1.5]])
    field = fem.FieldContainer(
        [
            fem.Field(
                fem.Region(mesh, fem.Line(), fem.GaussLegendre(order=1, dim=1)), dim=1
            )
        ]
    )

    with pytest.raises(ValueError, match="2d- or a 3d-mesh"):
        fem.ContactRigidPlane(field, [2], -2, normal=[-1], rotationpoint=-1)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kind", ["plane", "cylinder"])
def test_contact_rotation_plot(dim, kind):
    "Plot rotated rigid surfaces."

    field, contact = rotation_model(kind, dim, 0.3)

    # the values of the rotation-point are not displacements
    x, rotation = contact._plot_state()
    assert np.allclose(x[-1], field.region.mesh.points[-1])
    assert not np.allclose(rotation, np.eye(3))
    assert np.allclose(contact._plot_state(deformed=False)[1], np.eye(3))

    try:
        plotter = field.region.mesh.plot(off_screen=True)
        contact.plot(plotter=plotter)
        contact.plot(plotter=plotter, deformed=False, show_line=False)
        contact.plot(plotter=plotter, sym=(True, False, False)[:dim])
    except ModuleNotFoundError:
        pass


if __name__ == "__main__":
    test_contact_mixed()
    test_contact_isolated()
    test_contact_plot_2d()
    test_contact_coulomb_sliding_limit()
    for dim in [2, 3]:
        for friction in [0.0, 0.05, 0.3, np.inf]:
            for elastic_slip in [None, 1e-3, 2e-2]:
                test_contact_consistent_stiffness(dim, friction, elastic_slip)
    test_contact_elastic_slip()
    test_contact_statevars()
    test_contact_multipliers()
    test_contact_multipliers_merged_field()
    test_contact_points_without_cells_merged_field()
    test_contact_multipliers_mixed()
    test_contact_condensed_blocks()
    test_contact_multipliers_state(multiplier_update="once")
    test_contact_multipliers_state(multiplier_update="increment")
    test_contact_cylinder_curvature()
    test_contact_cylinder_plane()
    test_contact_cylinder_errors()
    test_contact_cylinder_plot()
    test_contact_base()
    test_contact_custom_surface(friction=0.3)
    test_contact_cylinder_job()
    for kind in ["plane", "cylinder", "tube"]:
        test_contact_rotation_consistent_stiffness(3, kind, 0.05, 2e-2)
    test_contact_rotation_curvature("converged")
    test_contact_rotation_curvature(None)
    for kind in ["plane", "cylinder"]:
        test_contact_rotation_rigid(kind)
        for dim in [2, 3]:
            test_contact_rotation_equilibrium(dim, kind)
            test_contact_rotation_plot(dim, kind)
    test_contact_rotation_locked(dim=3)
    test_contact_rotation_multipliers()
    for case in ["locked", "towed", "driven"]:
        test_contact_rotation_rolling(case)
    test_contact_rotation_torque()
    test_contact_rotation_checkpoint()
    test_contact_rotation_errors()
