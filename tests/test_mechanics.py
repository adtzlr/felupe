# SPDX-License-Identifier: GPL-3.0-or-later

import inspect

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import felupe as fem


def test_simple():
    umat = fem.LinearElastic(E=1, nu=0.3)

    m = fem.Cube(n=3)
    r = fem.RegionHexahedron(m, uniform=True)
    u = fem.FieldContainer([fem.Field(r, dim=3)])

    b = fem.SolidBody(umat, u, density=1.0)
    r = b.assemble.vector()

    K = b.assemble.matrix()
    M = b.assemble.mass()
    r = b.assemble.vector(u)
    F = b.results.kinematics
    P = b.results.stress
    s = b.evaluate.cauchy_stress()
    t = b.evaluate.kirchhoff_stress()
    C = b.results.elasticity

    assert K.shape == (81, 81)
    assert M.shape == (81, 81)
    assert r.shape == (81, 1)
    assert F[0].shape == (3, 3, 8, 8)
    assert P[0].shape == (3, 3, 8, 8)
    assert s.shape == (3, 3, 8, 8)
    assert t.shape == (3, 3, 8, 8)
    assert C[0].shape == (3, 3, 3, 3, 1, 1)


def test_pressure():
    umat = fem.LinearElastic(E=1, nu=0.3)

    m = fem.Cube(n=3)
    h = fem.RegionHexahedron(m)
    u = fem.Field(h, dim=3)

    np.random.seed(156)
    u.values = np.random.rand(*u.values.shape) / 10
    v = fem.FieldContainer([u])

    s = fem.RegionHexahedronBoundary(m)
    p = fem.Field(s, dim=3)
    q = fem.FieldContainer([p])

    b = fem.SolidBody(umat, v)
    z = fem.SolidBodyPressure(q)
    c = fem.SolidBodyPressure(q, pressure=1.0)

    assert z.results.pressure == 0
    assert c.results.pressure == 1.0

    r = b.assemble.vector()
    K = b.assemble.matrix()
    r = b.assemble.vector(v)
    F = b.results.kinematics
    s = b.results.stress
    C = b.results.elasticity

    assert K.shape == (81, 81)
    assert r.shape == (81, 1)
    assert F[0].shape == (3, 3, 8, 8)
    assert s[0].shape == (3, 3, 8, 8)
    assert C[0].shape == (3, 3, 3, 3, 1, 1)

    r = c.assemble.vector()
    K = c.assemble.matrix()
    K = c.assemble.matrix(q, resize=b.assemble.matrix(), pressure=2.0)
    r = c.assemble.vector(q)
    r = c.assemble.vector(q, resize=b.assemble.vector(), pressure=2.0)
    F = c.results.kinematics

    assert K.shape == (81, 81)
    assert r.shape == (81, 1)
    assert F[0].shape == (3, 3, 4, 24)

    c._update(v, q)
    assert np.allclose(v[0].values, q[0].values)

    np.random.seed(156)
    w = fem.FieldsMixed(h)
    w[0].values = np.random.rand(*w[0].values.shape) / 10

    c._update(w, v)
    assert np.allclose(w[0].values, v[0].values)

    c["pressure"].update(1.0)


def pre(dim, bulk=2):
    umat = fem.NeoHooke(mu=1, bulk=bulk)

    m = fem.Cube(n=3)
    r = fem.RegionHexahedron(m)
    u = fem.Field(r, dim=dim)

    np.random.seed(156)
    u.values = np.random.rand(*u.values.shape) / 10

    return umat, fem.FieldContainer([u])


def pre_axi(bulk=2):
    umat = fem.NeoHooke(mu=1, bulk=bulk)

    m = fem.Rectangle(n=3)
    r = fem.RegionQuad(m)
    u = fem.FieldAxisymmetric(r, dim=2)

    np.random.seed(156)
    u.values = np.random.rand(*u.values.shape) / 10

    return umat, fem.FieldContainer([u])


def pre_planestrain(bulk=2):
    umat = fem.NeoHooke(mu=1, bulk=bulk)

    m = fem.Rectangle(n=3)
    r = fem.RegionQuad(m)
    u = fem.FieldPlaneStrain(r)

    np.random.seed(156)
    u.values = np.random.rand(*u.values.shape) / 10

    return umat, fem.FieldContainer([u])


def pre_mixed(dim):
    umat = fem.ThreeFieldVariation(fem.NeoHooke(mu=1, bulk=2))

    m = fem.Cube(n=3)
    r = fem.RegionHexahedron(m)
    u = fem.FieldsMixed(r, n=3)

    np.random.seed(156)
    u[0].values = np.random.rand(*u[0].values.shape) / 10
    u[1].values = np.random.rand(*u[1].values.shape) / 10
    u[2].values = np.random.rand(*u[2].values.shape) / 10

    return umat, u


def test_solidbody():
    umat, u = pre(dim=3)
    b = fem.SolidBody(umat=umat, field=u, statevars=np.ones(5))

    for parallel in [False, True]:
        kwargs = {"parallel": parallel}

        r1 = b.assemble.vector(u, **kwargs)
        assert r1.shape == (81, 1)

        r1b = b.results.force
        assert np.allclose(r1.toarray(), r1b.toarray())

        r2 = b.assemble.vector(**kwargs)
        assert np.allclose(r1.toarray(), r2.toarray())

        K1 = b.assemble.matrix(u, **kwargs)
        assert K1.shape == (81, 81)

        K1b = b.results.stiffness
        assert np.allclose(K1.toarray(), K1b.toarray())

        K2 = b.assemble.matrix(**kwargs)
        assert np.allclose(K1.toarray(), K2.toarray())

        P1 = b.results.stress
        P2 = b.evaluate.gradient()
        P2 = b.evaluate.gradient(u)
        assert np.allclose(P1, P2)

        A1 = b.results.elasticity
        A2 = b.evaluate.hessian()
        A2 = b.evaluate.hessian(u)
        assert np.allclose(A1, A2)

        F1 = b.results.kinematics
        F2 = b._extract(u)
        assert np.allclose(F1, F2)

        s1 = b.evaluate.cauchy_stress()
        s2 = b.evaluate.cauchy_stress(u)
        assert np.allclose(s1, s2)

        t1 = b.evaluate.kirchhoff_stress()
        t2 = b.evaluate.kirchhoff_stress(u)
        assert np.allclose(t1, t2)


def test_solidbody_incompressible():
    umat, u = pre(dim=3, bulk=None)
    b = fem.SolidBodyNearlyIncompressible(
        umat=umat, field=u, bulk=5000, statevars=np.ones(5)
    )

    umat = fem.OgdenRoxburgh(fem.NeoHooke(mu=1, bulk=5000), r=3, m=1, beta=0)
    ax = umat.plot(
        ux=fem.math.linsteps([1, 1.5, 1, 2, 1, 2.5, 1], num=15),
        ps=None,
        bx=None,
    )

    umat = fem.OgdenRoxburgh(fem.NeoHooke(mu=1), r=3, m=1, beta=0)
    b = fem.SolidBodyNearlyIncompressible(
        umat=umat,
        field=u,
        bulk=5000,
        state=fem.StateNearlyIncompressible(u),
        density=1.0,
    )

    M = b.assemble.mass()
    assert M.shape == (81, 81)

    for parallel in [False, True]:
        kwargs = {"parallel": parallel}

        r1 = b.assemble.vector(u, **kwargs)
        assert r1.shape == (81, 1)

        r1b = b.results.force
        assert np.allclose(r1.toarray(), r1b.toarray())

        r2 = b.assemble.vector(**kwargs)
        assert np.allclose(r1.toarray(), r2.toarray())

        K1 = b.assemble.matrix(u, **kwargs)
        assert K1.shape == (81, 81)

        K1b = b.results.stiffness
        assert np.allclose(K1.toarray(), K1b.toarray())

        K2 = b.assemble.matrix(**kwargs)
        assert np.allclose(K1.toarray(), K2.toarray())

        P1 = b.results.stress
        P2 = b.evaluate.gradient()
        P2 = b.evaluate.gradient(u)
        assert np.allclose(P1, P2)

        A1 = b.results.elasticity
        A2 = b.evaluate.hessian()
        A2 = b.evaluate.hessian(u)
        assert np.allclose(A1, A2)

        F1 = b.results.kinematics
        F2 = b._extract(u)
        assert np.allclose(F1, F2)

        p1 = b.evaluate.stress()
        p2 = b.evaluate.stress(u)
        assert np.allclose(p1, p2)

        s1 = b.evaluate.cauchy_stress()
        s2 = b.evaluate.cauchy_stress(u)
        assert np.allclose(s1, s2)

        t1 = b.evaluate.kirchhoff_stress()
        t2 = b.evaluate.kirchhoff_stress(u)
        assert np.allclose(t1, t2)


def test_solidbody_axi_incompressible():
    umat, u = pre_axi(bulk=None)
    b = fem.SolidBodyNearlyIncompressible(umat=umat, field=u, bulk=5000)
    b = fem.SolidBodyNearlyIncompressible(
        umat=umat, field=u, bulk=5000, state=fem.StateNearlyIncompressible(u)
    )

    for parallel in [False, True]:
        kwargs = {"parallel": parallel}

        r1 = b.assemble.vector(u, **kwargs)
        assert r1.shape == (18, 1)

        r2 = b.assemble.vector(**kwargs)
        assert np.allclose(r1.toarray(), r2.toarray())

        K1 = b.assemble.matrix(u, **kwargs)
        assert K1.shape == (18, 18)

        K2 = b.assemble.matrix(**kwargs)
        assert np.allclose(K1.toarray(), K2.toarray())

        P1 = b.results.stress
        P2 = b.evaluate.gradient()
        P2 = b.evaluate.gradient(u)
        assert np.allclose(P1, P2)

        A1 = b.results.elasticity
        A2 = b.evaluate.hessian()
        A2 = b.evaluate.hessian(u)
        assert np.allclose(A1, A2)

        F1 = b.results.kinematics
        F2 = b._extract(u)
        assert np.allclose(F1, F2)

        s1 = b.evaluate.cauchy_stress()
        s2 = b.evaluate.cauchy_stress(u)
        assert np.allclose(s1, s2)

        t1 = b.evaluate.kirchhoff_stress()
        t2 = b.evaluate.kirchhoff_stress(u)
        assert np.allclose(t1, t2)


def volumetric_functions(bulk):
    "The volumetric parts of the strain energy density function and its derivatives."

    return {
        "volume-ratio": (
            lambda J: bulk * (J - 1) ** 2 / 2,
            lambda J: bulk * (J - 1),
            lambda J: bulk,
        ),
        "stretch": (
            lambda J: 9 * bulk * (J ** (1 / 3) - 1) ** 2 / 2,
            lambda J: 3 * bulk * (J ** (1 / 3) - 1) / J ** (2 / 3),
            lambda J: bulk * (2 - J ** (1 / 3)) / J ** (5 / 3),
        ),
        "log": (
            lambda J: bulk * np.log(J) ** 2 / 2,
            lambda J: bulk * np.log(J) / J,
            lambda J: bulk * (1 - np.log(J)) / J**2,
        ),
    }


def custom_volumetric(bulk, kind):
    "A custom volumetric part with the functions of a built-in kind."

    U, dUdJ, d2UdJdJ = volumetric_functions(bulk)[kind]

    class CustomVolumetricStrainEnergy(fem.VolumetricStrainEnergy):
        def __init__(self):
            pass

        def __call__(self, J):
            return U(J)

        def dUdJ(self, J):
            return dUdJ(J)

        def d2UdJdJ(self, J):
            return d2UdJdJ(J)

    return CustomVolumetricStrainEnergy()


def test_solidbody_incompressible_volumetric_homogeneous():
    "A homogeneous deformation is equal to the one of the displacement formulation."

    mu, bulk = 1.0, 5.0
    region = fem.RegionHexahedron(fem.Cube(n=2))

    for kind, (U, dUdJ, d2UdJdJ) in volumetric_functions(bulk).items():
        for move in [0.4, -0.3]:
            field = fem.FieldContainer([fem.Field(region, dim=3)])
            solid = fem.SolidBodyNearlyIncompressible(
                fem.NeoHooke(mu=mu), field, bulk=bulk, volumetric=kind
            )

            field_ref = fem.FieldContainer([fem.Field(region, dim=3)])
            umat_ref = fem.NeoHooke(mu=mu, bulk=bulk, volumetric=kind)
            solid_ref = fem.SolidBody(umat_ref, field_ref)

            for item in [solid, solid_ref]:
                boundaries = fem.dof.uniaxial(item.field, move=move)
                step = fem.Step(items=[item], boundaries=boundaries)
                fem.Job(steps=[step]).evaluate()

            J = solid.results.state.J
            assert not np.allclose(J, 1)
            assert np.allclose(J, fem.math.det(field.extract()[0]))
            assert np.allclose(solid.results.state.p, dUdJ(J))

            assert np.allclose(field[0].values, field_ref[0].values)
            assert np.allclose(
                solid.evaluate.cauchy_stress(), solid_ref.evaluate.cauchy_stress()
            )


def test_solidbody_incompressible_volumetric_potential():
    "The vector and the matrix are the derivatives of the mean dilatation potential."

    bulk = 5.0
    umat = fem.NeoHooke(mu=1)
    region = fem.RegionHexahedron(fem.Cube(n=2))
    rng = np.random.default_rng(1195)

    def potential(field, U):
        F = field.extract()
        dV = field.region.dV
        V = dV.sum(axis=0)
        v = (fem.math.det(F[0]) * dV).sum(axis=0)
        return np.sum(umat.function(F)[0] * dV) + np.sum(V * U(v / V))

    for kind, (U, dUdJ, d2UdJdJ) in volumetric_functions(bulk).items():
        field = fem.FieldContainer([fem.Field(region, dim=3)])
        field[0].values[:] = 0.1 * rng.random(field[0].values.shape)
        x = field[0].values.copy()

        for kwargs in [
            dict(bulk=bulk, volumetric=kind),
            dict(volumetric=fem.VolumetricStrainEnergy(bulk=bulk, kind=kind)),
            dict(volumetric=custom_volumetric(bulk, kind)),
        ]:
            field[0].values[:] = x
            solid = fem.SolidBodyNearlyIncompressible(umat, field, **kwargs)

            r = solid.assemble.vector(field).toarray().ravel()
            K = solid.assemble.matrix(field).toarray()

            # internal fields of the current deformation
            J = solid.results.state.J
            assert not np.allclose(J, 1)
            assert np.allclose(J, solid.results.state.volume() / solid.V)
            assert np.allclose(solid.results.state.p, dUdJ(J))

            # directional derivatives by central differences
            dx = rng.random(x.shape) - 0.5
            eps = 1e-6
            Pi = []
            rr = []

            for sign in [1, -1]:
                field[0].values[:] = x + sign * eps * dx
                Pi.append(potential(field, U))
                rr.append(solid.assemble.vector(field).toarray().ravel())

            dPi = (Pi[0] - Pi[1]) / (2 * eps)
            dr = (rr[0] - rr[1]) / (2 * eps)

            assert np.isclose(r @ dx.ravel(), dPi, rtol=1e-6)
            assert np.allclose(K @ dx.ravel(), dr, rtol=1e-5, atol=1e-8)


def test_solidbody_incompressible_volumetric_custom():
    "The custom volumetric parts are equal to the built-in kinds."

    bulk = 5000.0
    region = fem.RegionHexahedron(fem.Cube(n=3))

    for kind in volumetric_functions(bulk).keys():
        results = []

        for kwargs in [
            dict(bulk=bulk, volumetric=kind),
            dict(volumetric=custom_volumetric(bulk, kind)),
        ]:
            field = fem.FieldContainer([fem.Field(region, dim=3)])
            solid = fem.SolidBodyNearlyIncompressible(
                fem.NeoHooke(mu=1), field, **kwargs
            )
            boundaries = fem.dof.uniaxial(field, move=0.3, clamped=True)
            step = fem.Step(items=[solid], boundaries=boundaries)
            job = fem.Job(steps=[step]).evaluate()

            assert np.isclose(job.fnorms[0][-1], 0)
            results.append(
                [field[0].values, solid.results.state.J, solid.results.state.p]
            )

        for value, value_custom in zip(*results):
            assert np.allclose(value, value_custom)


def test_solidbody_incompressible_volumetric_mixed():
    """The Newton-Rhapson iterations are identical to the ones of the three-field
    formulation with cell-wise constant dual fields (consistent linearization)."""

    bulk = 5000.0

    class Iterates(fem.Plugin):
        "Store the displacements of all iterations of all substeps."

        def __init__(self):
            self.u = []

        def before_newton(self, context, state):
            self.u.append([])

        def after_iteration(self, context, state):
            self.u[-1].append(state.x[0].values.copy())

    models = [
        (fem.RegionHexahedron(fem.Cube(n=3)), fem.Field, False),
        (fem.RegionQuad(fem.Rectangle(n=4)), fem.FieldPlaneStrain, True),
    ]

    for region, Field, planestrain in models:
        for kind in volumetric_functions(bulk).keys():
            umat = fem.NeoHooke(mu=1)
            fields = [
                fem.FieldContainer([Field(region, dim=region.mesh.dim)]),
                fem.FieldsMixed(region, n=3, planestrain=planestrain),
            ]
            solids = [
                fem.SolidBodyNearlyIncompressible(
                    umat, fields[0], bulk=bulk, volumetric=kind
                ),
                fem.SolidBody(
                    fem.NearlyIncompressible(umat, bulk=bulk, volumetric=kind),
                    fields[1],
                ),
            ]
            iterates = []

            for field, solid in zip(fields, solids):
                boundaries = fem.dof.uniaxial(field, clamped=True, sym=False)
                ramp = {boundaries["move"]: [-0.2, -0.4]}
                step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
                plugin = Iterates()
                fem.Job(steps=[step], plugins=[plugin]).evaluate()
                iterates.append(plugin.u)

            for u, u_mixed in zip(*iterates):
                # the norms of the residuals and hence, the number of iterations differ
                assert abs(len(u) - len(u_mixed)) <= 1
                for ui, ui_mixed in zip(u, u_mixed):
                    assert np.allclose(ui, ui_mixed, rtol=0, atol=1e-10)

            # the internal fields of the converged solution
            state = solids[0].results.state
            J, p = state.J, state.p
            assert np.allclose(J, state.volume() / solids[0].V)
            assert np.allclose(p, volumetric_functions(bulk)[kind][1](J))


def test_solidbody_incompressible_volumetric_errors():
    "Missing, unknown or ambiguous arguments of the volumetric part raise errors."

    field = fem.FieldContainer([fem.Field(fem.RegionHexahedron(fem.Cube(n=2)), dim=3)])
    umat = fem.NeoHooke(mu=1)

    for kind in ["volume-ratio", "stretch", "log"]:
        with pytest.raises(ValueError, match="bulk"):
            fem.SolidBodyNearlyIncompressible(umat, field, volumetric=kind)

    with pytest.raises(ValueError, match="Unknown"):
        fem.SolidBodyNearlyIncompressible(umat, field, bulk=5000, volumetric="linear")

    # an instance holds its own bulk modulus
    with pytest.raises(ValueError, match="bulk modulus must be None"):
        fem.SolidBodyNearlyIncompressible(
            umat,
            field,
            bulk=5000,
            volumetric=fem.VolumetricStrainEnergy(bulk=5000, kind="stretch"),
        )

    # the volumetric part of a kind uses the current bulk modulus
    solid = fem.SolidBodyNearlyIncompressible(umat, field, bulk=5000)
    assert isinstance(solid.volumetric, fem.VolumetricStrainEnergy)
    assert solid.volumetric.kind == "volume-ratio"
    assert np.isclose(solid.volumetric.dUdJ(2.0), 5000)
    assert np.isclose(solid.volumetric.d2UdJdJ(2.0), 5000)

    solid.bulk = 100
    assert solid.volumetric.bulk == 100
    assert np.isclose(solid.volumetric.dUdJ(2.0), 100)

    # an instance is used as given
    volumetric = custom_volumetric(5000, "log")
    solid = fem.SolidBodyNearlyIncompressible(umat, field, volumetric=volumetric)
    assert solid.bulk is None
    assert solid.volumetric is volumetric


def test_solidbody_incompressible_volumetric_restore_revolve():
    "The volumetric part re-initializes the internal fields and it is revolved."

    bulk = 50.0
    U, dUdJ, d2UdJdJ = volumetric_functions(bulk)["log"]
    region = fem.RegionQuad(fem.Rectangle(n=4))

    for kwargs in [
        dict(bulk=bulk, volumetric="log"),
        dict(volumetric=custom_volumetric(bulk, "log")),
    ]:
        field = fem.FieldContainer([fem.FieldAxisymmetric(region, dim=2)])
        solid = fem.SolidBodyNearlyIncompressible(fem.NeoHooke(mu=1), field, **kwargs)
        boundaries = fem.dof.uniaxial(field, move=-0.2, clamped=True, sym=False)
        step = fem.Step(items=[solid], boundaries=boundaries)
        fem.Job(steps=[step]).evaluate()

        # re-initialize the internal fields by the restored deformation
        checkpoint = solid.checkpoint()
        solid.results.state.p[:] = 0
        solid.restore(checkpoint, restore_state=False)

        J = solid.results.state.J
        assert not np.allclose(J, 1)
        assert np.allclose(J, checkpoint["results.state.J"])
        assert np.allclose(solid.results.state.p, dUdJ(J))

        # the volumetric part is passed to the revolved solid body
        new_solid = solid.revolve(n=5, phi=90)
        assert new_solid.bulk is solid.bulk
        assert new_solid._volumetric is solid._volumetric

        J = new_solid.results.state.J
        assert np.allclose(new_solid.volumetric.dUdJ(J), dUdJ(J))
        assert np.allclose(new_solid.volumetric.d2UdJdJ(J), d2UdJdJ(J))


def test_solidbody_axi():
    umat, u = pre_axi()
    b = fem.SolidBody(umat=umat, field=u)

    for parallel in [False, True]:
        kwargs = {"parallel": parallel}

        r1 = b.assemble.vector(u, **kwargs)
        assert r1.shape == (18, 1)

        r2 = b.assemble.vector(**kwargs)
        assert np.allclose(r1.toarray(), r2.toarray())

        r3 = b.assemble.vector(**kwargs, block=False, apply=sum)
        assert np.allclose(r1.toarray(), r3.toarray())

        K1 = b.assemble.matrix(u, **kwargs)
        assert K1.shape == (18, 18)

        K2 = b.assemble.matrix(**kwargs)
        assert np.allclose(K1.toarray(), K2.toarray())

        K3 = b.assemble.matrix(**kwargs, block=False, apply=sum)
        assert np.allclose(K1.toarray(), K3.toarray())

        P1 = b.results.stress
        P2 = b.evaluate.gradient()
        P2 = b.evaluate.gradient(u)
        assert np.allclose(P1, P2)

        A1 = b.results.elasticity
        A2 = b.evaluate.hessian()
        A2 = b.evaluate.hessian(u)
        assert np.allclose(A1, A2)

        F1 = b.results.kinematics
        F2 = b._extract(u)
        assert np.allclose(F1, F2)

        s1 = b.evaluate.cauchy_stress()
        s2 = b.evaluate.cauchy_stress(u)
        assert np.allclose(s1, s2)

        t1 = b.evaluate.kirchhoff_stress()
        t2 = b.evaluate.kirchhoff_stress(u)
        assert np.allclose(t1, t2)


def test_solidbody_planestrain():
    umat, u = pre_planestrain(bulk=None)
    b = fem.SolidBodyNearlyIncompressible(umat=umat, field=u, bulk=5000)
    b = fem.SolidBodyNearlyIncompressible(
        umat=umat, field=u, bulk=5000, state=fem.StateNearlyIncompressible(u)
    )

    for parallel in [False, True]:
        kwargs = {"parallel": parallel}

        r1 = b.assemble.vector(u, **kwargs)
        assert r1.shape == (18, 1)

        r2 = b.assemble.vector(**kwargs)
        assert np.allclose(r1.toarray(), r2.toarray())

        K1 = b.assemble.matrix(u, **kwargs)
        assert K1.shape == (18, 18)

        K2 = b.assemble.matrix(**kwargs)
        assert np.allclose(K1.toarray(), K2.toarray())

        P1 = b.results.stress
        P2 = b.evaluate.gradient()
        P2 = b.evaluate.gradient(u)
        assert np.allclose(P1, P2)

        A1 = b.results.elasticity
        A2 = b.evaluate.hessian()
        A2 = b.evaluate.hessian(u)
        assert np.allclose(A1, A2)

        F1 = b.results.kinematics
        F2 = b._extract(u)
        assert np.allclose(F1, F2)

        s1 = b.evaluate.cauchy_stress()
        s2 = b.evaluate.cauchy_stress(u)
        assert np.allclose(s1, s2)

        t1 = b.evaluate.kirchhoff_stress()
        t2 = b.evaluate.kirchhoff_stress(u)
        assert np.allclose(t1, t2)


def test_solidbody_mixed():
    umat, u = pre_mixed(dim=3)
    b = fem.SolidBody(umat=umat, field=u)
    g = fem.SolidBodyForce(field=u, values=[9810, 0, 0], scale=7.85e-9)

    g.update([9810, 0, 0])
    g["values"].update([9810, 0, 0])
    g["scale"].update(7.85e-9)

    g.assemble.vector()

    for parallel in [False, True]:
        kwargs = {"parallel": parallel}

        r1 = b.assemble.vector(u, **kwargs)
        r1 = b.assemble.vector(u, items=3, **kwargs)
        assert r1.shape == (97, 1)

        r2 = b.assemble.vector(**kwargs)
        assert np.allclose(r1.toarray(), r2.toarray())

        K1 = b.assemble.matrix(u, **kwargs)
        K1 = b.assemble.matrix(u, items=6, **kwargs)
        assert K1.shape == (97, 97)

        K2 = b.assemble.matrix(**kwargs)
        assert np.allclose(K1.toarray(), K2.toarray())

        P1 = b.results.stress
        P2 = b.evaluate.gradient()
        P2 = b.evaluate.gradient(u)
        for p1, p2 in zip(P1, P2):
            assert np.allclose(p1, p2)

        A1 = b.results.elasticity
        A2 = b.evaluate.hessian()
        A2 = b.evaluate.hessian(u)
        for a1, a2 in zip(A1, A2):
            if a1 is None:
                assert a2 is None
            else:
                assert np.allclose(a1, a2)

        F1 = b.results.kinematics
        F2 = b._extract(u)
        for f1, f2 in zip(F1, F2):
            assert np.allclose(f1, f2)

        s1 = b.evaluate.cauchy_stress()
        s2 = b.evaluate.cauchy_stress(u)
        assert np.allclose(s1, s2)

        t1 = b.evaluate.kirchhoff_stress()
        t2 = b.evaluate.kirchhoff_stress(u)
        assert np.allclose(t1, t2)

        rg1 = g.assemble.vector(u, **kwargs)
        assert rg1.shape == (97, 1)

        Kg1 = g.assemble.matrix(u, **kwargs)
        assert Kg1.shape == (97, 97)

        rg2 = g.assemble.vector(**kwargs)
        assert rg1.shape == (97, 1)
        assert np.allclose(rg1.toarray(), rg2.toarray())

        Kg2 = g.assemble.matrix(**kwargs)
        assert Kg1.shape == (97, 97)
        assert np.allclose(Kg1.toarray(), Kg2.toarray())


def test_load():
    for axi in [False, True]:
        if axi:
            umat, field = pre(dim=3)
        else:
            umat, field = pre_axi()

        mask = field.region.mesh.points[:, 0] == 1
        values = 0.1

        if axi:
            values *= 0.025

        body = fem.SolidBody(umat, field)

        load = fem.PointLoad(field, [], values=values, axisymmetric=axi)
        load = fem.PointLoad(field, mask, values=values, axisymmetric=axi)
        bounds = {"fix": fem.Boundary(field[0], fx=lambda x: x == 0)}
        dof0, dof1 = fem.dof.partition(field, bounds)

        res = fem.newtonraphson(items=[body, load], dof0=dof0, dof1=dof1)

        assert res.success

    plotter = load.plot(plotter=field.region.mesh.plot(off_screen=True))

    load.update([0, 0.1])
    load["values"].update([0, 0.1])
    plotter = load.plot(plotter=field.region.mesh.plot(off_screen=True))


def test_view():
    mesh = fem.Rectangle(n=3)
    region = fem.RegionQuad(mesh)

    field = fem.FieldContainer([fem.FieldPlaneStrain(region, dim=2)])
    umat = fem.NeoHooke(mu=1, bulk=2)
    solid = fem.SolidBody(umat, field)
    plotter = solid.plot("Principal Values of Cauchy Stress", off_screen=True)
    # img = solid.screenshot(transparent_background=True)
    # ax = solid.imshow()

    field = fem.FieldContainer([fem.Field(region, dim=2)])
    umat = fem.LinearElasticPlaneStress(E=1, nu=0.3)

    solid = fem.SolidBody(umat, field)
    plotter = solid.plot("Equivalent of Stress", off_screen=True)

    solid = fem.SolidBodyNearlyIncompressible(umat, field, bulk=0)
    plotter = solid.plot("Kirchhoff Stress", off_screen=True)


def test_threefield():
    field = fem.FieldsMixed(fem.RegionHexahedron(fem.Cube(n=3)), n=3)
    boundaries = fem.dof.uniaxial(field, clamped=True)
    umat = fem.NearlyIncompressible(fem.NeoHooke(mu=1), bulk=5000)
    solid = fem.SolidBody(umat, field)
    step = fem.Step(items=[solid], boundaries=boundaries)
    job = fem.Job(steps=[step]).evaluate()
    assert np.isclose(job.fnorms[0][-1], 0)

    field = fem.FieldsMixed(fem.RegionHexahedron(fem.Cube(n=3)), n=3)
    boundaries = fem.dof.uniaxial(field, clamped=True)
    umat = fem.ThreeFieldVariation(fem.NeoHooke(mu=1, bulk=5000))
    solid = fem.SolidBody(umat, field)
    step = fem.Step(items=[solid], boundaries=boundaries)
    job = fem.Job(steps=[step]).evaluate()
    assert np.isclose(job.fnorms[0][-1], 0)


def test_threefield_volumetric():
    "A homogeneous deformation is equal to the one of the displacement formulation."

    mu, bulk = 1.0, 5.0
    region = fem.RegionHexahedron(fem.Cube(n=2))

    for kind in ["volume-ratio", "stretch", "log"]:
        for move in [0.4, -0.3]:
            field = fem.FieldsMixed(region, n=3)
            umat = fem.NearlyIncompressible(
                fem.NeoHooke(mu=mu), bulk=bulk, volumetric=kind
            )
            solid = fem.SolidBody(umat, field)

            field_ref = fem.FieldContainer([fem.Field(region, dim=3)])
            umat_ref = fem.NeoHooke(mu=mu, bulk=bulk, volumetric=kind)
            solid_ref = fem.SolidBody(umat_ref, field_ref)

            for item in [solid, solid_ref]:
                boundaries = fem.dof.uniaxial(item.field, move=move)
                step = fem.Step(items=[item], boundaries=boundaries)
                job = fem.Job(steps=[step]).evaluate()
                assert np.isclose(job.fnorms[0][-1], 0)

            J = fem.math.det(field_ref.extract()[0])
            assert not np.allclose(J, 1)
            assert np.allclose(field[0].values, field_ref[0].values)
            assert np.allclose(field[1].values, umat_ref.volumetric.dUdJ(J.mean()))
            assert np.allclose(field[2].values, J.mean())


def test_solidbody_cauchy_stress():
    field = fem.FieldsMixed(fem.RegionHexahedron(fem.Cube(n=3)), n=3)
    region_stress = fem.RegionHexahedronBoundary(
        mesh=field.region.mesh,
        only_surface=True,
        mask=field.region.mesh.x == 1,
    )
    field_boundary = fem.FieldContainer([fem.Field(region_stress, dim=3)])
    boundaries = dict(left=fem.Boundary(field[0], fx=0))
    umat = fem.NearlyIncompressible(fem.NeoHooke(mu=1), bulk=5000)
    solid = fem.SolidBody(umat, field)

    resize_matrix = csr_matrix(([0.0], ([0], [0])), shape=(100, 100))
    resize_vector = csr_matrix(([0.0], ([0], [0])), shape=(100, 1))

    for cauchy_stress in [None, np.zeros((3, 3))]:
        stress = fem.SolidBodyCauchyStress(
            field=field_boundary, cauchy_stress=cauchy_stress
        )
        matrix = stress.assemble.matrix(field, resize=resize_matrix)
        vector = stress.assemble.vector(field, resize=resize_vector)
        stress._update(other_field=field, field=field_boundary)

        assert matrix.shape == (100, 100)
        assert vector.shape == (100, 1)

        stress.update(np.eye(3))
        stress["cauchy_stress"].update(np.eye(3))

    table = (
        fem.math.linsteps([1], num=0, axis=2, axes=9)
        + fem.math.linsteps([1], num=0, axis=6, axes=9)
    ).reshape(-1, 3, 3)
    step = fem.Step(
        items=[solid, stress], ramp={stress: 1 * table}, boundaries=boundaries
    )
    fem.Job(steps=[step]).evaluate()

    assert np.isclose(field[0].values.max(), 0.971866)


def test_truss():

    mesh = fem.Mesh(
        points=[[0, 0], [1, 1], [2.0, 0]], cells=[[0, 1], [1, 2]], cell_type="line"
    )
    region = fem.RegionTruss(mesh)
    field = fem.Field(region, dim=2).as_container()
    boundaries = fem.BoundaryDict(fixed=fem.Boundary(field[0], fy=0))

    umat = fem.LinearElastic1D(E=np.ones(2))
    truss = fem.TrussBody(umat, field, area=np.ones(2))
    load = fem.PointLoad(field, [1])

    move = fem.math.linsteps([0, -0.1], num=5, axis=1, axes=2)
    step = fem.Step(items=[truss, load], ramp={load: move}, boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()

    assert np.isclose(field[0].values[1, 1], -0.16302376)

    hess = truss.evaluate.hessian(field)
    fem.TrussBody(umat, field, area=[1, 1], statevars=[0, 0])


def test_checkpoint():

    mesh = fem.Rectangle(b=(3, 1), n=(7, 3))
    region = fem.RegionQuad(mesh)
    field = fem.FieldContainer([fem.FieldPlaneStrain(region, dim=2)])

    umat = fem.NeoHooke(mu=1, bulk=2)
    solid = fem.SolidBody(umat=umat, field=field)

    # 1. vertical compression
    boundaries = fem.dof.uniaxial(field, clamped=True, sym=False, axis=1)
    ramp = {boundaries["move"]: fem.math.linsteps([0, -0.2], num=2)}
    step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()

    # checkpoint the current state of deformation
    checkpoint = solid.checkpoint()

    # 2a. horizontal shear (right)
    boundaries = fem.dof.shear(field, sym=False, moves=(0, 0, -0.2))
    ramp = {boundaries["move"]: fem.math.linsteps([0, 1], num=2)}
    step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()

    # (1.) restore compression without shear
    solid.restore(checkpoint)

    # 2b. horizontal shear (left)
    boundaries = fem.dof.shear(field, sym=False, moves=(0, 0, -0.2))
    ramp = {boundaries["move"]: fem.math.linsteps([0, -1], num=2)}
    step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()


def test_checkpoint_x0():

    mesh = fem.Rectangle(n=2)
    region = fem.RegionQuad(mesh)
    field = fem.FieldContainer([fem.FieldPlaneStrain(region, dim=2)])

    global_field = fem.field.merge([field])

    umat = fem.NeoHooke(mu=1, bulk=2)
    solid = fem.SolidBody(umat=umat, field=field)

    # test checkpoint/restore with a global field x0
    checkpoint = solid.checkpoint()

    boundaries = fem.dof.uniaxial(global_field)
    step = fem.Step(items=[solid], boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()

    solid.restore(checkpoint)

    # test if global field x0 is restored: solid --> field --> x0
    assert np.allclose(global_field[0].values, 0)

    # run the same job again
    boundaries = fem.dof.uniaxial(global_field, move=-0.2)
    step = fem.Step(items=[solid], boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()


def test_checkpoint_incompressible():

    mesh = fem.Rectangle(b=(3, 1), n=(7, 3))
    region = fem.RegionQuad(mesh)
    field = fem.FieldContainer([fem.FieldPlaneStrain(region, dim=2)])

    umat = fem.NeoHooke(mu=1)
    solid = fem.SolidBodyNearlyIncompressible(umat=umat, field=field, bulk=5000)

    # 1. vertical compression
    boundaries = fem.dof.uniaxial(field, clamped=True, sym=False, axis=1)
    ramp = {boundaries["move"]: fem.math.linsteps([0, -0.2], num=2)}
    step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()

    # checkpoint the current state of deformation
    checkpoint = solid.checkpoint()

    # 2a. horizontal shear (right)
    boundaries = fem.dof.shear(field, sym=False, moves=(0, 0, -0.2))
    ramp = {boundaries["move"]: fem.math.linsteps([0, 1], num=2)}
    step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()

    # (1.) restore compression without shear
    solid.restore(checkpoint)

    # 2b. horizontal shear (left)
    boundaries = fem.dof.shear(field, sym=False, moves=(0, 0, -0.2))
    ramp = {boundaries["move"]: fem.math.linsteps([0, -1], num=2)}
    step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()


def test_axi_to_3d():

    mesh = fem.Rectangle(n=6)
    field = fem.FieldContainer([fem.FieldAxisymmetric(fem.RegionQuad(mesh), dim=2)])

    umat = fem.NeoHookeCompressible(mu=1, lmbda=2)
    solid = fem.SolidBody(umat=umat, field=field)

    boundaries = fem.dof.uniaxial(solid.field, clamped=True, sym=False)
    step = fem.Step(items=[solid], boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()

    new_solid = solid.revolve(n=11, phi=180)
    new_solid = solid.revolve(n=11, phi=fem.math.linsteps([0, 180], num=10))

    boundaries = fem.dof.uniaxial(new_solid.field, clamped=True, sym=(0, 0, 1))

    step = fem.Step(items=[new_solid], boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()

    solid.field.x0 = solid.field
    solid.revolve(n=11, phi=180, x0=solid.field.revolve(n=11, phi=180))
    with pytest.raises(ValueError):
        solid.revolve(n=11, phi=180)


def test_axi_to_3d_mixed():

    mesh = fem.Rectangle(n=6)
    field = fem.FieldsMixed(fem.RegionQuad(mesh), n=3, axisymmetric=True)

    umat = fem.NeoHooke(mu=1, bulk=20)
    solid = fem.SolidBody(umat=fem.ThreeFieldVariation(umat), field=field)

    boundaries = fem.dof.uniaxial(solid.field, clamped=True, sym=False)
    step = fem.Step(items=[solid], boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()

    with pytest.raises(ValueError):
        solid.revolve(n=11, phi=180)


def test_axi_to_3d_incompressible():

    mesh = fem.Rectangle(n=6)
    field = fem.FieldContainer([fem.FieldAxisymmetric(fem.RegionQuad(mesh), dim=2)])

    umat = fem.NeoHooke(mu=1)
    solid = fem.SolidBodyNearlyIncompressible(umat=umat, field=field, bulk=5000)

    boundaries = fem.dof.uniaxial(solid.field, clamped=True, sym=False)
    step = fem.Step(items=[solid], boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()

    new_solid = solid.revolve(n=11, phi=360)
    new_solid = solid.revolve(n=11, phi=180)
    new_solid = solid.revolve(n=11, phi=fem.math.linsteps([0, 180], num=10))

    boundaries = fem.dof.uniaxial(new_solid.field, clamped=True, sym=(0, 0, 1))

    step = fem.Step(items=[new_solid], boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()

    solid.field.x0 = None
    solid.revolve(n=11, phi=180, x0=solid.field.revolve(n=11, phi=180))
    with pytest.raises(ValueError):
        solid.revolve(n=11, phi=180)


def test_axi_to_3d_quadratic():

    mesh = fem.Rectangle(n=6).add_midpoints_edges().add_midpoints_faces()
    field = fem.FieldsMixed(fem.RegionBiQuadraticQuad(mesh), n=1, axisymmetric=True)

    umat = fem.NeoHooke(mu=1, bulk=20)
    solid = fem.SolidBody(umat, field=field)

    boundaries = fem.dof.uniaxial(solid.field, clamped=True, sym=False)
    step = fem.Step(items=[solid], boundaries=boundaries)
    fem.Job(steps=[step]).evaluate()

    solid.revolve(phi=180)
    solid.revolve(phi=360)


def test_axi_to_3d_statevars():
    "The state variables are repeated for the revolved quadrature points and cells."

    class Material(fem.ConstitutiveMaterial):
        "A material with state variables of a given shape (not evaluated here)."

        def __init__(self, shape):
            self.x = [np.eye(3), np.zeros(shape)]

    mesh = fem.Rectangle(n=4)
    field = fem.FieldContainer([fem.FieldAxisymmetric(fem.RegionQuad(mesh), dim=2)])
    nsegments = 3  # the number of cell revolutions

    for shape in [(0,), (6,), (2, 3)]:
        for Body, kwargs in [
            (fem.SolidBody, {}),
            (fem.SolidBodyNearlyIncompressible, {"bulk": 20.0}),
        ]:
            solid = Body(Material(shape), field, **kwargs)
            statevars = solid.results.statevars
            statevars[:] = np.arange(statevars.size).reshape(statevars.shape)

            new_solid = solid.revolve(n=nsegments + 1, phi=90)
            new_statevars = new_solid.results.statevars

            q, c = statevars.shape[-2:]
            assert new_statevars.shape == (*shape, 2 * q, nsegments * c)

            # each revolved cell (both layers of its quadrature points) takes the state
            # variables of its axisymmetric cell
            for segment in range(nsegments):
                for layer in range(2):
                    points = slice(layer * q, (layer + 1) * q)
                    cells = slice(segment * c, (segment + 1) * c)
                    assert np.allclose(new_statevars[..., points, cells], statevars)


def test_job_plugins():

    import matplotlib.pyplot as plt

    import felupe as fem

    mesh = fem.Rectangle(n=3)
    field = fem.FieldContainer([fem.FieldAxisymmetric(fem.RegionQuad(mesh), dim=2)])

    umat = fem.NeoHookeCompressible(mu=1, lmbda=2)
    solid = fem.SolidBody(umat=umat, field=field)

    boundaries = fem.dof.uniaxial(solid.field, clamped=True, sym=False)
    table = fem.math.linsteps([0, -0.1], num=5)
    step = fem.Step(
        items=[solid], boundaries=boundaries, ramp={boundaries["move"]: table}
    )

    class SimplePlugin:
        def __init__(self):
            self.ntriggered = 0

        def before_job(self, job, state):
            self.ntriggered += 100

        def after_job(self, job, state):
            self.ntriggered += 100

        def before_step(self, job, state):
            self.ntriggered += 10

        def after_step(self, job, state):
            self.ntriggered += 10

        def after_substep(self, job, state):
            self.ntriggered += 1

    recorder = SimplePlugin()

    def my_simple_plugin(job, state):
        assert state is not None

    curve = fem.CharacteristicCurvePlugin(boundary=boundaries["move"])
    curve_2 = fem.CharacteristicCurvePlugin(boundary=boundaries["move"], items=[solid])

    with pytest.raises(ValueError):
        curve.plot()

    base_plugin = fem.Plugin()
    animation_plugin = fem.AnimationWriterPlugin(
        [solid], name="Principal Values of Cauchy Stress", off_screen=True
    )

    animation_plugin = fem.AnimationWriterPlugin(
        [solid],
        filename="result.mp4",
        name="Principal Values of Cauchy Stress",
        off_screen=True,
        colors=["lightblue"],
    )

    job = fem.Job(
        steps=[step],
        plugins=[
            recorder,
            my_simple_plugin,
            curve,
            curve_2,
            base_plugin,
            # animation_plugin,
        ],
    )
    job.evaluate()

    assert recorder.ntriggered == (100 + 100) + (10 + 10) + 1 * 6

    fig, ax = curve.plot()
    plt.close(fig)

    fig, ax = curve.plot(gradient=True, swapaxes=True, xlabel="x", ylabel="y")
    plt.close(fig)


def test_thirdmediumcontactmixed():

    mesh = fem.Rectangle(n=3)
    region = fem.RegionQuad(mesh)

    for FieldDisplacement in [fem.FieldAxisymmetric, fem.FieldPlaneStrain]:
        field = fem.FieldContainer(
            [
                FieldDisplacement(region, dim=2),  # F
                fem.Field(region, dim=9),  # theta
            ],
            take=[0, 1, 1],
        )

        neo_hooke = fem.NeoHooke(mu=1, bulk=20)
        solid = fem.SolidBody(
            umat=fem.ThirdMediumContactMixed(
                material=neo_hooke,
                gamma=1e-5,
                alpha_r=1e-4,
                p_r=1e-2,
            ),
            field=field,
            grad=[True, False, True],
        )

        boundaries = fem.dof.uniaxial(solid.field, clamped=True, sym=False)
        step = fem.Step(items=[solid], boundaries=boundaries)
        fem.Job(steps=[step]).evaluate()


def test_solidbody_stress_2d():
    "The Cauchy stress of a 2d-field falls back to the Kirchhoff stress."

    region = fem.RegionQuad(fem.Rectangle(n=3))
    field = fem.FieldContainer([fem.Field(region, dim=2)])
    field[0].values[:] = 0.05 * np.random.default_rng(1).random(field[0].values.shape)

    for solid in [
        fem.SolidBody(fem.NeoHooke(mu=1, bulk=2), field),
        fem.SolidBodyNearlyIncompressible(fem.NeoHooke(mu=1), field, bulk=50),
    ]:
        with pytest.warns(UserWarning, match="2d-Field"):
            cauchy = solid.evaluate.cauchy_stress(field)

        assert np.allclose(cauchy, solid.evaluate.kirchhoff_stress(field))


def test_item_protocol():
    "All built-in items provide the interface of an item."

    mesh = fem.Cube(n=3)
    mesh.update(points=np.vstack([mesh.points, [2.0, 0.5, 0.5]]))
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    umat = fem.NeoHooke(mu=1, bulk=2)
    right = np.arange(mesh.npoints - 1)[mesh.points[:-1, 0] == 1]
    center = mesh.npoints - 1

    boundary = fem.RegionHexahedronBoundary(mesh, mask=mesh.points[:, 0] == 1)
    field_boundary = fem.FieldContainer([fem.Field(boundary, dim=3)])

    @fem.Form(v=field, u=field)
    def bilinearform():
        return [lambda v, u: fem.math.ddot(v, u)]

    items = [
        fem.SolidBody(umat, field),
        fem.SolidBodyNearlyIncompressible(umat, field, bulk=5000),
        fem.SolidBodyForce(field, values=[1.0, 0.0, 0.0]),
        fem.SolidBodyPressure(field_boundary, pressure=1.0),
        fem.SolidBodyCauchyStress(field_boundary),
        fem.PointLoad(field, points=right, values=[1.0, 0.0, 0.0]),
        fem.MultiPointConstraint(field, points=right, centerpoint=center),
        fem.MultiPointContact(field, points=right, centerpoint=center),
        fem.CartesianConstraint(field, points=right),
        fem.CylindricalConstraint(field, points=right),
        fem.ContactRigidPlane(field, right, center, normal=[-1, 0, 0]),
        fem.ContactRigidCylinder(field, right, center, radius=0.5, axis=[0, 0, 1]),
        fem.FormItem(bilinearform=bilinearform),
    ]

    temperature = fem.FieldContainer([fem.Field(region, dim=1)])
    thermal = fem.thermal.SolidBodyThermal(
        temperature,
        mass_density=1.0,
        specific_heat_capacity=1.0,
        thermal_conductivity=1.0,
    )
    temperature_boundary = fem.FieldContainer([fem.Field(boundary, dim=1)])
    items.extend(
        [
            thermal,
            fem.thermal.TimeStep(items=[thermal]),
            fem.thermal.SolidBodyHeatFlux(temperature_boundary, heat_flux=1.0),
            fem.thermal.SolidBodySurfaceHeatTransfer(
                temperature_boundary, coefficient=1.0, temperature=1.0
            ),
            fem.thermal.SolidBodySurfaceRadiation(
                temperature_boundary, emissivity=0.5, temperature=1.0
            ),
        ]
    )

    line = fem.mesh.Line(n=2)
    line.update(points=np.pad(line.points, ((0, 0), (0, 2))))
    truss = fem.FieldContainer([fem.Field(fem.RegionTruss(line), dim=3)])
    items.append(fem.TrussBody(fem.LinearElastic1D(E=1), truss, area=1.0))

    for item in items:
        assert isinstance(item, fem.mechanics.Item), type(item).__name__
        assert callable(item.assemble.vector)
        assert callable(item.assemble.matrix)
        assert hasattr(item.assemble, "multiplier")
        assert callable(item.results.update_statevars)

    # boundary conditions are no items
    assert not isinstance(fem.Boundary(field[0]), fem.mechanics.Item)


def test_newton_custom_check():
    "The state variables are updated after convergence, also with a custom check."

    region = fem.RegionHexahedron(fem.Cube(n=2))
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    umat = fem.LinearElasticPlasticIsotropicHardening(E=1.0, nu=0.3, sy=0.01, K=0.1)
    solid = fem.SolidBody(umat, field)
    boundaries, loadcase = fem.dof.uniaxial(
        field, move=0.05, clamped=True, return_loadcase=True
    )

    def check(
        dx, x, f, xtol, ftol, dof1=None, dof0=None, items=None, atol=0.0, reference=0.0
    ):
        "A custom check which ignores the items."
        return fem.tools._newton.check(
            dx, x, f, xtol, ftol, dof1, dof0, atol=atol, reference=reference
        )

    res = fem.newtonraphson(items=[solid], check=check, verbose=0, **loadcase)

    assert res.success
    assert solid.results.statevars is solid.results._statevars
    assert not np.allclose(solid.results.statevars, 0)


def test_timestep():
    "The time step item updates the time increment of all given items."

    # the time step item of the thermal module is the same class
    assert fem.TimeStep is fem.mechanics.TimeStep
    assert fem.thermal.TimeStep is fem.TimeStep

    region = fem.RegionQuad(fem.Rectangle(n=3))
    field = fem.FieldContainer([fem.Field(region, dim=2)])
    solid = fem.SolidBody(fem.NeoHooke(mu=1, bulk=2), field)
    load = fem.SolidBodyForce(field, values=[0.0, 0.0])

    time = fem.TimeStep(items=[solid, load])
    assert time.field is solid.field
    assert isinstance(time, fem.mechanics.Item)

    # a time increment of zero is valid
    for time_new, time_step in [(0.0, 0.0), (0.1, 0.1), (0.5, 0.4), (0.5, 0.0)]:
        time.update(time_new)
        assert time.time_old == time_new
        assert np.isclose(solid.time_step, time_step)
        assert np.isclose(load.time_step, time_step)

    # the old time is restored by a checkpoint
    checkpoint = time.checkpoint()
    time.update(1.0)
    time.restore(checkpoint)
    assert time.time_old == 0.5

    with pytest.raises(ValueError):
        time.update(0.4)


def test_timestep_position():
    "The position of the time step item in the list of items doesn't matter."

    def evaluate(position):
        mesh = fem.Rectangle(n=4)
        region = fem.RegionQuad(mesh)
        field = fem.FieldContainer([fem.Field(region, dim=1)])
        boundaries = fem.BoundaryDict(
            left=fem.Boundary(field[0], fx=0), right=fem.Boundary(field[0], fx=1)
        )
        solid = fem.thermal.SolidBodyThermal(
            field,
            mass_density=1.0,
            specific_heat_capacity=1.0,
            thermal_conductivity=1.0,
            time_step=0.0,
        )
        time = fem.TimeStep(items=[solid])
        items = {"first": [time, solid], "last": [solid, time], "ramp": [solid]}
        table = fem.math.linsteps([0, 1], num=4)
        step = fem.Step(
            items=items[position],
            ramp={boundaries["right"]: 10 * table, time: 0.1 * table},
            boundaries=boundaries,
        )
        fem.Job(steps=[step]).evaluate(x0=field, verbose=0)

        return field[0].values[:, 0], mesh.x

    first, x = evaluate("first")
    assert not np.allclose(first, 0)

    # the temperature is not stationary (the stationary solution is linear in x)
    assert not np.allclose(first, 10 * x)

    for position in ["last", "ramp"]:
        assert np.allclose(evaluate(position)[0], first)


def test_evaluate_solidbody():
    "Test EvaluateSolidBody methods, docstrings, and stress evaluations."

    mesh = fem.Cube(n=3)
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    umat = fem.NeoHooke(mu=1.0, bulk=2.0)
    solid = fem.SolidBody(umat, field)
    solid_inc = fem.SolidBodyNearlyIncompressible(umat, field, bulk=5000)

    for body in [solid, solid_inc]:
        # instance checks
        assert isinstance(body.evaluate, fem.mechanics.EvaluateSolidBody)
        assert isinstance(body.evaluate, fem.mechanics.Evaluate)

        # direct class instantiation
        evaluate = fem.mechanics.EvaluateSolidBody(body)
        assert evaluate.solid is body

        # docstrings exist on all methods
        assert evaluate.gradient.__doc__ is not None
        assert evaluate.hessian.__doc__ is not None
        assert evaluate.stress.__doc__ is not None
        assert evaluate.cauchy_stress.__doc__ is not None
        assert evaluate.kirchhoff_stress.__doc__ is not None

        # evaluate at undeformed state
        P = evaluate.gradient()
        A = evaluate.hessian()
        s = evaluate.cauchy_stress()
        t = evaluate.kirchhoff_stress()
        stress = evaluate.stress()

        assert np.allclose(stress, 0.0)
        assert np.allclose(s, 0.0)
        assert np.allclose(t, 0.0)
        assert np.allclose(stress, P[0])
        assert P[0].shape == (3, 3, 8, 8)
        assert A[0].shape == (3, 3, 3, 3, 8, 8)

        # evaluate with explicit field
        field_perturbed = field.copy()
        field_perturbed[0].values[:, 0] += 0.1 * mesh.points[:, 0]
        P_pert = evaluate.gradient(field_perturbed)
        s_pert = evaluate.cauchy_stress(field_perturbed)
        t_pert = evaluate.kirchhoff_stress(field_perturbed)
        stress_pert = evaluate.stress(field_perturbed)

        assert np.allclose(stress_pert, P_pert[0])
        assert not np.allclose(stress_pert, 0.0)
        assert not np.allclose(s_pert, 0.0)
        assert not np.allclose(t_pert, 0.0)

        # evaluate with parallel flag if supported
        if "parallel" in inspect.signature(body._gradient).parameters:
            P_par = evaluate.gradient(parallel=True)
            A_par = evaluate.hessian(parallel=True)
            assert np.allclose(P_par[0], P[0])
            assert np.allclose(A_par[0], A[0])


if __name__ == "__main__":
    test_simple()
    test_solidbody()
    test_solidbody_cauchy_stress()
    test_solidbody_incompressible()
    test_solidbody_incompressible_volumetric_homogeneous()
    test_solidbody_incompressible_volumetric_potential()
    test_solidbody_incompressible_volumetric_custom()
    test_solidbody_incompressible_volumetric_errors()
    test_solidbody_incompressible_volumetric_restore_revolve()
    test_solidbody_axi()
    test_solidbody_axi_incompressible()
    test_solidbody_planestrain()
    test_solidbody_mixed()
    test_pressure()
    test_load()
    test_view()
    test_threefield()
    test_threefield_volumetric()
    test_truss
    test_checkpoint()
    test_checkpoint_x0()
    test_checkpoint_incompressible()
    test_axi_to_3d()
    test_axi_to_3d_incompressible()
    test_axi_to_3d_mixed()
    test_axi_to_3d_quadratic()
    test_axi_to_3d_statevars()
    test_job_plugins()
    test_thirdmediumcontactmixed()
    test_solidbody_stress_2d()
    test_item_protocol()
    test_newton_custom_check()
    test_timestep()
    test_timestep_position()
    test_evaluate_solidbody()
