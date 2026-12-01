# SPDX-License-Identifier: GPL-3.0-or-later

import pathlib
import tempfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import felupe as fem
import felupe.constitution.tensortrax.models as models


def pre(sym, add_identity, add_random=False):
    m = fem.mesh.Cube()
    e = fem.element.Hexahedron()
    q = fem.quadrature.GaussLegendre(1, 3)
    r = fem.Region(m, e, q)
    u = fem.Field(r, dim=3)

    if add_random:
        np.random.seed(55601)
        u.values += np.random.rand(*u.values.shape) / 20

    v = fem.FieldContainer([u])
    return r, v.extract(grad=True, sym=sym, add_identity=add_identity)


def pre_mixed(sym, add_identity):
    m = fem.mesh.Cube()
    e = fem.element.Hexahedron()
    q = fem.quadrature.GaussLegendre(1, 3)
    r = fem.Region(m, e, q)
    u = fem.Field(r, dim=3)
    v = fem.Field(r, dim=1)
    z = fem.Field(r, dim=1, values=1.0)
    w = fem.FieldContainer([u, v, z])
    return r, w.extract(grad=True, sym=sym, add_identity=add_identity), m


def test_nh():
    r, F = pre(sym=False, add_identity=True)

    for parallel in [False, True]:
        for nh in [
            fem.constitution.NeoHooke(mu=1.0, bulk=2.0, parallel=parallel),
            fem.constitution.NeoHookeCompressible(mu=1.0, lmbda=2.0, parallel=parallel),
            fem.constitution.LinearElasticLargeStrain(E=1.0, nu=0.3, parallel=parallel),
        ]:
            W = nh.function(F)
            P = nh.gradient(F)[:-1]
            A = nh.hessian(F)

            Wx = nh.energy(F)
            Px = nh.stress(F)[:-1]
            Ax = nh.elasticity(F)

            ax = nh.plot(incompressible=False)
            plt.close(ax.get_figure())

            assert np.allclose(W, Wx)
            assert np.allclose(P, Px)
            assert np.allclose(A, Ax)

            assert W[0].shape == F[0].shape[-2:]
            assert P[0].shape == (3, 3, *F[0].shape[-2:])
            assert A[0].shape == (3, 3, 3, 3, *F[0].shape[-2:])

            nh = fem.constitution.NeoHooke(mu=None, bulk=2.0, parallel=parallel)

            assert np.allclose(P, 0)

            nh = fem.constitution.NeoHooke(mu=1.0, parallel=parallel)

            W = nh.function(F)
            P = nh.gradient(F)[:-1]
            A = nh.hessian(F)

            assert W[0].shape == F[0].shape[-2:]
            assert P[0].shape == (3, 3, *F[0].shape[-2:])
            assert A[0].shape == (3, 3, 3, 3, *F[0].shape[-2:])

    assert np.all(nh.is_stable(F))


def test_nh_out():
    r, F = pre(sym=False, add_identity=True, add_random=True)

    for parallel in [False, True]:
        for kwargs in [
            dict(mu=None, bulk=1.0),
            dict(mu=1.0, bulk=None),
            dict(mu=1.0, bulk=2.0),
        ]:
            nh = fem.constitution.NeoHooke(**kwargs, parallel=parallel)

            P = nh.gradient(F)[0]
            A = nh.hessian(F)[0]

            # re-used output arrays with non-zero, NaN and inf values must be reset
            for value in [1.0, np.nan, np.inf]:
                Pout = np.full_like(P, value)
                Aout = np.full_like(A, value)

                Px = nh.gradient(F, out=Pout)[0]
                Ax = nh.hessian(F, out=Aout)[0]

                assert Px is Pout
                assert Ax is Aout

                assert np.allclose(Px, P)
                assert np.allclose(Ax, A)


def test_nh_chunks(monkeypatch):
    "The Neo-Hookean materials are evaluated in chunks of cells."

    import felupe.math._threads as threads

    monkeypatch.setattr(threads, "cpu_count", lambda: 2)

    mesh = fem.Cube(n=4)  # 27 cells
    field = fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh), dim=3)])
    field[0].values[:] = np.random.default_rng(55601).random(mesh.points.shape) / 20
    F = field.extract()[0]
    x = [F, np.zeros((0, *F.shape[-2:]))]

    for Material, kwargs in [
        (fem.NeoHooke, dict(mu=None, bulk=1.0)),
        (fem.NeoHooke, dict(mu=1.0, bulk=None)),
        (fem.NeoHooke, dict(mu=1.0, bulk=2.0)),
        (fem.NeoHookeCompressible, dict(mu=1.0, lmbda=None)),
        (fem.NeoHookeCompressible, dict(mu=1.0, lmbda=2.0)),
    ]:
        whole = Material(**kwargs)
        whole.chunksize = None
        P = whole.gradient(x)[0]
        A = whole.hessian(x)[0]

        for parallel in [False, True]:
            umat = Material(**kwargs, parallel=parallel)
            umat.chunksize = 2 * F.shape[-2]  # chunks of two cells

            assert np.allclose(umat.gradient(x)[0], P)
            assert np.allclose(umat.hessian(x)[0], A)


def test_linear_tensor_notation_chunks(monkeypatch):
    "The stress of the linear-elastic material is evaluated in chunks of cells."

    import felupe.math._threads as threads

    monkeypatch.setattr(threads, "cpu_count", lambda: 2)

    mesh = fem.Cube(n=4)  # 27 cells
    field = fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh), dim=3)])
    field[0].values[:] = np.random.default_rng(8).random(mesh.points.shape) / 20
    F = field.extract()[0]
    x = [F, np.zeros((0, *F.shape[-2:]))]

    whole = fem.constitution.LinearElasticTensorNotation(E=1.0, nu=0.3)
    whole.chunksize = None
    P = whole.gradient(x)[0]

    for parallel in [False, True]:
        umat = fem.constitution.LinearElasticTensorNotation(
            E=1.0, nu=0.3, parallel=parallel
        )
        umat.chunksize = 2 * F.shape[-2]  # chunks of two cells

        assert np.allclose(umat.gradient(x)[0], P)
        assert np.allclose(umat.stress(x)[0], P)

        # the elasticity tensor is constant
        A = umat.hessian(x)[0]
        assert A.shape == (3, 3, 3, 3, 1, 1)
        assert np.allclose(
            fem.math.ddot(A, F - np.eye(3).reshape(3, 3, 1, 1), mode=(4, 2)), P
        )


def test_linear():
    r, F = pre(sym=False, add_identity=True)

    check_stress = []
    check_dsde = []

    for Material in [
        (fem.constitution.LinearElastic, {}),
        (fem.constitution.LinearElasticTensorNotation, dict(parallel=False)),
        (fem.constitution.LinearElasticTensorNotation, dict(parallel=True)),
    ]:
        LinearElastic, kwargs = Material

        le = LinearElastic(E=1.0, nu=0.3, **kwargs)

        stress = le.gradient(F)[:-1]
        dsde = le.hessian(F)
        dsde2 = le.hessian(shape=F[0].shape[-2:])

        assert le.elasticity()[0].shape[-2:] == (1, 1)

        check_stress.append(stress)
        check_dsde.append([dsde[0][..., 0, 0], dsde2[0][..., 0, 0]])

        assert dsde[0].shape[:-2] == dsde2[0].shape[:-2]
        assert np.allclose(stress, 0)

    assert np.allclose(*check_stress)
    assert np.allclose(*check_dsde)


def test_linear_orthotropic():
    r, F = pre(sym=False, add_identity=True)

    lmbda, mu = fem.constitution.lame_converter_orthotropic(
        E=[6919, 271, 450],
        nu=[0.388, 0.278, 0.375],
        G=[262, 34, 354],
    )

    for Material in [
        (fem.constitution.LinearElasticOrthotropic, {}),
    ]:
        LinearElasticOrtho, kwargs = Material

        # doi.org/10.2478/ace-2018-0027 (pine wood)
        le = LinearElasticOrtho(
            E=[6919, 271, 450],
            nu=[0.388, 0.278, 0.375],
            G=[262, 34, 354],
            **kwargs,
        )

        stress = le.gradient(F)[:-1]
        dsde = le.hessian(F)

        assert le.elasticity()[0].shape[-2:] == (1, 1)

        assert stress[0].shape == (3, 3, *F[0].shape[-2:])
        assert dsde[0].shape == (3, 3, 3, 3, 1, 1)

        assert np.allclose(stress, 0)


def test_linear_planestress():
    r, F = pre(sym=False, add_identity=True)
    F = [F[0][:2][:, :2]]

    le = fem.constitutive_material(fem.constitution.LinearElasticPlaneStress)(
        E=1.0, nu=0.3
    )

    stress = le.gradient(F)[:-1]
    dsde = le.hessian(F)
    dsde = le.hessian(F)
    dsde2 = le.hessian(shape=F[0].shape[-2:])

    assert le.elasticity()[0].shape[-2:] == (1, 1)

    check_dsde = [dsde[0][..., 0, 0], dsde2[0][..., 0, 0]]

    assert np.allclose(*check_dsde)

    stress_full = le.stress(F)
    strain_full = le.strain(F)

    assert stress_full[0].shape == (3, 3, *F[0].shape[-2:])
    assert strain_full[0].shape == (3, 3, *F[0].shape[-2:])

    assert stress[0].shape == (2, 2, *F[0].shape[-2:])
    assert dsde[0].shape == (2, 2, 2, 2, 1, 1)

    assert np.allclose(stress, 0)


def test_linear_planestrain():
    r, F = pre(sym=False, add_identity=True)
    F = [F[0][:2][:, :2]]

    le = fem.constitution.LinearElasticPlaneStrain(E=1.0, nu=0.3)

    stress = le.gradient(F)[:-1]
    dsde = le.hessian(F)
    dsde = le.hessian(F)

    stress_full = le.stress(F)
    strain_full = le.strain(F)

    assert stress_full[0].shape == (3, 3, *F[0].shape[-2:])
    assert strain_full[0].shape == (3, 3, *F[0].shape[-2:])

    assert stress[0].shape == (2, 2, *F[0].shape[-2:])
    assert dsde[0].shape == (2, 2, 2, 2, 1, 1)

    assert np.allclose(stress, 0)


def test_kinematics():
    r, F = pre(sym=False, add_identity=True)

    N = F[0][:, 0]

    for parallel in [False, True]:
        lc = fem.constitution.LineChange(parallel=parallel)
        ac = fem.constitution.AreaChange(parallel=parallel)
        vc = fem.constitution.VolumeChange(parallel=parallel)

        xf = lc.function(F)
        xg = lc.gradient(F)
        xg = lc.gradient(F, parallel=parallel)

        Yf = ac.function(F, N)
        Yf = ac.function(F, N, parallel=parallel)
        Yg = ac.gradient(F, N)
        Yg = ac.gradient(F, N, parallel=parallel)

        yf = ac.function(F)
        yg = ac.gradient(F)

        zf = vc.function(F)
        zg = vc.gradient(F)
        zh = vc.hessian(F)
        zh = vc.hessian(F, parallel=parallel)

        assert np.allclose(xf, F)

        assert xf[0].shape == (3, 3, *F[0].shape[-2:])
        assert xg[0].shape == (3, 3, 3, 3, 1, 1)

        assert yf[0].shape == (3, 3, *F[0].shape[-2:])
        assert yg[0].shape == (3, 3, 3, 3, *F[0].shape[-2:])

        assert Yf[0].shape == (3, *F[0].shape[-2:])
        assert Yg[0].shape == (3, 3, 3, *F[0].shape[-2:])

        assert zf[0].shape == F[0].shape[-2:]
        assert zg[0].shape == (3, 3, *F[0].shape[-2:])
        assert zh[0].shape == (3, 3, 3, 3, *F[0].shape[-2:])


def test_umat():
    r, x = pre(sym=False, add_identity=True)
    F = x[0]

    from felupe.math import cdya, dya, identity, sym, trace

    def stress(x, mu, lmbda):
        "Evaluate the user-defined linear-elastic stress tensor."

        # extract variables
        F, statevars = x[0], x[-1]

        # user code for linear-elastic stress tensor
        e = sym(F)
        s = 2 * mu * e + lmbda * trace(e) * identity(e)

        # update state variables
        statevars_new = None

        return [s, statevars_new]

    def elasticity(x, mu, lmbda):
        """Evaluate the user-defined fourth-order elasticity tensor according to
        the first Piola-Kirchhoff stress tensor."""

        # extract variables
        F, statevars = x[0], x[-1]

        # user code for fourth-order elasticity tensor
        d = identity(F)
        dsde = 2 * mu * cdya(d, d) + lmbda * dya(d, d)

        return [dsde]

    linear_elastic = fem.Material(stress, elasticity, mu=1, lmbda=2)

    s, statevars_new = linear_elastic.gradient([F, None])
    dsde = linear_elastic.hessian([F, None])


def test_umat_hyperelastic_statevars(close_figs=True):
    r, x = pre(sym=False, add_identity=True)
    F = x[0]

    for model, kwargs, incompressible in [
        (
            fem.constitution.ogden_roxburgh,
            dict(r=3, m=1, beta=0, material=fem.neo_hooke, mu=1, nstatevars=1),
            True,
        ),
        (
            models.hyperelastic.morph_representative_directions,
            dict(
                p=[0.011, 0.408, 0.421, 6.85, 0.0056, 5.54, 5.84, 0.117], nstatevars=84
            ),
            True,
        ),
    ]:
        umat = fem.Hyperelastic(model, **kwargs)

        statevars = np.zeros((kwargs["nstatevars"], 8, 1))
        s, statevars_new = umat.gradient([F, statevars])
        dsde = umat.hessian([F, statevars])

        ux = fem.math.linsteps([1, 2, 1], num=10)
        ax = umat.plot(ux=ux, bx=None, ps=None, incompressible=True)

        if close_figs:
            plt.close(ax.get_figure())


def test_umat_hyperelastic_ogden_roxburgh_material():
    r, x = pre(sym=False, add_identity=True)
    F = x[0]
    statevars = np.zeros((1, *F.shape[-2:]))

    umat = fem.Hyperelastic(
        fem.ogden_roxburgh,
        material=fem.mooney_rivlin,
        r=3,
        m=1,
        beta=0.1,
        C10=0.4,
        C01=0.1,
        nstatevars=1,
    )
    assert "mu" not in umat.kwargs

    umat.gradient([F, statevars])
    umat.hessian([F, statevars])


def test_umat_hyperelastic(tmp_path, close_figs=True):
    r, x = pre(sym=False, add_identity=True)
    F = x[0]

    import tensortrax.math as tm

    def neo_hooke(C, mu=1):
        return mu / 2 * (tm.linalg.det(C) ** (-1 / 3) * tm.trace(C) - 3)

    for model, kwargs, incompressible in [
        (neo_hooke, {"mu": 1}, True),
        (fem.saint_venant_kirchhoff, {"mu": 1, "lmbda": 20.0}, False),
        (fem.saint_venant_kirchhoff, {"mu": 1, "lmbda": 20.0, "k": 0}, False),
        (fem.saint_venant_kirchhoff, {"mu": 1, "lmbda": 20.0, "k": 1}, False),
        (
            fem.saint_venant_kirchhoff_orthotropic,
            {
                "mu": [1, 1, 1],
                "lmbda": [20, 20, 20, 20, 20, 20],
                "r1": np.eye(3)[:, 0],
                "r2": np.eye(3)[:, 1],
                "r3": np.eye(3)[:, 2],
            },
            False,
        ),
        (
            fem.saint_venant_kirchhoff_orthotropic,
            {
                "mu": [1, 1, 1],
                "lmbda": [20, 20, 20, 20, 20, 20],
                "r1": np.eye(3)[:, 0],
                "r2": np.eye(3)[:, 1],
                "r3": None,
                "k": 0,
            },
            False,
        ),
        (
            fem.saint_venant_kirchhoff_orthotropic,
            {
                "mu": [1, 1, 1],
                "lmbda": [20, 20, 20, 20, 20, 20],
                "r1": np.eye(3)[:, 0],
                "r2": np.eye(3)[:, 1],
                "r3": np.eye(3)[:, 2],
                "k": 1,
            },
            False,
        ),
        (fem.neo_hooke, {"mu": 1}, True),
        (fem.mooney_rivlin, {"C10": 0.3, "C01": 0.8}, True),
        (fem.yeoh, {"C10": 0.5, "C20": -0.1, "C30": 0.02}, True),
        (
            fem.third_order_deformation,
            {"C10": 0.5, "C01": 0.1, "C11": 0.01, "C20": -0.1, "C30": 0.02},
            True,
        ),
        (fem.ogden, {"mu": [1, 0.2], "alpha": [1.7, -1.5]}, True),
        (fem.arruda_boyce, {"C1": 1.0, "limit": 3.2}, True),
        (
            fem.extended_tube,
            {"Gc": 0.1867, "Ge": 0.2169, "beta": 0.2, "delta": 0.09693},
            True,
        ),
        (
            fem.van_der_waals,
            {"mu": 1.0, "beta": 0.1, "a": 0.5, "limit": 5.0},
            True,
        ),
        (
            fem.alexander,
            dict(C1=0.117, C2=0.137, C3=0.00690, gamma=0.735, k=0.00015),
            True,
        ),
        (
            fem.anssari_benam_bucchi,
            dict(mu=0.29, N=26.8),
            True,
        ),
        (
            fem.lopez_pamies,
            dict(mu=[0.2699, 0.00001771], alpha=[1.08, 4.40]),
            True,
        ),
        (
            fem.storakers,
            dict(
                mu=[104.869e-3],
                alpha=[7.10874],
                beta=[0.106469],
            ),
            False,
        ),
        (fem.blatz_ko, dict(mu=1.0), False),
    ]:
        umat = fem.Hyperelastic(model, **kwargs)

        statevars = None
        s, statevars_new = umat.gradient([F, statevars])
        dsde = umat.hessian([F, statevars])

    for incompressible in [False, True]:
        ax = umat.plot(incompressible=incompressible)

        if close_figs:
            plt.close(ax.get_figure())

        ax = umat.screenshot(
            filename=tmp_path / "umat.png", incompressible=incompressible
        )

        if close_figs:
            plt.close(ax.get_figure())

    umat = fem.Hyperelastic(fem.neo_hooke, mu=np.nan)

    with pytest.raises(ValueError):
        ax = umat.plot(bx=None, ps=None)

        if close_figs:
            plt.close(ax.get_figure())

    with pytest.raises(ValueError):
        ax = umat.plot(ux=None, bx=None)

        if close_figs:
            plt.close(ax.get_figure())

    with pytest.raises(ValueError):
        ax = umat.plot(ux=None, ps=None)

        if close_figs:
            plt.close(ax.get_figure())


def test_umat_lagrange(tmp_path, close_figs=True):
    r, x = pre(sym=False, add_identity=True)
    F = x[0]

    import felupe.constitution.tensortrax as mat

    for model, kwargs, incompressible in [
        (mat.models.lagrange.becker, {"mu": 1, "lmbda": 20.0}, True),
        (mat.models.lagrange.becker, {"mu": 1, "lmbda": 20.0}, False),
    ]:
        umat = mat.Material(model, **kwargs)

        statevars = None
        s, statevars_new = umat.gradient([F, statevars])
        dsde = umat.hessian([F, statevars])

    for incompressible in [False, True]:
        ax = umat.plot(incompressible=incompressible)

        if close_figs:
            plt.close(ax.get_figure())

        ax = umat.screenshot(
            filename=tmp_path / "umat.png", incompressible=incompressible
        )

        if close_figs:
            plt.close(ax.get_figure())


def test_umat_hyperelastic2():
    r, x = pre(sym=False, add_identity=True, add_random=True)
    F = x[0]

    import tensortrax.math as tm

    def neo_hooke(F, mu=1):
        "First Piola-Kirchhoff stress of the Neo-Hookean material formulation."

        C = tm.dot(tm.transpose(F), F)
        Cu = tm.linalg.det(C) ** (-1 / 3) * C

        return mu * F @ tm.special.dev(Cu) @ tm.linalg.inv(C)

    kwargs = {"mu": 1}
    umat = fem.MaterialAD(neo_hooke, **kwargs)

    s, statevars_new = umat.gradient([F, None])
    dsde = umat.hessian([F, None])

    umat = fem.Hyperelastic(fem.constitution.neo_hooke, **kwargs)

    s2, statevars_new = umat.gradient([F, None])
    dsde2 = umat.hessian([F, None])

    assert np.allclose(s, s2)
    assert np.allclose(dsde, dsde2)


def test_umat_viscoelastic(close_figs=True):
    r, x = pre(sym=False, add_identity=True, add_random=True)
    F = x[0]

    import tensortrax.math as tm

    def viscoelastic(C, statevars, mu, eta, dtime):
        "Finite strain viscoelastic material formulation."
        eye = tm.base.eye(C)
        Cin = eye + tm.special.from_triu_1d(statevars[:6], like=C)
        Ci = Cin + mu / eta * dtime * tm.linalg.det(C) ** (-1 / 3) * C
        Ci = tm.linalg.det(Ci) ** (-1 / 3) * Ci
        invCi = tm.linalg.inv(Ci)
        I1 = tm.linalg.det(C) ** (-1 / 3) * tm.trace(C @ invCi)

        # strain energy function and incremental dissipation potential
        ψ = mu / 2 * (I1 - 3)
        φ = eta / (2 * dtime) * (tm.trace(Cin @ invCi) - 3)

        return ψ + φ, tm.special.triu_1d(Ci - eye)

    kwargs = {"mu": 1, "eta": 1}
    umat = fem.Hyperelastic(viscoelastic, nstatevars=6, **kwargs)
    assert umat.time_dependent

    statevars = np.zeros((6, *F.shape[-2:]))
    s, statevars_new = umat.gradient([F, statevars], dtime=1.0)
    dsde = umat.hessian([F, statevars], dtime=1.0)

    umat = fem.Hyperelastic(
        fem.constitution.finite_strain_viscoelastic, nstatevars=6, **kwargs
    )
    stretches = fem.math.linsteps([1, 1.5, 1, 2, 1, 2.5, 1], num=15)
    ax = umat.plot(
        ux=[stretches, np.arange(len(stretches))],
        ps=None,
        bx=None,
        incompressible=True,
    )

    if close_figs:
        plt.close(ax.get_figure())

    s2, statevars_new = umat.gradient([F, statevars], dtime=1.0)
    dsde2 = umat.hessian([F, statevars], dtime=1.0)

    assert np.allclose(s, s2)
    assert np.allclose(dsde, dsde2)


def test_umat_viscoelastic2():
    r, x = pre(sym=False, add_identity=True, add_random=True)
    F = x[0]

    import tensortrax.math as tm

    def viscoelastic(F, statevars, mu, eta, dtime):
        "Finite strain viscoelastic material formulation."
        C = tm.dot(tm.transpose(F), F)
        Cu = tm.linalg.det(C) ** (-1 / 3) * C
        eye = tm.base.eye(C)
        Cin = eye + tm.special.from_triu_1d(statevars[:6], like=C)
        Ci = Cin + mu / eta * dtime * Cu
        Ci = tm.linalg.det(Ci) ** (-1 / 3) * Ci
        S = mu * tm.linalg.inv(C) @ tm.special.dev(Cu @ tm.linalg.inv(Ci))
        return F @ S, tm.special.triu_1d(Ci - eye)

    kwargs = {"mu": 1, "eta": 1}
    umat = fem.MaterialAD(viscoelastic, nstatevars=6, **kwargs)
    assert umat.time_dependent

    statevars = np.zeros((6, *F.shape[-2:]))
    s, statevars_new = umat.gradient([F, statevars], dtime=1.0)
    dsde = umat.hessian([F, statevars], dtime=1.0)

    umat = fem.Hyperelastic(
        fem.constitution.finite_strain_viscoelastic, nstatevars=6, **kwargs
    )

    s2, statevars_new = umat.gradient([F, statevars], dtime=1.0)
    dsde2 = umat.hessian([F, statevars], dtime=1.0)

    assert np.allclose(s, s2)
    assert np.allclose(dsde, dsde2)


def test_umat_strain():
    r, x = pre(sym=False, add_identity=True)
    F = x[0]
    statevars = np.zeros((18 + 0, *F.shape[-2:]))

    for framework in ["small-strain", "total-lagrange", "co-rotational"]:
        umat = fem.MaterialStrain(
            material=fem.constitution.linear_elastic,
            λ=1,
            μ=2,
            framework=framework,
        )

        s, statevars_new = umat.gradient([F, statevars])
        dsde = umat.hessian([F, statevars])

        # the rotation tensor is only returned by the co-rotational framework
        *_, rotation = umat.extract([F, statevars])

        if framework == "co-rotational":
            RTR = fem.math.dot(fem.math.transpose(rotation), rotation)
            assert np.allclose(RTR, fem.math.identity(F))
        else:
            assert rotation is None

    with pytest.raises(NotImplementedError):
        umat = fem.MaterialStrain(
            material=fem.constitution.linear_elastic,
            λ=1,
            μ=1,
            framework="my-fance-framework",
        )

        s, statevars_new = umat.gradient([F, statevars])
        dsde = umat.hessian([F, statevars])


def umat_strain_frameworks_input(seed=13, shape=(2, 3)):
    "Deformation gradients with large rotations and old states of plasticity."

    rng = np.random.default_rng(seed)

    def symmetric(scale):
        A = scale * rng.uniform(-1, 1, (3, 3, *shape))
        return (A + np.einsum("ij...->ji...", A)) / 2

    # deformation gradients with large rotations and non-trivial stretches
    Q, _, Vh = np.linalg.svd(rng.uniform(-1, 1, (*shape, 3, 3)))
    R = Q @ Vh * np.linalg.det(Q @ Vh)[..., None, None]
    R = np.einsum("...ij->ij...", R)
    U = np.eye(3).reshape(3, 3, 1, 1) + symmetric(0.4)
    F = np.einsum("ik...,kj...->ij...", R, U)

    # old states of the elastic-plastic material: hardening, plastic strain, strain and
    # stress of the previous increment
    statevars = np.concatenate(
        [
            np.full((1, *shape), 0.03),
            symmetric(0.02).reshape(9, *shape),
            symmetric(0.05).reshape(9, *shape),
            symmetric(0.05).reshape(9, *shape),
        ]
    )

    return F, statevars


def finite_differences(umat, F, statevars, h=1e-6, **kwargs):
    "Central finite differences of the first Piola-Kirchhoff stress tensor."

    dPdF = np.zeros((3, 3, *F.shape))

    for k, L in np.ndindex(3, 3):
        dF = np.zeros_like(F)
        dF[k, L] = h
        P_plus = umat.gradient([F + dF, statevars], **kwargs)[0]
        P_minus = umat.gradient([F - dF, statevars], **kwargs)[0]
        dPdF[:, :, k, L] = (P_plus - P_minus) / (2 * h)

    return dPdF


def test_umat_strain_tangent():
    "The elasticity tensors of the frameworks are the derivatives of the stresses."

    F, statevars_plastic = umat_strain_frameworks_input()

    elastic = dict(material=fem.linear_elastic, λ=2.0, μ=1.0)
    plastic = dict(
        material=fem.linear_elastic_plastic_isotropic_hardening,
        λ=2.0,
        μ=1.0,
        σy=0.05,
        K=0.1,
        statevars=(1, (3, 3)),
    )
    statevars_elastic = np.zeros((18, *F.shape[2:]))

    frameworks = [
        dict(framework="small-strain"),
        dict(framework="total-lagrange"),
        dict(framework="co-rotational"),
        *[dict(framework="seth-hill", strain_exponent=m) for m in [-2, 0, 0.5, 3]],
    ]

    for framework in frameworks:
        for kwargs, statevars in [
            (elastic, statevars_elastic),
            (plastic, statevars_plastic),
        ]:
            umat = fem.MaterialStrain(**framework, **kwargs)

            dPdF = umat.hessian([F, statevars])[0]
            dPdF = np.broadcast_to(dPdF, (3, 3, *F.shape))

            assert np.allclose(
                dPdF, finite_differences(umat, F, statevars), rtol=1e-6, atol=1e-6
            )


def test_umat_strain_seth_hill():
    "The Seth-Hill framework with equal eigenvalues and its special cases."

    F, statevars = umat_strain_frameworks_input()

    def anisotropic_elastic(dε, εn, σn, ζn, **kwargs):
        "A linear-elastic material with a preferred direction."
        I = np.eye(3)
        A = np.outer([0.6, 0.8, 0.0], [0.6, 0.8, 0.0])
        C = (
            np.einsum("ij,kl->ijkl", I, I)
            + np.einsum("ik,jl->ijkl", I, I)
            + np.einsum("il,jk->ijkl", I, I)
            + 20 * np.einsum("ij,kl->ijkl", A, A)
        ).reshape(3, 3, 3, 3, 1, 1)
        σ = np.einsum("ijkl...,kl...->ij...", C, εn + dε)
        return C if kwargs["tangent"] else None, σ, ζn

    plastic = dict(
        material=fem.linear_elastic_plastic_isotropic_hardening,
        λ=2.0,
        μ=1.0,
        σy=0.05,
        K=0.1,
        statevars=(1, (3, 3)),
    )

    # the special cases of the Total-Lagrange and the co-rotational framework
    for framework, m in [("total-lagrange", 2), ("co-rotational", 1)]:
        umat = fem.MaterialStrain(**plastic, framework=framework)
        umat_m = fem.MaterialStrain(**plastic, framework="seth-hill", strain_exponent=m)

        P, statevars_new = umat.gradient([F, statevars])
        P_m, statevars_new_m = umat_m.gradient([F, statevars])

        assert umat.strain_exponent == m
        assert np.allclose(P, P_m)
        assert np.allclose(statevars_new, statevars_new_m)
        assert np.allclose(umat.hessian([F, statevars]), umat_m.hessian([F, statevars]))

    # two equal and three equal eigenvalues (pure rotation and no deformation)
    decomposition = fem.math.svd(F[..., :1, :1])
    R = fem.math.dot(decomposition.U, decomposition.Vh)
    stretch = np.diag([1.2, 1.2, 0.8]).reshape(3, 3, 1, 1)
    statevars_elastic = np.zeros((18, 1, 1))

    for F_equal in [fem.math.dot(R, stretch), R, np.eye(3).reshape(3, 3, 1, 1)]:
        for m in [-2, 0, 0.5, 1, 3]:
            umat = fem.MaterialStrain(
                anisotropic_elastic, framework="seth-hill", strain_exponent=m
            )
            dPdF = umat.hessian([F_equal, statevars_elastic])[0]
            dPdF_fd = finite_differences(umat, F_equal, statevars_elastic)
            assert np.allclose(dPdF, dPdF_fd, rtol=1e-6, atol=1e-6)

    # the logarithmic strain tensor is work-conjugate to the Kirchhoff stress tensor,
    # i.e. an isotropic linear-elastic material leads to the Hencky material
    umat = fem.MaterialStrain(
        fem.linear_elastic, λ=2.0, μ=1.0, framework="seth-hill", strain_exponent=0
    )
    P = umat.gradient([F, np.zeros((18, *F.shape[2:]))])[0]
    τ = fem.math.dot(P, fem.math.transpose(F))

    b, n = fem.math.eigh(fem.math.dot(F, fem.math.transpose(F)))
    ln_V = np.einsum("ia...,a...,ja...->ij...", n, np.log(b) / 2, n)
    τ_hencky = 2 * ln_V + 2 * fem.math.trace(ln_V) * fem.math.identity(F)
    assert np.allclose(τ, τ_hencky)

    # the strain exponent is required by (and only allowed for) the Seth-Hill framework
    with pytest.raises(ValueError, match="requires the argument `strain_exponent`"):
        fem.MaterialStrain(fem.linear_elastic, λ=2.0, μ=1.0, framework="seth-hill")

    with pytest.raises(ValueError, match="only supported by the framework"):
        fem.MaterialStrain(
            fem.linear_elastic,
            λ=2.0,
            μ=1.0,
            framework="co-rotational",
            strain_exponent=1,
        )


def test_umat_strain_corotational_stress():
    "The stress of the co-rotational framework is work-conjugate to the Biot strain."

    F, statevars_plastic = umat_strain_frameworks_input()
    statevars_elastic = np.zeros((18, *F.shape[2:]))

    def polar(F):
        decomposition = fem.math.svd(F)
        R = fem.math.dot(decomposition.U, decomposition.Vh)
        return R, fem.math.dot(fem.math.transpose(R), F)

    R, U = polar(F)

    # elastic-plastic material: the Biot stress is not coaxial with the stretch tensor
    umat = fem.MaterialStrain(
        material=fem.linear_elastic_plastic_isotropic_hardening,
        λ=2.0,
        μ=1.0,
        σy=0.05,
        K=0.1,
        statevars=(1, (3, 3)),
        framework="co-rotational",
    )
    P, statevars_new = umat.gradient([F, statevars_plastic])
    dPdF = umat.hessian([F, statevars_plastic])[0]

    # (new) Biot stress of the material
    T = statevars_new[-9:].reshape(F.shape)
    assert not np.allclose(fem.math.dot(T, U), fem.math.dot(U, T))

    # P : δF = T : δU
    h = 1e-6
    dF = h * np.random.default_rng(5).uniform(-1, 1, F.shape)
    dU = (polar(F + dF)[1] - polar(F - dF)[1]) / 2
    assert np.allclose(fem.math.ddot(P, dF), fem.math.ddot(T, dU), rtol=1e-6, atol=0)

    # symmetric Kirchhoff stress tensor (balance of angular momentum)
    τ = fem.math.dot(P, fem.math.transpose(F))
    assert np.allclose(τ, fem.math.transpose(τ))

    # the symmetric elasticity tensor of the material leads to a symmetric tangent
    assert np.allclose(dPdF, np.einsum("iJkL...->kLiJ...", dPdF))

    # isotropic elastic material: the Biot stress is coaxial with the stretch tensor
    umat = fem.MaterialStrain(
        material=fem.linear_elastic, λ=2.0, μ=1.0, framework="co-rotational"
    )
    P, statevars_new = umat.gradient([F, statevars_elastic])
    T = statevars_new[-9:].reshape(F.shape)
    assert np.allclose(P, fem.math.dot(R, T))


def test_umat_strain_plasticity():
    r, x = pre(sym=False, add_identity=True)
    F = x[0]

    statevars = np.ones((18 + 10, *F.shape[-2:]))

    umat = fem.MaterialStrain(
        material=fem.constitution.linear_elastic_plastic_isotropic_hardening,
        λ=1,
        μ=1,
        σy=0,
        K=0.1,
        statevars=(1, (3, 3)),
    )

    s, statevars_new = umat.gradient([F, statevars])
    dsde = umat.hessian([F, statevars])


def test_umat_strain_viscoelasticity():
    r, x = pre(sym=False, add_identity=True)
    F = x[0]

    statevars = np.ones((18 + 18, *F.shape[-2:]))

    umat = fem.MaterialStrain(
        material=fem.constitution.linear_elastic_viscoelastic,
        λ=2.0,
        μ=1.0,
        G=[3.0, 15.0],
        τ=[10.0, 100.0],
        statevars=((2, 3, 3),),
    )
    assert umat.time_dependent

    s, statevars_new = umat.gradient([F, statevars], dtime=5.0)
    dsde = umat.hessian([F, statevars], dtime=5.0)


def test_elpliso():
    r, x = pre(sym=False, add_identity=True)
    F = x[0]
    statevars = np.zeros((28, *F.shape[-2:]))

    umat = fem.LinearElasticPlasticIsotropicHardening(E=3, nu=0.3, sy=1, K=0.1)

    s, statevars_new = umat.gradient([F, statevars])
    dsde = umat.hessian([F, statevars])


def test_umat_strain_optimize():
    "The parameters of a strain-based material are optimized, but not `tangent`."

    # uniaxial and biaxial tension are required to identify both lamé parameters
    stretches = np.linspace(1, 1.01, 6)
    umat = fem.MaterialStrain(material=fem.linear_elastic, λ=2.0, μ=1.0)
    view = umat.view(incompressible=False, ux=stretches, bx=stretches, ps=None)
    uniaxial, biaxial = view.evaluate()

    # a given flag `tangent` is not a parameter of the material
    initial = fem.MaterialStrain(
        material=fem.linear_elastic, λ=1.0, μ=0.5, tangent=True
    )
    assert list(initial.kwargs.keys()) == ["λ", "μ"]

    # also after an evaluation of the material
    initial.gradient([np.eye(3).reshape(3, 3, 1, 1), np.zeros((18, 1, 1))])
    umat_new, res = initial.optimize(
        ux=[stretches, uniaxial[1]],
        bx=[stretches, biaxial[1]],
        incompressible=False,
    )

    assert res.success
    assert list(umat_new.kwargs.keys()) == ["λ", "μ"]
    assert np.isclose(umat_new.kwargs["λ"], 2.0)
    assert np.isclose(umat_new.kwargs["μ"], 1.0)


def test_composite(close_figs=True):
    r, x = pre(sym=False, add_identity=True)
    F = x[0]

    nh = fem.NeoHooke(mu=1.0)
    vol = fem.Volumetric(bulk=2.0)
    umat = nh & vol

    ax = umat.plot()

    if close_figs:
        plt.close(ax.get_figure())

    dWdF, statevars_new = umat.gradient([F, None])
    (d2WdFdF,) = umat.hessian([F, None])


def test_composite_statevars():
    "Each material of a composite material keeps its own state variables."

    def viscoelastic(eta):
        return fem.Hyperelastic(
            fem.finite_strain_viscoelastic, mu=1.0, eta=eta, nstatevars=6
        )

    def deformation_gradient(stretch, shear):
        F = np.diag([stretch, 1 / np.sqrt(stretch), 1 / np.sqrt(stretch)])
        F[0, 1] = shear
        return F.reshape(3, 3, 1, 1)

    nh = fem.NeoHooke(mu=1.0, bulk=5.0)
    a, b = viscoelastic(eta=1.0), viscoelastic(eta=10.0)

    # the state variables of the materials are concatenated, independent of the order
    for umat in [nh & a, a & nh]:
        assert umat.x[-1].shape == (6,)

    ab = a & b
    assert ab.x[-1].shape == (12,)
    assert (ab & nh).x[-1].shape == (12,)
    assert (nh & ab).x[-1].shape == (12,)

    # the composite material is equal to the sum of the (independent) materials
    sa, sb = np.zeros((6, 1, 1)), np.zeros((6, 1, 1))
    statevars = {"nh & a": sa, "a & nh": sa, "ab": np.zeros((12, 1, 1))}
    composites = {"nh & a": nh & a, "a & nh": a & nh, "ab": ab}

    for stretch, shear in zip([1.1, 1.3, 1.5, 1.2], [0.0, 0.1, 0.2, 0.1]):
        F = deformation_gradient(stretch, shear)

        Pnh, _ = nh.gradient([F, np.zeros((0, 1, 1))])
        Pa, sa_new = a.gradient([F, sa], dtime=0.5)
        Pb, sb_new = b.gradient([F, sb], dtime=0.5)
        (Anh,) = nh.hessian([F, np.zeros((0, 1, 1))])
        (Aa,) = a.hessian([F, sa], dtime=0.5)
        (Ab,) = b.hessian([F, sb], dtime=0.5)

        expected = {
            "nh & a": (Pnh + Pa, Anh + Aa, sa_new),
            "a & nh": (Pnh + Pa, Anh + Aa, sa_new),
            "ab": (Pa + Pb, Aa + Ab, np.concatenate([sa_new, sb_new])),
        }

        for key, umat in composites.items():
            P, statevars_new = umat.gradient([F, statevars[key]], dtime=0.5)
            (A,) = umat.hessian([F, statevars[key]], dtime=0.5)

            assert np.allclose(P, expected[key][0])
            assert np.allclose(A, expected[key][1])
            assert np.allclose(statevars_new, expected[key][2])

            statevars[key] = statevars_new

        sa, sb = sa_new, sb_new

    # nested composite materials
    abc = a & b & viscoelastic(eta=0.1)
    assert abc.x[-1].shape == (18,)
    P, statevars_new = abc.gradient([F, np.zeros((18, 1, 1))], dtime=0.5)
    assert statevars_new.shape == (18, 1, 1)

    # state variables of a wrong size
    with pytest.raises(ValueError, match="must have 12 items"):
        ab.gradient([F, np.zeros((6, 1, 1))], dtime=0.5)

    class Elastic:
        "A material without state variables, which returns None as state variables."

        def __init__(self):
            self.x = [np.eye(3), np.zeros(0)]
            self.kwargs = {}

        def gradient(self, x):
            return [x[0] - fem.math.identity(x[0]), None]

        def hessian(self, x):
            return [np.zeros((3, 3, 3, 3, *x[0].shape[2:]))]

    s0 = np.zeros((6, 1, 1))
    Pa, sa_new = a.gradient([F, s0], dtime=0.5)

    for umat in [a & Elastic(), fem.CompositeMaterial(Elastic(), a)]:
        assert umat.x[-1].shape == (6,)
        P, statevars_new = umat.gradient([F, s0], dtime=0.5)
        assert np.allclose(P, Pa + F - fem.math.identity(F))
        assert np.allclose(statevars_new, sa_new)


def test_composite_statevars_shape():
    "State variables with more than one axis are flattened by a composite material."

    class Material(fem.ConstitutiveMaterial):
        "A material with the displacement gradient as state variables."

        def __init__(self):
            self.x = [np.eye(3), np.zeros((3, 3))]
            self.kwargs = {}

        def _gradient(self, x):
            F = x[0]
            return [np.zeros_like(F), F - fem.math.identity(F)]

        def _hessian(self, x):
            F = x[0]
            return [np.zeros((3, 3, 3, 3, *F.shape[2:]))]

    viscoelastic = fem.Hyperelastic(
        fem.finite_strain_viscoelastic, mu=1.0, eta=1.0, nstatevars=6
    )
    umat = viscoelastic & Material()
    assert umat.x[-1].shape == (15,)

    F = np.eye(3).reshape(3, 3, 1, 1) + 0.1 * np.arange(9).reshape(3, 3, 1, 1)
    P, statevars_new = umat.gradient([F, np.zeros((15, 1, 1))], dtime=1.0)

    H = (F - fem.math.identity(F)).reshape(9, 1, 1)
    assert statevars_new.shape == (15, 1, 1)
    assert np.allclose(statevars_new[6:], H)


def test_composite_statevars_solidbody():
    "The order of the materials of a composite material doesn't matter."

    mesh = fem.Cube(n=2)
    region = fem.RegionHexahedron(mesh)

    nh = fem.NeoHooke(mu=1.0)
    viscoelastic = fem.Hyperelastic(
        fem.finite_strain_viscoelastic, mu=1.0, eta=1.0, nstatevars=6
    )

    forces = []

    for umat in [nh & viscoelastic, viscoelastic & nh]:
        field = fem.FieldContainer([fem.Field(region, dim=3)])
        solid = fem.SolidBodyNearlyIncompressible(umat, field, bulk=50.0)
        assert solid.results.statevars.shape == (6, *region.dV.shape)

        time = fem.TimeStep(items=[solid])
        boundaries = fem.dof.uniaxial(field, clamped=True)
        step = fem.Step(
            items=[solid],
            ramp={
                boundaries["move"]: fem.math.linsteps([0, 0.3], num=3),
                time: fem.math.linsteps([0, 1.0], num=3),
            },
            boundaries=boundaries,
        )
        fem.Job(steps=[step]).evaluate()
        forces.append(solid.results.force.toarray())

    assert np.allclose(*forces)


def test_optimize(close_figs=True):
    stretches, stresses = (
        np.array(
            [
                [1.000, 0.00],
                [1.020, 0.26],
                [1.125, 1.37],
                [1.240, 2.30],
                [1.390, 3.23],
                [1.585, 4.16],
                [1.900, 5.10],
                [2.180, 6.00],
                [2.420, 6.90],
                [3.020, 8.80],
                [3.570, 10.7],
                [4.030, 12.5],
                [4.760, 16.2],
                [5.360, 19.9],
                [5.750, 23.6],
                [6.150, 27.4],
                [6.400, 31.0],
                [6.600, 34.8],
                [6.850, 38.5],
                [7.050, 42.1],
                [7.150, 45.8],
                [7.250, 49.6],
                [7.400, 53.3],
                [7.500, 57.0],
                [7.600, 64.4],
            ]
        )
        * np.array([1.0, 0.0980665])
    ).T

    for model in [
        fem.extended_tube,
    ]:
        umat = fem.Hyperelastic(model)
        with pytest.warns():
            umat_new, res = umat.optimize(ux=[stretches, stresses], incompressible=True)

        ux = np.linspace(stretches.min(), stretches.max(), num=200)
        ax = umat_new.plot(incompressible=True, ux=ux, bx=None, ps=None)
        ax.plot(stretches, stresses, "C0x")

        if close_figs:
            plt.close(ax.get_figure())

    # models with scalar and with array-valued material parameters (ogden), each fit
    # takes less than a second
    for model in [
        fem.neo_hooke,
        fem.ogden,
        fem.third_order_deformation,
    ]:
        umat = fem.Hyperelastic(model)
        umat_new, res = umat.optimize(ux=[stretches, stresses], incompressible=True)

        ux = np.linspace(stretches.min(), stretches.max(), num=200)
        ax = umat_new.plot(incompressible=True, ux=ux, bx=None, ps=None)
        ax.plot(stretches, stresses, "C0x")

        if close_figs:
            plt.close(ax.get_figure())

    for model in [
        fem.neo_hooke,
        fem.ogden,
    ]:
        umat = fem.Hyperelastic(model)
        umat_new, res = umat.optimize(
            ux=[stretches, stresses], incompressible=True, relative=True
        )

        ux = np.linspace(stretches.min(), stretches.max(), num=200)
        ax = umat_new.plot(incompressible=True, ux=ux, bx=None, ps=None)
        ax.plot(stretches, stresses, "C0x")

        if close_figs:
            plt.close(ax.get_figure())


def optimize_data(umat, incompressible, **load_cases):
    "Return synthetic experimental data of load cases (stretches and forces)."

    view = umat.view(incompressible=incompressible, ux=None, ps=None, bx=None)
    methods = {"ux": view.uniaxial, "ps": view.planar, "bx": view.biaxial}

    return {
        key: [stretches, methods[key](stretches)[1]]
        for key, stretches in load_cases.items()
    }


def test_optimize_load_cases():
    "The predicted and the observed forces are paired for all combinations."

    stretches = fem.math.linsteps([1, 2], num=7)
    data = optimize_data(
        fem.Hyperelastic(fem.neo_hooke, mu=1.5),
        incompressible=True,
        ux=stretches,
        ps=stretches,
        bx=stretches,
    )

    for keys in [
        ["ux"],
        ["ps"],
        ["bx"],
        ["ux", "ps"],
        ["ux", "bx"],
        ["ps", "bx"],
        ["ux", "ps", "bx"],
    ]:
        umat = fem.Hyperelastic(fem.neo_hooke, mu=1.0)
        umat_new, res = umat.optimize(
            **{key: data[key] for key in keys}, incompressible=True
        )

        assert len(res.fun) == 8 * len(keys)
        assert np.isclose(umat_new.kwargs["mu"], 1.5)
        assert res.cost < 1e-16

    # the planar shear data is not ignored, e.g. of another material
    data_ps = optimize_data(
        fem.Hyperelastic(fem.neo_hooke, mu=3.0), incompressible=True, ps=stretches
    )
    umat_new, res = fem.Hyperelastic(fem.neo_hooke, mu=1.0).optimize(
        ux=data["ux"], ps=data_ps["ps"], incompressible=True
    )
    assert 1.5 < umat_new.kwargs["mu"] < 3.0

    with pytest.raises(ValueError, match="At least one load case"):
        fem.Hyperelastic(fem.neo_hooke, mu=1.0).optimize()


def test_optimize_parameters():
    """The material parameters are set on the materials, which store them as attributes
    or in other materials."""

    stretches = fem.math.linsteps([1, 1.5], num=7)

    # material parameters as attributes
    data = optimize_data(fem.NeoHooke(mu=1.5), incompressible=True, ux=stretches)
    umat_new, res = fem.NeoHooke(mu=1.0).optimize(**data, incompressible=True)

    assert np.isclose(umat_new.kwargs["mu"], 1.5)
    assert np.isclose(umat_new.mu, 1.5)

    # material parameters of the materials of a composite material
    data = optimize_data(
        fem.NeoHooke(mu=1.5) & fem.Volumetric(bulk=5.0),
        incompressible=False,
        ux=stretches,
        bx=stretches,
    )
    umat = fem.NeoHooke(mu=1.0) & fem.Volumetric(bulk=2.0)
    umat_new, res = umat.optimize(**data)

    assert np.isclose(umat_new.materials[0].mu, 1.5)
    assert np.isclose(umat_new.materials[1].bulk, 5.0)
    assert umat.materials[0].mu == 1.0  # the original material is not changed

    # material parameters of a material with a derived material
    data = optimize_data(
        fem.LinearElasticLargeStrain(E=2.0, nu=0.3),
        incompressible=False,
        ux=stretches,
        bx=stretches,
    )
    umat_new, res = fem.LinearElasticLargeStrain(E=1.0, nu=0.25).optimize(**data)
    lmbda, mu = fem.constitution.lame_converter(2.0, 0.3)

    assert np.allclose([umat_new.E, umat_new.nu], [2.0, 0.3])
    assert np.allclose([umat_new.material.lmbda, umat_new.material.mu], [lmbda, mu])

    # material parameters of the pseudo-elastic and of the hyperelastic material
    cycles = fem.math.linsteps([1, 2, 1, 2.5], num=[8, 8, 8])
    true = fem.OgdenRoxburgh(fem.NeoHooke(mu=1.5), r=3.0, m=0.5, beta=0.1)
    data = optimize_data(true, incompressible=True, ux=cycles)
    umat = fem.OgdenRoxburgh(fem.NeoHooke(mu=1.2), r=2.5, m=0.6, beta=0.15)
    umat_new, res = umat.optimize(**data, incompressible=True)

    # the parameters m and beta are not unique for these load cases
    assert res.cost < 1e-16
    assert np.isclose(umat_new.r, 3.0)
    assert np.isclose(umat_new.material.mu, 1.5)
    assert np.isclose(umat_new.kwargs["mu"], 1.5)

    # a material which is not derived from ConstitutiveMaterial in a composite
    class External:
        def __init__(self, mu):
            self.kwargs = {"mu": mu}
            self.x = [np.eye(3), np.zeros(0)]

        def gradient(self, x):
            F = x[0]
            return [self.kwargs["mu"] * (F - fem.math.identity(F)), x[-1]]

    composite = fem.Volumetric(bulk=5.0) & External(mu=1.0)
    composite._set_parameters({"mu": 2.0, "bulk": 3.0})
    assert composite.materials[1].kwargs["mu"] == 2.0
    assert composite.materials[0].bulk == 3.0


def test_lagrange():
    r, x = pre(sym=False, add_identity=True)
    F = x[0]

    import tensortrax.math as tm

    @fem.total_lagrange
    def neo_hooke_total_lagrange(F, mu=1):
        C = F.T @ F
        S = mu * tm.special.dev(tm.linalg.det(C) ** (-1 / 3) * C) @ tm.linalg.inv(C)
        return S

    @fem.updated_lagrange
    def neo_hooke_updated_lagrange(F, mu=1):
        b = F @ F.T
        J = tm.linalg.det(F)
        σ = mu * tm.special.dev(J ** (-2 / 3) * b) / J
        return σ

    for fun, kwargs in zip(
        [neo_hooke_total_lagrange, neo_hooke_updated_lagrange],
        [{"mu": 1}, {"mu": 1}],
    ):
        umat = fem.MaterialAD(fun, **kwargs)
        nh = fem.NeoHooke(**kwargs)

        P = umat.gradient([F])
        A4 = umat.hessian([F])
        assert np.allclose(P[0], nh.gradient([F])[0])
        assert np.allclose(A4[0], nh.hessian([F])[0])

    for fun, kwargs in zip(
        [fem.becker],
        [{"mu": 1, "lmbda": 2}],
    ):
        umat = fem.MaterialAD(fun, **kwargs)

        P = umat.gradient([F])
        A4 = umat.hessian([F])
        assert not np.isnan(P[0]).any()
        assert not np.isnan(A4[0]).any()


def test_lagrange_statevars():
    r, x = pre(sym=False, add_identity=True)
    F = x[0]

    import tensortrax.math as tm

    @fem.total_lagrange
    def neo_hooke_total_lagrange(F, statevars, mu=1):
        C = F.T @ F
        S = mu * tm.special.dev(tm.linalg.det(C) ** (-1 / 3) * C) @ tm.linalg.inv(C)
        return S, statevars

    @fem.updated_lagrange
    def neo_hooke_updated_lagrange(F, statevars, mu=1):
        b = F @ F.T
        J = tm.linalg.det(F)
        σ = mu * tm.special.dev(J ** (-2 / 3) * b) / J
        return σ, statevars

    for fun in [neo_hooke_total_lagrange, neo_hooke_updated_lagrange]:
        umat = fem.MaterialAD(fun, mu=1, nstatevars=1)
        nh = fem.NeoHooke(mu=1)

        statevars = np.zeros((1, 8, 1))
        P = umat.gradient([F, statevars])
        A4 = umat.hessian([F, statevars])
        assert np.allclose(P[0], nh.gradient([F])[0])
        assert np.allclose(A4[0], nh.hessian([F])[0])

    p = [0.039, 0.371, 0.174, 2.41, 0.0094, 6.84, 5.65, 0.244]
    umat = fem.MaterialAD(fem.morph, p=p, nstatevars=13)

    statevars = np.zeros((13, 8, 1))
    P = umat.gradient([F, statevars])
    A4 = umat.hessian([F, statevars])

    assert not np.isnan(P[0]).any()
    assert not np.isnan(A4[0]).any()

    p = [0.011, 0.408, 0.421, 6.85, 0.0056, 5.54, 5.84, 0.117]
    umat = fem.MaterialAD(fem.morph_representative_directions, p=p, nstatevars=84)

    statevars = np.zeros((84, 8, 1))
    P = umat.gradient([F, statevars])
    A4 = umat.hessian([F, statevars])

    assert not np.isnan(P[0]).any()
    assert not np.isnan(A4[0]).any()


def test_laplace():
    r, F = pre(sym=False, add_identity=True)

    umat = fem.Laplace()
    W = umat.function(F)
    P = umat.gradient(F)[:-1]
    A = umat.hessian(F)

    assert W[0].shape == F[0].shape[-2:]
    assert P[0].shape == (3, 3, *F[0].shape[-2:])
    assert A[0].shape == (3, 3, 3, 3, 1, 1)


def test_plot_negative_stretches(close_figs=True):
    stretches = np.linspace(-0.5, 1, 16)
    umat = fem.NeoHooke(mu=1.0, bulk=2.0)

    for incompressible in [False, True]:
        with pytest.raises(ValueError):
            ax = umat.plot(ux=stretches, incompressible=incompressible)

            if close_figs:
                plt.close(ax.get_figure())

        with pytest.raises(ValueError):
            ax = umat.plot(bx=stretches, incompressible=incompressible)

            if close_figs:
                plt.close(ax.get_figure())

        with pytest.raises(ValueError):
            ax = umat.plot(ps=stretches, incompressible=incompressible)

            if close_figs:
                plt.close(ax.get_figure())


def test_plot_title_kwargs(close_figs=True):
    "The parameters in the title of the plot may be None, 0-d arrays or strings."

    umats = [
        # a strain-based material
        fem.MaterialStrain(material=fem.linear_elastic, λ=2.0, μ=1.0),
        # the elastic modulus is a 0-d array
        fem.LinearElastic1D(E=1),
    ]

    for umat in umats:
        ax = umat.plot()

        if close_figs:
            plt.close(ax.get_figure())

    umat = fem.NeoHooke(mu=1.0, bulk=2.0)
    umat.kwargs["name"] = "a string"
    umat.kwargs["unset"] = None
    ax = umat.plot()

    assert '"a string"' in ax.get_title()
    assert "unset" not in ax.get_title()

    if close_figs:
        plt.close(ax.get_figure())


def test_volumetric_strain_energy():
    "The volumetric strain energies and their derivatives w.r.t. the volume ratio."

    bulk = 5.0
    J = np.linspace(0.5, 3.0, 11)
    eps = 1e-6

    for kind in ["volume-ratio", "stretch", "log"]:
        U = fem.VolumetricStrainEnergy(bulk=bulk, kind=kind)
        assert U.kind == kind

        # stress-free undeformed configuration with the bulk modulus as stiffness
        assert np.isclose(U(1.0), 0)
        assert np.isclose(U.dUdJ(1.0), 0)
        assert np.isclose(U.d2UdJdJ(1.0), bulk)

        # derivatives by central differences
        dUdJ = (U(J + eps) - U(J - eps)) / (2 * eps)
        d2UdJdJ = (U.dUdJ(J + eps) - U.dUdJ(J - eps)) / (2 * eps)

        assert np.allclose(U.dUdJ(J), dUdJ)
        assert np.allclose(U.d2UdJdJ(J), d2UdJdJ)

    # the kinds are quadratic in the Seth-Hill strains of the volumetric stretch
    stretch = np.cbrt(J)
    strains = {
        "volume-ratio": (stretch**3 - 1) / 3,
        "stretch": stretch - 1,
        "log": np.log(stretch),
    }

    for kind, strain in strains.items():
        U = fem.VolumetricStrainEnergy(bulk=bulk, kind=kind)
        assert np.allclose(U(J), 9 * bulk / 2 * strain**2)

    # maximum of the first derivative in tension
    U = fem.VolumetricStrainEnergy(bulk=bulk, kind="stretch")
    assert np.isclose(U.dUdJ(8.0), 3 * bulk / 4)
    assert np.isclose(U.d2UdJdJ(8.0), 0)

    U = fem.VolumetricStrainEnergy(bulk=bulk, kind="log")
    assert np.isclose(U.dUdJ(np.e), bulk / np.e)
    assert np.isclose(U.d2UdJdJ(np.e), 0)

    # the cubic root is real-valued for (linearized) negative volume ratios
    U = fem.VolumetricStrainEnergy(bulk=bulk, kind="stretch")
    for fun in [U, U.dUdJ, U.d2UdJdJ]:
        assert np.all(np.isfinite(fun(np.array([-0.5, -0.1]))))

    # the default kind and missing or unknown arguments
    assert fem.VolumetricStrainEnergy(bulk=bulk).kind == "volume-ratio"

    with pytest.raises(ValueError, match="bulk"):
        fem.VolumetricStrainEnergy(bulk=None, kind="stretch")

    with pytest.raises(ValueError, match="Unknown"):
        fem.VolumetricStrainEnergy(bulk=bulk, kind="linear")


def test_nh_volumetric():
    "The volumetric parts of NeoHooke and Volumetric are equal to the ones by AD."

    tm = pytest.importorskip("tensortrax.math")

    # the volumetric parts for AD (tensortrax) and for the energy (numpy)
    volumetric_ad = {
        "volume-ratio": lambda J, bulk, math=tm: bulk / 2 * (J - 1) ** 2,
        "stretch": lambda J, bulk, math=tm: 9 * bulk / 2 * (J ** (1 / 3) - 1) ** 2,
        "log": lambda J, bulk, math=tm: bulk / 2 * math.log(J) ** 2,
    }

    def neo_hooke(C, mu, bulk, U):
        J = tm.sqrt(tm.linalg.det(C))
        return mu / 2 * (J ** (-2 / 3) * tm.trace(C) - 3) + U(J, bulk)

    def volumetric(C, bulk, U):
        return U(tm.sqrt(tm.linalg.det(C)), bulk)

    class Log(fem.VolumetricStrainEnergy):
        "A custom volumetric part (equal to the kind log)."

        def __init__(self, bulk):
            self.bulk = bulk

        def __call__(self, J):
            return self.bulk / 2 * np.log(J) ** 2

        def dUdJ(self, J):
            return self.bulk * np.log(J) / J

        def d2UdJdJ(self, J):
            return self.bulk * (1 - np.log(J)) / J**2

    rng = np.random.default_rng(1198)
    F = np.eye(3).reshape(3, 3, 1, 1) + 0.4 * (rng.random((3, 3, 8, 20)) - 0.5)
    assert np.all(fem.math.det(F) > 0)
    x = [F, np.zeros((0, 8, 20))]

    def evaluate(umat, function=True):
        W = umat.function(x)[0] if function else None
        return W, umat.gradient(x)[0], umat.hessian(x)[0]

    def energy(mu, bulk, U):
        "The strain energy density function, evaluated by numpy."
        J = fem.math.det(F)
        W = U(J, bulk, math=np)
        if mu is not None:
            W += mu / 2 * (J ** (-2 / 3) * fem.math.ddot(F, F) - 3)
        return W

    def assert_allclose(results, results_ref):
        for value, value_ref in zip(results, results_ref):
            if value is not None:
                assert np.allclose(value, value_ref)

    mu, bulk = 1.0, 5.0

    for kind, U in volumetric_ad.items():
        umat_ad = fem.Hyperelastic(neo_hooke, mu=mu, bulk=bulk, U=U)
        results = energy(mu, bulk, U), *evaluate(umat_ad, function=False)[1:]

        for umat in [
            fem.NeoHooke(mu=mu, bulk=bulk, volumetric=kind),
            fem.NeoHooke(mu=mu, bulk=bulk, volumetric=kind, parallel=True),
            fem.NeoHooke(
                mu=mu, volumetric=fem.VolumetricStrainEnergy(bulk=bulk, kind=kind)
            ),
        ]:
            assert_allclose(evaluate(umat), results)

        composite = fem.NeoHooke(mu=mu) & fem.Volumetric(bulk=bulk, volumetric=kind)
        assert_allclose(evaluate(composite, function=False), results)

        umat_ad = fem.Hyperelastic(volumetric, bulk=bulk, U=U)
        results = energy(None, bulk, U), *evaluate(umat_ad, function=False)[1:]
        assert_allclose(evaluate(fem.Volumetric(bulk, volumetric=kind)), results)

    # a custom volumetric part
    results = evaluate(fem.NeoHooke(mu=mu, bulk=bulk, volumetric="log"))
    assert_allclose(evaluate(fem.NeoHooke(mu=mu, volumetric=Log(bulk))), results)
    assert_allclose(
        evaluate(fem.Volumetric(volumetric=Log(bulk))),
        evaluate(fem.Volumetric(bulk, volumetric="log")),
    )

    # without the bulk modulus, there is no volumetric part
    umat = fem.NeoHooke(mu=mu, volumetric="log")
    assert umat.volumetric is None
    assert_allclose(evaluate(umat), evaluate(fem.NeoHooke(mu=mu)))

    # the volumetric part of a kind uses the current bulk modulus
    umat.bulk = bulk
    assert umat.volumetric.kind == "log"
    assert_allclose(evaluate(umat), evaluate(fem.NeoHooke(mu, bulk, volumetric="log")))

    # the default volumetric part is unchanged
    for value, value_ref in zip(
        evaluate(fem.NeoHooke(mu=mu, bulk=bulk)),
        evaluate(
            fem.NeoHooke(
                mu=mu, volumetric=fem.VolumetricStrainEnergy(bulk, kind="volume-ratio")
            )
        ),
    ):
        assert np.array_equal(value, value_ref)

    # missing, unknown or ambiguous arguments
    with pytest.raises(ValueError, match="Unknown"):
        fem.NeoHooke(mu=mu, volumetric="linear")

    with pytest.raises(ValueError, match="bulk modulus must be None"):
        fem.NeoHooke(mu=mu, bulk=bulk, volumetric=Log(bulk))

    with pytest.raises(ValueError, match="bulk"):
        fem.Volumetric(volumetric="stretch")

    with pytest.raises(ValueError, match="Unknown"):
        fem.Volumetric(bulk, volumetric="linear")


def test_nearly_incompressible_volumetric():
    "The volumetric part of NearlyIncompressible is given by a kind or an instance."

    rng = np.random.default_rng(1199)
    F = np.eye(3).reshape(3, 3, 1, 1) + 0.2 * (rng.random((3, 3, 8, 20)) - 0.5)
    p = rng.random((1, 8, 20))
    J = 1 + 0.2 * (rng.random((1, 8, 20)) - 0.5)
    x = [F, p, J, np.zeros((0, 8, 20))]

    bulk = 5.0
    umat_ref = fem.NearlyIncompressible(fem.NeoHooke(mu=1.0), bulk=bulk)
    gradient_ref = umat_ref.gradient(x)
    hessian_ref = umat_ref.hessian(x)

    for kind in ["volume-ratio", "stretch", "log"]:
        U = fem.VolumetricStrainEnergy(bulk=bulk, kind=kind)

        for umat in [
            fem.NearlyIncompressible(fem.NeoHooke(mu=1.0), bulk=bulk, volumetric=kind),
            fem.NearlyIncompressible(fem.NeoHooke(mu=1.0), volumetric=U),
        ]:
            gradient = umat.gradient(x)
            hessian = umat.hessian(x)

            # the volumetric part
            assert np.allclose(gradient[2], U.dUdJ(J) - p)
            assert np.allclose(hessian[-1], U.d2UdJdJ(J))

            # the other parts are independent of the volumetric part
            for i in [0, 1]:
                assert np.allclose(gradient[i], gradient_ref[i])
            for i in [0, 1, 4]:
                assert np.allclose(hessian[i], hessian_ref[i])

    # the volumetric part of a kind uses the current bulk modulus
    umat = fem.NearlyIncompressible(fem.NeoHooke(mu=1.0), bulk=bulk, volumetric="log")
    umat.bulk = 2 * bulk
    assert umat.volumetric.kind == "log"
    assert np.allclose(
        umat.gradient(x)[2],
        fem.VolumetricStrainEnergy(bulk=2 * bulk, kind="log").dUdJ(J) - p,
    )

    # missing, unknown or ambiguous arguments
    with pytest.raises(ValueError, match="bulk"):
        fem.NearlyIncompressible(fem.NeoHooke(mu=1.0))

    with pytest.raises(ValueError, match="Unknown"):
        fem.NearlyIncompressible(fem.NeoHooke(mu=1.0), bulk=bulk, volumetric="linear")

    with pytest.raises(ValueError, match="bulk modulus must be None"):
        fem.NearlyIncompressible(fem.NeoHooke(mu=1.0), bulk=bulk, volumetric=U)


def test_material_strain_single_precision():

    elastic = fem.MaterialStrain(
        material=fem.linear_elastic,
        λ=2.0,
        μ=1.0,
    )

    visco = fem.MaterialStrain(
        material=fem.linear_elastic_viscoelastic,
        λ=2.0,
        μ=1.0,
        G=[3.0, 2.0],
        τ=[10.0, 100.0],
        statevars=((2, 3, 3),),
    )

    plastic = fem.MaterialStrain(
        material=fem.linear_elastic_plastic_isotropic_hardening,
        λ=2.0,
        μ=1.0,
        σy=0.05,
        K=0.1,
        dim=3,
        statevars=(1, (3, 3)),
        framework="co-rotational",
    )

    materials = [elastic, plastic, visco]

    region = fem.RegionQuad(fem.Rectangle()).astype(np.float32)
    u = fem.FieldPlaneStrain(region, dim=2, dtype=np.float32)
    field = fem.FieldContainer([u])

    for umat in materials:
        solid = fem.SolidBody(umat, field)
        solid.time_step = 1.0

        hess = solid.evaluate.hessian()
        grad = solid.evaluate.gradient(field)

        assert hess[0].dtype == np.float32
        assert grad[0].dtype == np.float32
        assert solid.assemble.vector().dtype == np.float32
        assert solid.assemble.matrix().dtype == np.float32

    # Uniaxial tension in float32 with a tight tolerance (issue #1308)
    region_hex = fem.RegionHexahedron(fem.Cube(n=4)).astype(np.float32)
    field_hex = fem.FieldContainer([fem.Field(region_hex, dim=3, dtype=np.float32)])
    boundaries = fem.dof.uniaxial(field_hex, clamped=True)
    umat_steel = fem.MaterialStrain(fem.linear_elastic, λ=121153.8, μ=80769.2)
    solid_hex = fem.SolidBody(umat_steel, field_hex)
    move = fem.math.linsteps([0, 0.01], num=5)
    step = fem.Step(
        items=[solid_hex],
        ramp={boundaries["move"]: move},
        boundaries=boundaries,
    )
    job = fem.Job(steps=[step])
    job.evaluate(tol=1e-6)
    assert solid_hex.assemble.vector().dtype == np.float32
    assert solid_hex.assemble.matrix().dtype == np.float32


if __name__ == "__main__":
    close_figs = True

    test_nh()
    test_nh_out()
    test_linear()
    test_linear_orthotropic()
    test_linear_planestress()
    test_linear_planestrain()
    test_kinematics()
    test_umat()
    with tempfile.TemporaryDirectory() as tmp:
        test_umat_hyperelastic(tmp_path=pathlib.Path(tmp), close_figs=close_figs)
    test_umat_hyperelastic2()
    test_umat_hyperelastic_statevars(close_figs=close_figs)
    with tempfile.TemporaryDirectory() as tmp:
        test_umat_lagrange(tmp_path=pathlib.Path(tmp), close_figs=close_figs)
    test_umat_viscoelastic(close_figs=close_figs)
    test_umat_viscoelastic2()
    test_umat_strain()
    test_umat_strain_tangent()
    test_umat_strain_seth_hill()
    test_umat_strain_corotational_stress()
    test_umat_strain_plasticity()
    test_elpliso()
    test_umat_strain_optimize()
    test_composite(close_figs=close_figs)
    test_composite_statevars()
    test_composite_statevars_shape()
    test_composite_statevars_solidbody()
    test_optimize(close_figs=close_figs)
    test_optimize_load_cases()
    test_optimize_parameters()
    test_lagrange()
    test_lagrange_statevars()
    test_laplace()
    test_plot_negative_stretches(close_figs=True)
    test_plot_title_kwargs(close_figs=True)
    test_volumetric_strain_energy()
    test_nh_volumetric()
    test_nearly_incompressible_volumetric()
    test_material_strain_single_precision()
