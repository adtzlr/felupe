# SPDX-License-Identifier: GPL-3.0-or-later

import importlib.util
import sys

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import MatrixRankWarning, spsolve

import felupe as fem

has_faer = importlib.util.find_spec("felupe_faer") is not None
backends = [
    "superlu",
    pytest.param(
        "faer",
        marks=pytest.mark.skipif(not has_faer, reason="felupe-faer is not installed"),
    ),
]


def poisson(n=20):
    "Return a sparse matrix of a 1d-poisson problem."

    return sp.diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(n, n)).tocsc()


class BrokenFinder:
    "A meta path finder which fails to import felupe-faer, e.g. a wrong wheel."

    def find_spec(self, name, path=None, target=None):
        if name == "felupe_faer":
            raise ImportError("dlopen failed")


def test_felupe_solver_default():
    solver = fem.solve.FElupeSolver()

    assert solver.backend == ("faer" if has_faer else "superlu")
    assert repr(solver) == f"FElupeSolver(backend={solver.backend!r})"

    if has_faer:
        import felupe_faer

        assert isinstance(solver.solver, felupe_faer.FaerSolver)
    else:
        assert isinstance(solver.solver, fem.solve.SuperLUSolver)

    # the solver of the backend is created once
    assert solver.solver is solver.solver

    with pytest.raises(ValueError, match="backend"):
        fem.solve.FElupeSolver(backend="pardiso")


@pytest.mark.parametrize("backend", backends)
def test_felupe_solver(backend):
    A = poisson()
    b = np.arange(A.shape[0], dtype=float)

    solver = fem.solve.FElupeSolver(backend=backend)
    assert solver.backend == backend

    x = solver(A, b)
    assert x.shape == b.shape
    assert np.allclose(x, spsolve(A, b))

    # a single right-hand side with the shape (n, 1) returns a 1d-array
    assert solver(A, b.reshape(-1, 1)).shape == b.shape

    # multiple right-hand sides
    B = np.column_stack([b, 2 * b])
    assert np.allclose(solver(A, B), spsolve(A, B))

    # a sparse right-hand side
    assert np.allclose(solver(A, sp.csc_array(b.reshape(-1, 1))), x)

    # a dense matrix
    assert np.allclose(solver(A.toarray(), b), x)

    # a singular matrix returns NaN-values with a warning (cutback)
    S = sp.csc_array(np.array([[1.0, 1.0], [1.0, 1.0]]))
    with pytest.warns(MatrixRankWarning):
        assert np.all(np.isnan(solver(S, np.array([1.0, 0.0]))))


def test_felupe_solver_kwargs():
    solver = fem.solve.FElupeSolver(backend="superlu", permc_spec="ND", tol=1e-10)

    assert repr(solver) == "FElupeSolver(backend='superlu', permc_spec='ND', tol=1e-10)"
    assert solver.solver.permc_spec == "ND"
    assert solver.solver.tol == 1e-10


@pytest.mark.skipif(not has_faer, reason="felupe-faer is not installed")
def test_felupe_solver_faer_kwargs():
    solver = fem.solve.FElupeSolver(backend="faer", ordering="amd", symmetric=True)

    assert solver.solver.ordering == "amd"
    assert solver.solver.symmetric is True

    A = poisson()
    b = np.ones(A.shape[0])
    assert np.allclose(solver(A, b), spsolve(A, b))


def test_felupe_solver_missing_faer(monkeypatch):
    "Fall back to SuperLU if felupe-faer is not installed."

    # a module of None in sys.modules raises a ModuleNotFoundError on import
    monkeypatch.setitem(sys.modules, "felupe_faer", None)

    solver = fem.solve.FElupeSolver()
    assert solver.backend == "superlu"
    assert isinstance(solver.solver, fem.solve.SuperLUSolver)

    with pytest.raises(ImportError, match=r"pip install felupe\[faer\]"):
        fem.solve.FElupeSolver(backend="faer")


def test_felupe_solver_broken_faer(monkeypatch):
    "Fall back to SuperLU with a warning if felupe-faer fails to import."

    monkeypatch.delitem(sys.modules, "felupe_faer", raising=False)
    monkeypatch.setattr(sys, "meta_path", [BrokenFinder()] + sys.meta_path)

    solver = fem.solve.FElupeSolver()

    with pytest.warns(ImportWarning, match="dlopen failed"):
        assert solver.backend == "superlu"

    with pytest.raises(ImportError, match=r"pip install felupe\[faer\]"):
        fem.solve.FElupeSolver(backend="faer")


class ResettableBackend:
    "A backend which counts its resets."

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def __call__(self, A, b):
        return spsolve(A, b)


class CountingSolver(fem.solve.FElupeSolver):
    "A default solver which counts its resets."

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.resets = 0

    def reset(self):
        self.resets += 1
        super().reset()


def test_felupe_solver_reset():
    # a solver of the backend is not created by a reset
    solver = fem.solve.FElupeSolver(backend="superlu")
    solver.reset()
    assert solver._solver is None

    # SuperLU has no state to reset
    A = poisson()
    b = np.ones(A.shape[0])
    solver(A, b)
    solver.reset()

    # a backend with a reset method is reset
    solver._solver = ResettableBackend()
    solver.reset()
    solver.reset()
    assert solver._solver.resets == 2
    assert np.allclose(solver(A, b), spsolve(A, b))


def test_felupe_solver_reset_newtonraphson():
    "The default solver is reset at the beginning of each Newton-Raphson solve."
    mesh = fem.Cube(n=3)
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    boundaries = fem.dof.uniaxial(field, clamped=True)
    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=2.0), field)
    ramp = {boundaries["move"]: fem.math.linsteps([0, -0.2], num=3)}
    step = fem.Step([solid], ramp=ramp, boundaries=boundaries)

    solver = CountingSolver(backend="superlu")
    job = fem.Job([step]).evaluate(solver=solver)
    assert solver.resets == len(job.fnorms) == 4

    # a direct evaluation of the Newton-Raphson method
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=2.0), field)
    loadcase = fem.dof.uniaxial(field, move=-0.2, clamped=True, return_loadcase=True)[1]

    solver = CountingSolver(backend="superlu")
    fem.newtonraphson(items=[solid], solver=solver, verbose=0, **loadcase)
    assert solver.resets == 1

    # other solvers are not reset
    backend = ResettableBackend()
    fem.newtonraphson(items=[solid], solver=backend, verbose=0, **loadcase)
    assert backend.resets == 0


@pytest.mark.skipif(
    not has_faer or not hasattr(fem.solve._felupe._import_faer().FaerSolver, "reset"),
    reason="felupe-faer with FaerSolver.reset() is not installed",
)
def test_felupe_solver_reset_faer():
    "The sticky fallback of FaerSolver is reset."
    A = sp.csc_array(np.array([[1.0, 2.0], [-2.0, 1.0]]))  # non-symmetric
    B = sp.csc_array(np.array([[2.0, 1.0], [1.0, 2.0]]))  # symmetric, same pattern
    b = np.ones(2)

    solver = fem.solve.FElupeSolver(backend="faer")
    solver(A, b)
    solver(B, b)
    assert solver.solver.info["kind"] == "static_lu"

    solver.reset()
    assert np.allclose(solver(B, b), spsolve(B, b))
    assert solver.solver.info["kind"] == "ldlt"
    assert solver.solver.info["pattern"] == "same"


@pytest.mark.parametrize("backend", backends)
def test_felupe_solver_job(backend):
    "The backends and spsolve give the same results."

    results = []

    for solver in [fem.solve.FElupeSolver(backend=backend), spsolve]:
        mesh = fem.Cube(n=4)
        region = fem.RegionHexahedron(mesh)
        field = fem.FieldsMixed(region, n=3)
        boundaries = fem.dof.uniaxial(field, clamped=True)
        umat = fem.ThreeFieldVariation(fem.NeoHooke(mu=1.0, bulk=5000.0))
        solid = fem.SolidBody(umat, field)
        ramp = {boundaries["move"]: fem.math.linsteps([0, -0.3], num=3)}
        step = fem.Step([solid], ramp=ramp, boundaries=boundaries)
        fem.Job([step]).evaluate(solver=solver)
        results.append(field[0].values.copy())

    assert np.allclose(*results)


if __name__ == "__main__":
    test_felupe_solver_default()
    test_felupe_solver("superlu")
    test_felupe_solver("faer")
    test_felupe_solver_kwargs()
    test_felupe_solver_faer_kwargs()
    test_felupe_solver_job("superlu")
    test_felupe_solver_job("faer")
