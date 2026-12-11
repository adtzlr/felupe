# SPDX-License-Identifier: GPL-3.0-or-later

from warnings import warn

from ._superlu import SuperLUSolver

BACKENDS = (None, "faer", "superlu")


def _import_faer(required=False):
    """Return the module ``felupe_faer`` or None if it is not installed.

    If ``felupe_faer`` is installed but fails to import, e.g. a wheel for another
    platform, a warning is emitted and None is returned. If ``required`` is True, an
    :class:`ImportError` is raised instead of returning None.
    """

    try:
        import felupe_faer

    except ImportError as error:
        hint = "Install felupe-faer by `pip install felupe[faer]`."

        if required:
            raise ImportError(
                f'The backend "faer" of FElupeSolver requires felupe-faer. {hint}'
            ) from error

        # felupe-faer is installed but its import failed (not only missing)
        if not (isinstance(error, ModuleNotFoundError) and error.name == "felupe_faer"):
            warn(
                f"felupe-faer is installed but can't be imported ({error}). "
                "FElupeSolver falls back to the backend 'superlu'.",
                ImportWarning,
                stacklevel=4,
            )

        return None

    return felupe_faer


class FElupeSolver:
    r"""The default sparse direct solver of FElupe. An instance is a solver function
    ``x = solver(A, b)``, e.g. for :meth:`Job.evaluate(solver=solver)
    <felupe.Job.evaluate>`, :func:`~felupe.newtonraphson`, :func:`~felupe.project` and
    :func:`~felupe.solve.solve`. It solves the linear equation system by one of the
    following backends.

    * ``"faer"``: :class:`felupe_faer.FaerSolver` of `felupe-faer
      <https://github.com/adtzlr/felupe-faer>`_, a sparse direct solver based on the
      supernodal :math:`LDL^T` and :math:`LU` factorizations of `faer
      <https://github.com/sarah-quinones/faer-rs>`_ with a nested dissection ordering
      by METIS. The ordering and the symbolic factorization are re-used as long as the
      sparsity pattern of the matrix does not change, e.g. in the Newton-Raphson
      iterations. It is an optional dependency of FElupe, see the installation below.
    * ``"superlu"``: :class:`~felupe.solve.SuperLUSolver`, based on SuperLU of SciPy.

    Parameters
    ----------
    backend : str or None, optional
        The backend of the solver, ``"faer"`` or ``"superlu"``. If None (default),
        ``"faer"`` is used if felupe-faer is installed, otherwise ``"superlu"``.
    **kwargs : dict, optional
        Optional keyword-arguments for the solver of the backend, i.e. for
        :class:`felupe_faer.FaerSolver` or :class:`~felupe.solve.SuperLUSolver`. As the
        arguments of both solvers differ, specify the backend for solver-specific
        arguments.

    Notes
    -----
    The optional dependency felupe-faer is installed by

    ..  code-block:: shell

        pip install felupe[faer]

    and it is also included in ``pip install felupe[all]``.

    The solver of the backend is created on the first call (or on the first access of
    :attr:`solver`), i.e. ``import felupe`` does not import felupe-faer. If felupe-faer
    is installed but fails to import (with the default ``backend=None``), an
    :class:`ImportWarning` is emitted and the backend ``"superlu"`` is used.

    Both solvers return a 1d-array for a single right-hand side with the shape
    ``(n, 1)``, like :func:`scipy.sparse.linalg.spsolve`, and NaN-values with a
    :class:`~scipy.sparse.linalg.MatrixRankWarning` for a singular matrix.

    Examples
    --------
    ..  pyvista-plot::
        :force_static:

        >>> import felupe as fem
        >>>
        >>> mesh = fem.Cube(n=6)
        >>> region = fem.RegionHexahedron(mesh)
        >>> field = fem.FieldContainer([fem.Field(region, dim=3)])
        >>>
        >>> boundaries = fem.dof.uniaxial(field, clamped=True)
        >>> umat = fem.NeoHooke(mu=1.0, bulk=2.0)
        >>> solid = fem.SolidBody(umat=umat, field=field)
        >>>
        >>> move = fem.math.linsteps([0, -0.3], num=3)
        >>> step = fem.Step(items=[solid], ramp={boundaries["move"]: move}, boundaries=boundaries)
        >>>
        >>> solver = fem.solve.FElupeSolver()  # default solver of FElupe
        >>> job = fem.Job(steps=[step]).evaluate(solver=solver)

    The backend is chosen explicitly, e.g. SuperLU with a nested dissection ordering.

    >>> solver = fem.solve.FElupeSolver(backend="superlu", permc_spec="ND")
    >>> solver
    FElupeSolver(backend='superlu', permc_spec='ND')
    >>> solver.solver
    SuperLUSolver(permc_spec='ND', ...)

    See Also
    --------
    felupe.solve.SuperLUSolver : A sparse direct solver by SuperLU, tuned for the
        linear equation systems of the finite element method.
    """

    def __init__(self, backend=None, **kwargs):
        if backend not in BACKENDS:
            raise ValueError(
                f'The backend must be None, "faer" or "superlu", not {backend!r}.'
            )

        self.kwargs = kwargs
        self._backend = backend
        self._solver = None

        # an explicit backend "faer" requires felupe-faer (raise early)
        if backend == "faer":
            _import_faer(required=True)

    @property
    def backend(self):
        """The backend of the solver, ``"faer"`` or ``"superlu"``. For the default
        ``backend=None``, felupe-faer is imported to check if it is available."""

        if self._backend is None:
            self._backend = "superlu" if _import_faer() is None else "faer"

        return self._backend

    @property
    def solver(self):
        """The solver of the backend, i.e. an instance of
        :class:`felupe_faer.FaerSolver` or :class:`~felupe.solve.SuperLUSolver`. It is
        created on the first access."""

        if self._solver is None:
            if self.backend == "faer":
                self._solver = _import_faer(required=True).FaerSolver(**self.kwargs)
            else:
                self._solver = SuperLUSolver(**self.kwargs)

        return self._solver

    def reset(self):
        """Reset the solver of the backend at the beginning of a new Newton-Raphson
        solve, if it was already created and if it supports a reset, see
        :meth:`felupe_faer.FaerSolver.reset` (not available in felupe-faer 0.4.0).

        The fallbacks of :class:`felupe_faer.FaerSolver` to double precision and to
        the :math:`LU` decompositions are sticky for the analyzed sparsity pattern. A
        reset restores the :math:`LDL^T` decomposition (and the precision) of the first
        attempt, without a new analysis of the pattern. This is called by
        :func:`~felupe.newtonraphson` at the beginning, i.e. for each substep of a
        :class:`~felupe.Job`. Otherwise, e.g. the (nearly) singular matrix of a
        diverged attempt of a cutback would move the solver on to the :math:`LU`
        decomposition for all remaining substeps. :class:`~felupe.solve.SuperLUSolver`
        has no state to reset.
        """

        reset = getattr(self._solver, "reset", None)

        if reset is not None:
            reset()

    def __repr__(self):
        args = [f"backend={self.backend!r}"]
        args += [f"{key}={value!r}" for key, value in self.kwargs.items()]

        return f"FElupeSolver({', '.join(args)})"

    def __call__(self, A, b):
        """Solve the linear equation system ``A x = b`` by the solver of the backend.

        Parameters
        ----------
        A : scipy.sparse.sparray or scipy.sparse.spmatrix or ndarray
            The square matrix of the linear equation system.
        b : ndarray or scipy.sparse.sparray or scipy.sparse.spmatrix
            The right-hand side(s) with the shape ``(n,)``, ``(n, 1)`` or ``(n, m)``.

        Returns
        -------
        ndarray
            The solution with the shape ``(n,)`` for a single right-hand side or
            ``(n, m)`` for multiple right-hand sides.
        """

        return self.solver(A, b)
