Use External Solvers
--------------------

The default solver of FElupe is :class:`~felupe.solve.FElupeSolver`. It uses the sparse
direct solver of `felupe-faer <https://github.com/adtzlr/felupe-faer>`_, based on the
supernodal factorizations of `faer <https://github.com/sarah-quinones/faer-rs>`_, if it
is installed (``pip install felupe[faer]``, also included in ``pip install
felupe[all]``). Otherwise, it uses SuperLU of SciPy (and SciPy is already a dependency
of FElupe), see :class:`~felupe.solve.SuperLUSolver`. Its options of
:func:`~scipy.sparse.linalg.splu` are tuned for the (structurally) symmetric matrices of
the finite element method, also with non-symmetric values, e.g. of frictional contacts.
While SuperLU is definitely a good choice for small to mid-sized problems, felupe-faer
is faster, especially for larger models in 3d. This section demonstrates several other
possibilities, e.g. a fast direct solver from
`PyPardiso <https://github.com/haasad/PyPardisoProject>`_ (``pip install pypardiso``)
and the :func:`~scipy.sparse.linalg.minres` iterative solver from ``SciPy``. Custom
solvers may be passed to the evaluation of a :class:`~felupe.Job`.

..  code-block:: python

    import felupe as fem

    solver = fem.solve.FElupeSolver()  # (default)

    job = fem.Job(steps)
    job.evaluate(solver=solver) # function `x = solver(A, b)`

The backend of the default solver may also be chosen explicitly. Keyword arguments are
passed to the solver of the backend.

.. tab:: felupe-faer (default, if installed)

   Ensure to have `felupe-faer <https://github.com/adtzlr/felupe-faer>`_ installed.

   ..  code-block:: bash

       pip install felupe[faer]

   ..  code-block:: python

       import felupe as fem

       solver = fem.solve.FElupeSolver(backend="faer")

       # e.g. a mixed-precision solve (factorization in single precision)
       import numpy as np

       solver = fem.solve.FElupeSolver(backend="faer", dtype=np.float32)

.. tab:: SuperLU (default, if felupe-faer is not installed)

   ..  code-block:: python

       import felupe as fem

       solver = fem.solve.FElupeSolver(backend="superlu")

Solvers from SciPy Sparse:

.. tab:: SciPy Sparse (direct)

   .. code-block:: python

      import felupe as fem

      # the default solver without felupe-faer, based on scipy.sparse.linalg.splu
      solver = fem.solve.SuperLUSolver()

      # with a nested dissection ordering, faster for larger meshes in 3d
      solver = fem.solve.SuperLUSolver(permc_spec="ND")

.. tab:: SciPy Sparse (direct, without tuned options)

   ..  code-block:: python

       # the default solver of FElupe before v12.0.0
       from scipy.sparse.linalg import spsolve

.. tab:: SciPy Sparse (iterative)

   ..  note::

       ``minres`` may be replaced by another iterative method, e.g. ``cg``.

   ..  code-block:: python
        
       import scipy.sparse.linalg as spla

       def solver(A, b):
           "Wrapper function for iterative solvers from scipy.sparse.linalg."
           
           return spla.minres(A, b, rtol=1e-4)[0]

Solvers from external packages:

.. tab:: PyPardiso (direct)

   Ensure to have `PyPardiso <https://github.com/haasad/PyPardisoProject>`_  installed.

   ..  code-block:: bash
      
       pip install pypardiso

   ..  code-block:: python
      
       from pypardiso import spsolve

.. tab:: PyPardiso (direct, optionally symmetric)

   Ensure to have `PyPardiso <https://github.com/haasad/PyPardisoProject>`_  installed.

   ..  code-block:: bash
      
       pip install pypardiso

   ..  code-block:: python
      
       from pypardiso import PyPardisoSolver
       from scipy.sparse import triu

       def spsolve(A, b):
           # mtype = 1: real and structurally symmetric, supernode pivoting
           # mtype = 2: real and symmetric positive definite
           # mtype =-2: real and symmetric indefinite, 
           #             diagonal or Bunch-Kaufman pivoting
           # mtype = 6: complex and symmetric
           # mtype = 11: default
           return PyPardisoSolver(mtype=-2).solve(triu(A, format="csr"), b).squeeze()
