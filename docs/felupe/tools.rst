Tools
~~~~~

.. currentmodule:: felupe

**Optimization**

.. autosummary::

   newtonraphson
   tools.IterationState
   tools.NewtonResult
   NewtonConvergenceError
   tools.embed

**Linear Solver**

.. autosummary::

   solve.FElupeSolver
   solve.SuperLUSolver
   solve.nested_dissection

**Event Dispatcher**

.. autosummary::

   tools.EventDispatcher
   tools.Context

**Export of Results**

.. autosummary::

   save

**Convert Cell-Data to Point-Data**

.. autosummary::

   topoints
   project
   tools.extrapolate

**Reaction-Force and -Moment**

.. autosummary::

   tools.force
   tools.moment
   tools.curve

**Detailed API Reference**

.. autofunction:: felupe.newtonraphson

.. autoclass:: felupe.tools.IterationState
   :members:

.. autoclass:: felupe.tools.NewtonResult
   :members:

.. autoclass:: felupe.NewtonConvergenceError

.. autofunction:: felupe.tools.embed

.. autoclass:: felupe.solve.FElupeSolver
   :members: backend, solver, reset, __call__

.. autoclass:: felupe.solve.SuperLUSolver
   :members: factorize, __call__

.. autofunction:: felupe.solve.nested_dissection

.. autoclass:: felupe.tools.EventDispatcher
   :members:

.. autoclass:: felupe.tools.Context
   :members:

.. autofunction:: felupe.save

.. autofunction:: felupe.topoints

.. autofunction:: felupe.project

.. autofunction:: felupe.tools.extrapolate

.. autofunction:: felupe.tools.force

.. autofunction:: felupe.tools.moment

.. autofunction:: felupe.tools.curve
