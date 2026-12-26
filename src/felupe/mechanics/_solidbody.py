# SPDX-License-Identifier: GPL-3.0-or-later

import inspect

import numpy as np

from ..assembly import IntegralForm
from ..view import ViewSolid
from ..view._backends import take_screenshot
from ._helpers import (
    Assemble,
    Evaluate,
    Results,
    cauchy_stress,
    kirchhoff_stress,
    mass_matrix,
)


class Solid:
    "Base class for solid bodies which provides methods for visualisations."

    time_step = None

    def _with_time_increment(self, kwargs):
        """Return the keyword-arguments for the methods ``gradient`` and ``hessian`` of
        the material, with the time increment ``dtime=time_step`` of a time-dependent
        material (an explicitly given time increment is kept)."""

        if not getattr(self.umat, "time_dependent", False) or "dtime" in kwargs:
            return kwargs

        if self.time_step is None:
            raise ValueError(
                f"The material {type(self.umat).__name__} of the "
                f"{type(self).__name__} is time-dependent and requires the time "
                "increment `time_step` of the solid body. Add a time step item to the "
                "ramp of the step, e.g. `time = fem.TimeStep(items=[solid])` and "
                "`fem.Step(items, ramp={time: fem.math.linsteps([0, 1], num=10)})`, "
                "or set the time increment `solid.time_step`."
            )

        return {**kwargs, "dtime": self.time_step}

    def view(
        self,
        point_data=None,
        cell_data=None,
        cell_type=None,
        project=None,
        stress_type="Cauchy",
    ):
        """View the solid with optional given dicts of point- and cell-data items.

        Parameters
        ----------
        point_data : dict or None, optional
            Additional point-data dict (default is None).
        cell_data : dict or None, optional
            Additional cell-data dict (default is None).
        cell_type : pyvista.CellType or None, optional
            Cell-type of PyVista (default is None).
        project : callable or None, optional
            Project stress at quadrature-points to mesh-points (default is None).
        stress_type : str or None, optional
            The type of stress which is exported, either "Cauchy", "Kirchhoff" or None.
            If None, the first Piola-Kirchhoff stress (engineering stress in linear
            elasticity) is used. Default is "Cauchy".

        Returns
        -------
        felupe.ViewSolid
            An object which provides visualization methods for solid bodies,
            e.g. :class:`felupe.SolidBody`.

        See Also
        --------
        felupe.ViewSolid : Visualization methods for :class:`felupe.SolidBody`.
        felupe.project: Project given values at quadrature-points to mesh-points.
        felupe.topoints: Shift given values at quadrature-points to mesh-points.
        """

        return ViewSolid(
            self.field,
            solid=self,
            point_data=point_data,
            cell_data=cell_data,
            cell_type=cell_type,
            project=project,
            stress_type=stress_type,
        )

    def plot(self, *args, project=None, **kwargs):
        """Plot the solid body.

        See Also
        --------
        felupe.Scene.plot: Plot method of a scene.
        felupe.project: Project given values at quadrature-points to mesh-points.
        felupe.topoints: Shift given values at quadrature-points to mesh-points.
        """

        stress_type = "Cauchy"

        if len(args) > 0:
            name = kwargs.pop("name", args[0])

            if "Stress" in name:
                stress_type = (
                    name.lower()
                    .split("principal values of ")[-1]
                    .split("equivalent of ")[-1]
                    .split("stress")[0]
                    .rstrip()
                )

        if len(stress_type) == 0:
            stress_type = None

        return self.view(project=project, stress_type=stress_type).plot(*args, **kwargs)

    def screenshot(
        self,
        *args,
        filename="solidbody.png",
        transparent_background=None,
        scale=None,
        **kwargs,
    ):
        """Take a screenshot of the solid body.

        See Also
        --------
        pyvista.Plotter.screenshot: Take a screenshot of a PyVista plotter.
        """

        return take_screenshot(
            self.plot,
            *args,
            filename=filename,
            transparent_background=transparent_background,
            scale=scale,
            **kwargs,
        )

    def imshow(self, *args, ax=None, dpi=None, **kwargs):
        """Take a screenshot of the solid body, show the image data in a figure and
        return the ax.
        """

        if ax is None:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(dpi=dpi)

        ax.imshow(self.screenshot(*args, filename=None, **kwargs))
        ax.set_axis_off()

        return ax


class SolidBody(Solid):
    r"""A SolidBody with methods for the assembly of sparse vectors/matrices.

    Parameters
    ----------
    umat : class
        A class which provides methods for evaluating the gradient and the hessian of
        the strain energy density function per unit undeformed volume. The function
        signatures must be ``dψdF, ζ_new = umat.gradient([F, ζ])`` for
        the gradient and ``d2ψdFdF = umat.hessian([F, ζ])`` for the hessian of
        the strain energy density function :math:`\psi(\boldsymbol{F})`, where
        :math:`\boldsymbol{F}` is the deformation gradient tensor and :math:`\zeta`
        holds the array of internal state variables. A time-dependent material, i.e. a
        material with an attribute ``time_dependent`` which is True, takes the time
        increment as additional keyword-argument, ``umat.gradient([F, ζ], dtime=Δt)``
        and ``umat.hessian([F, ζ], dtime=Δt)``.
    field : FieldContainer
        A field container with one or more fields.
    statevars : ndarray or None, optional
        Array of initial internal state variables (default is None).
    density : float or None, optional
        The density of the solid body.
    block : bool, optional
        Assemble a sparse matrix from sparse sub-blocks or assemble a sparse vector by
        stacking sparse matrices vertically (row wise). Default is True.
    apply : callable or None, optional
        Apply a callable on the assembled vectors and sparse matrices. Default is None.
    multiplier : float or None, optional
        A scale factor for the assembled vector and matrix. Default is None.
    grad : list of bool or None, optional
        A list with gradient flags for the individual fields. If None, the gradient
        will be computed for the first field, whereas the for the remaining fields, the
        field values (no gradient) will be used. Default is None.
    time_step : float or None, optional
        The time increment :math:`\Delta t` of a time-dependent material, which is
        usually updated by a :class:`~felupe.TimeStep` (default is None).

    Attributes
    ----------
    evaluate : mechanics.Evaluate
        Methods to evaluate the constitutive material of the solid body, which store
        their results in ``results``. A given field container replaces the field
        container of the solid body.

        * ``evaluate.gradient(field=None, args=(), kwargs=None)``: the gradients of the
          strain energy density function, i.e. the first Piola-Kirchhoff stress tensor
          :math:`\boldsymbol{P}` and, for mixed fields, the gradients w.r.t. the other
          fields. The arguments are passed to the gradient of the material.
        * ``evaluate.hessian(field=None, args=(), kwargs=None)``: the hessians of the
          strain energy density function, i.e. the fourth-order elasticity tensor and,
          for mixed fields, the other second partial derivatives.
        * ``evaluate.stress(field=None)``: the first Piola-Kirchhoff stress tensor.
        * ``evaluate.kirchhoff_stress(field=None)``: the Kirchhoff stress tensor
          :math:`\boldsymbol{\tau} = \boldsymbol{P}\ \boldsymbol{F}^T`.
        * ``evaluate.cauchy_stress(field=None)``: the Cauchy stress tensor
          :math:`\boldsymbol{\sigma} = J^{-1}\ \boldsymbol{P}\ \boldsymbol{F}^T`.

    Notes
    -----
    The total potential energy of internal forces is given in Eq. :eq:`solidbody`

    ..  math::
        :label: solidbody

        \Pi_{int}(\boldsymbol{F}) = \int_V \psi(\boldsymbol{F})\ dV

    with its variation, see Eq. :eq:`solidbody-variation`

    ..  math::
        :label: solidbody-variation

        \delta_\boldsymbol{u}(\Pi_{int}) =
            \int_V \frac{\partial \psi}{\partial \boldsymbol{F}} \ dV
        \longrightarrow \boldsymbol{f}_\boldsymbol{u}

    and linearization, see Eq. :eq:`solidbody-linearization`. The right-arrows in
    Eq. :eq:`solidbody-variation` and Eq. :eq:`solidbody-linearization`
    represent the assembly into system scalars, vectors or matrices.

    ..  math::
        :label: solidbody-linearization

        \delta_\boldsymbol{u}\Delta_\boldsymbol{u}(\Pi_{int}) =
            \int_V \delta\boldsymbol{F} :
                \frac{\partial^2 \psi}{
                    \partial \boldsymbol{F}\ \partial \boldsymbol{F}
                } : \Delta\boldsymbol{F}\ dV
        \longrightarrow \boldsymbol{K}_{\boldsymbol{u}\boldsymbol{u}}

    The displacement-based formulation leads to a linearized equation system as given in
    Eq. :eq:`solidbody-final`.

    ..  math::
        :label: solidbody-final

        \boldsymbol{K}_{\boldsymbol{u}\boldsymbol{u}} \cdot \delta \boldsymbol{u} +
            \boldsymbol{f}_\boldsymbol{u} = \boldsymbol{0}

    ..  note::
        This class also supports ``umat`` with mixed-field formulations like
        :class:`~felupe.NearlyIncompressible` or :class:`~felupe.ThreeFieldVariation`.

    Examples
    --------
    ..  pyvista-plot::
        :force_static:

        >>> import felupe as fem
        >>>
        >>> mesh = fem.Cube(n=6)
        >>> region = fem.RegionHexahedron(mesh)
        >>> field = fem.FieldContainer([fem.Field(region, dim=3)])
        >>> boundaries = fem.dof.uniaxial(field, clamped=True)
        >>>
        >>> umat = fem.NeoHooke(mu=1, bulk=2)
        >>> solid = fem.SolidBody(umat, field)
        >>>
        >>> table = fem.math.linsteps([0, 1], num=5)
        >>> step = fem.Step(
        ...     items=[solid],
        ...     ramp={boundaries["move"]: table},
        ...     boundaries=boundaries,
        ... )
        >>>
        >>> job = fem.Job(steps=[step]).evaluate()
        >>> solid.plot("Principal Values of Cauchy Stress").show()

    A time-dependent material, e.g. a viscoelastic material, takes the time increment
    of the solid body as input, like the deformation gradient. The time is ramped by a
    :class:`~felupe.TimeStep`, which updates the time increment of the solid body
    before each substep. The all-zero state variables of the viscoelastic material,
    the components of the upper triangle of the deviation of the inelastic right
    Cauchy-Green deformation tensor from the identity, are the undeformed state.

    >>> umat = fem.Hyperelastic(
    ...     fem.finite_strain_viscoelastic, mu=1.0, eta=1.0, nstatevars=6
    ... ) & fem.Volumetric(bulk=2.0)
    >>> solid = fem.SolidBody(umat, field)
    >>> time = fem.TimeStep(items=[solid])
    >>> step = fem.Step(
    ...     items=[solid],
    ...     ramp={boundaries["move"]: table, time: 10 * table},
    ...     boundaries=boundaries,
    ... )
    >>> job = fem.Job(steps=[step]).evaluate()
    >>> float(solid.time_step)
    2.0

    See Also
    --------
    felupe.SolidBodyNearlyIncompressible : A (nearly) incompressible solid body with
        methods for the assembly of sparse vectors/matrices.
    felupe.TimeStep : A time step item, which updates the time increment of other items.
    """

    def __init__(
        self,
        umat,
        field,
        statevars=None,
        density=None,
        block=True,
        apply=None,
        multiplier=None,
        grad=None,
        time_step=None,
    ):
        self.umat = umat
        self.field = field
        self.density = density
        self.block = block
        self.apply = apply
        self.grad = grad
        self.time_step = time_step

        self.results = Results(stress=True, elasticity=True)
        self.results.kinematics = self._extract(self.field)

        if statevars is not None:
            # state variables are located in the results
            self.results.statevars = statevars

        else:
            # init the shape of the state variables
            statevars_shape = (0,)

            # take the shape of the last item of the list if the provided umat has an
            # x-attribute
            if hasattr(umat, "x"):
                statevars_shape = umat.x[-1].shape

            # create and fill the array of state variables with zeros
            # state variables are located in the results
            self.results.statevars = np.zeros(
                (
                    *statevars_shape,
                    field.region.quadrature.npoints,
                    field.region.mesh.ncells,
                ),
                dtype=self.field[0].values.dtype,
            )

        self.assemble = Assemble(
            vector=self._vector,
            matrix=self._matrix,
            mass=self._mass,
            multiplier=multiplier,
        )

        self.evaluate = Evaluate(
            gradient=self._gradient,
            hessian=self._hessian,
            cauchy_stress=self._cauchy_stress,
            kirchhoff_stress=self._kirchhoff_stress,
        )

    def checkpoint(self):
        """Return a checkpoint of the solid body.

        Returns
        -------
        dict
            A dict with checkpoint arrays / objects.

        Examples
        --------
        ..  pyvista-plot::
            :force_static:

            import felupe as fem

            mesh = fem.Rectangle(b=(3, 1), n=(7, 3))
            region = fem.RegionQuad(mesh)
            field = fem.FieldContainer([fem.FieldPlaneStrain(region, dim=2)])

            umat = fem.NeoHooke(mu=1, bulk=2)
            solid = fem.SolidBody(umat=umat, field=field)

            # 1. vertical compression
            boundaries = fem.dof.uniaxial(field, clamped=True, sym=False, axis=1)
            ramp = {boundaries["move"]: fem.math.linsteps([0, -0.2], num=2)}
            step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
            job = fem.Job(steps=[step]).evaluate()

            # checkpoint the current state of deformation
            checkpoint = solid.checkpoint()

            # 2a. horizontal shear (right)
            boundaries = fem.dof.shear(field, sym=False, moves=(0, 0, -0.2))
            ramp = {boundaries["move"]: fem.math.linsteps([0, 1], num=2)}
            step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
            job = fem.Job(steps=[step]).evaluate()

            # (1.) restore compression without shear
            solid.restore(checkpoint)

            # 2b. horizontal shear (left)
            boundaries = fem.dof.shear(field, sym=False, moves=(0, 0, -0.2))
            ramp = {boundaries["move"]: fem.math.linsteps([0, -1], num=2)}
            step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
            job = fem.Job(steps=[step]).evaluate()

        See Also
        --------
        felupe.SolidBody.restore : Restore a checkpoint of a solid body inplace.
        """

        return {
            **self.field.checkpoint(),
            "results.statevars": self.results.statevars.copy(),
        }

    def restore(self, checkpoint, restore_statevars=True):
        """Restore a checkpoint inplace.

        Parameters
        ----------
        checkpoint : dict
            A dict with checkpoint arrays / objects.
        restore_statevars : bool, optional
            Flag to restore state variables. This is a power feature and must be used
            with caution! Default is True.

        See Also
        --------
        felupe.SolidBody.checkpoint : Return a checkpoint of the solid body.
        """

        self.field.restore(checkpoint)
        if restore_statevars:
            # a copy is assigned, because the state variables may be initialized
            # after the checkpoint was created (e.g. the temperature of a thermal
            # solid body)
            self.results.statevars = checkpoint["results.statevars"].copy()

        # results must be re-evaluated
        self.evaluate.gradient(self.field)
        self.evaluate.hessian(self.field)

        # reset force and stiffness
        self.results.force = None
        self.results.stiffness = None

    def revolve(self, n=11, phi=180, x0=None):
        """Return a revolved solid body.

        Parameters
        ----------
        n : int, optional
            Number of n-point revolutions (or (n-1) cell revolutions), default is 11.
        phi : float or ndarray, optional
            Revolution angle in degree (default is 180).
        x0 : FieldContainer or None, optional
            The revolved top-level field container. Default is None.

        Returns
        -------
        SolidBody
            The revolved solid body.

        Examples
        --------
        First, create an axisymmetric model. A non-homogeneous uniaxial tension load
        case is applied on the solid body.

        ..  pyvista-plot::
            :context:
            :force_static:

            >>> import felupe as fem
            >>>
            >>> region = fem.RegionQuad(mesh=fem.Rectangle(n=6))
            >>> field = fem.FieldContainer([fem.FieldAxisymmetric(region, dim=2)])
            >>>
            >>> umat = fem.NeoHookeCompressible(mu=1, lmbda=2)
            >>> solid = fem.SolidBody(umat=umat, field=field)
            >>>
            >>> boundaries = fem.dof.uniaxial(solid.field, clamped=True, sym=False)
            >>> step = fem.Step(items=[solid], boundaries=boundaries)
            >>> job = fem.Job(steps=[step]).evaluate()
            >>>
            >>> solid.plot("Principal Values of Cauchy Stress").show()

        The solid body is now revolved around the x-axis. This model may now be used to
        apply non-axisymmetric loads. Here, the same load case is also applied on the
        3d-model.

        ..  pyvista-plot::
            :context:
            :force_static:

            >>> new_solid = solid.revolve(n=11, phi=180)
            >>> boundaries = fem.dof.uniaxial(
            ...     new_solid.field, clamped=True, sym=(0, 0, 1)
            ... )
            >>>
            >>> step = fem.Step(items=[new_solid], boundaries=boundaries)
            >>> job = fem.Job(steps=[step]).evaluate()
            >>>
            >>> new_solid.plot("Principal Values of Cauchy Stress").show()

        See Also
        --------
        SolidBodyNearlyIncompressible.revolve : Return a revolved solid body

        """

        new_field = self.field.revolve(n=n, phi=phi)
        if hasattr(self.field, "x0"):
            if x0 is None:
                raise ValueError(
                    "The revolved top-level field container must be provided as the"
                    " x0-argument."
                )
            new_field.x0 = x0

        # create a new solid body
        new_solid = SolidBody(
            umat=self.umat,
            field=new_field,
            density=self.density,
            block=self.block,
            apply=self.apply,
            multiplier=self.assemble.multiplier,
            time_step=self.time_step,
        )

        # expand state variables along the trailing axes of the quadrature points and
        # the cells, i.e. the components are not repeated (no rotation is applied here)
        new_shape = np.array(new_solid.results.statevars.shape)
        old_shape = np.array(self.results.statevars.shape)

        reps = np.ones(len(new_shape), dtype=int)
        reps[-2:] = new_shape[-2:] // old_shape[-2:]

        new_solid.results.statevars[:] = np.tile(self.results.statevars, reps)

        return new_solid

    def _vector(
        self,
        field=None,
        parallel=False,
        items=None,
        args=(),
        kwargs=None,
        block=None,
        apply=None,
    ):
        if kwargs is None:
            kwargs = {}

        if field is not None:
            self.field = field

        if block is None:
            block = self.block

        if apply is None:
            apply = self.apply

        # evaluate the (first Piola-Kirchhoff) stress tensor and store it in the results
        self.results.stress = self._gradient(field, args=args, kwargs=kwargs)

        # assemble the internal force vector
        # optionally, use only the first n items for mixed-field formulations
        self.results.force = IntegralForm(
            fun=self.results.stress[slice(items)],
            v=self.field,
            dV=self.field.region.dV,
            grad_v=self.grad,
        ).assemble(parallel=parallel, block=block)

        # apply a callback on the assembled internal force vector
        if apply is not None:
            self.results.force = apply(self.results.force)

        return self.results.force

    def _matrix(
        self,
        field=None,
        parallel=False,
        items=None,
        args=(),
        kwargs=None,
        block=None,
        apply=None,
    ):
        if kwargs is None:
            kwargs = {}

        if field is not None:
            self.field = field

        if block is None:
            block = self.block

        if apply is None:
            apply = self.apply

        # evaluate the fourth-order elasticity tensor and store it in the results
        # (associated to the first Piola-Kirchhoff stress tensor, i.e. the partial
        # derivative of the first Piola-Kirchhoff stress tensor w.r.t. the deformation
        # gradient tensor)
        self.results.elasticity = self._hessian(field, args=args, kwargs=kwargs)

        # assemble the (sparse) tangent stiffness matrix
        # optionally, use only the first n items for mixed-field formulations
        form = IntegralForm(
            fun=self.results.elasticity[slice(items)],
            v=self.field,
            u=self.field,
            dV=self.field.region.dV,
            grad_v=self.grad,
            grad_u=self.grad,
        )

        # in a first step, integrate the weak-form and store the stiffness values
        # (this dense array is only allocated once and will be re-used in all following
        # evaluations)
        self.results.stiffness_values = form.integrate(
            parallel=parallel, out=self.results.stiffness_values
        )

        # finally, the dense array of stiffness-values is assembled into the sparse
        # matrix
        self.results.stiffness = form.assemble(
            values=self.results.stiffness_values, block=block
        )

        # apply a callback on the assembled tangent stiffness matrix
        if apply is not None:
            self.results.stiffness = apply(self.results.stiffness)

        return self.results.stiffness

    def _extract(self, field):
        "Evaluate and return the kinematics (the deformation gradient tensor)."

        self.field = field

        kwargs = dict(out=self.results.kinematics, grad=self.grad)

        if kwargs["grad"] is None:
            kwargs.pop("grad")  # grad=None is not supported in FieldContainer.extract()

        self.results.kinematics = self.field.extract(**kwargs)

        return self.results.kinematics

    def _gradient(self, field=None, args=(), kwargs=None):
        r"""Evaluate the gradient of the strain energy density function w.r.t. the
        kinematics, i.e. the first Piola-Kirchhoff stress tensor for a field of
        displacements, see Eq. :eq:`solidbody-gradient`, and store it in the results.
        This method is called by ``evaluate.gradient()``.

        ..  math::
            :label: solidbody-gradient

            \boldsymbol{P} = \frac{\partial \psi}{\partial \boldsymbol{F}}

        Parameters
        ----------
        field : FieldContainer or None, optional
            A field container which replaces the field container of the solid body. If
            None, the field container of the solid body is used (default is None).
        args : tuple, optional
            Optional positional arguments for the gradient of the material (default is
            an empty tuple).
        kwargs : dict or None, optional
            Optional keyword arguments for the gradient of the material (default is
            None).

        Returns
        -------
        list of ndarray
            The gradients of the strain energy density function, i.e. the first
            Piola-Kirchhoff stress tensor and, for mixed fields, the gradients w.r.t.
            the other fields, without the state variables.

        Notes
        -----
        The updated state variables are stored as temporary state variables in the
        results, ``results._statevars``. They become the state variables
        ``results.statevars`` only for a valid solution, e.g. after a converged
        Newton-Raphson iteration.
        """
        if kwargs is None:
            kwargs = {}

        # update the deformation gradient
        if field is not None:
            self.field = field
            self.results.kinematics = self._extract(self.field)

        # the time increment of a time-dependent material
        kwargs = self._with_time_increment(kwargs)

        if "out" in inspect.signature(self.umat.gradient).parameters:
            kwargs["out"] = self.results.gradient

        # evaluate the partial derivative of the strain energy density w.r.t. the
        # deformation gradient
        gradient = self.umat.gradient(
            [*self.results.kinematics, self.results.statevars], *args, **kwargs
        )
        # store the first Piola-Kirchhoff stress tensor in the results
        self.results.gradient = gradient[0]

        # store all gradients and the temporary state variables in the results
        # the state variables are only updated to the public results-attribute if the
        # solution is valid
        self.results.stress, self.results._statevars = gradient[:-1], gradient[-1]

        return self.results.stress

    def _hessian(self, field=None, args=(), kwargs=None):
        r"""Evaluate the hessian of the strain energy density function w.r.t. the
        kinematics, i.e. the fourth-order elasticity tensor for a field of
        displacements, see Eq. :eq:`solidbody-hessian`, and store it in the results.
        This method is called by ``evaluate.hessian()``.

        ..  math::
            :label: solidbody-hessian

            \mathbb{A} = \frac{\partial^2 \psi}{\partial \boldsymbol{F}\
                \partial \boldsymbol{F}}

        Parameters
        ----------
        field : FieldContainer or None, optional
            A field container which replaces the field container of the solid body. If
            None, the field container of the solid body is used (default is None).
        args : tuple, optional
            Optional positional arguments for the hessian of the material (default is
            an empty tuple).
        kwargs : dict or None, optional
            Optional keyword arguments for the hessian of the material (default is
            None).

        Returns
        -------
        list of ndarray
            The hessians of the strain energy density function, i.e. the fourth-order
            elasticity tensor and, for mixed fields, the other second partial
            derivatives.
        """
        if kwargs is None:
            kwargs = {}

        if field is not None:
            self.field = field
            self.results.kinematics = self._extract(self.field)

        # the time increment of a time-dependent material
        kwargs = self._with_time_increment(kwargs)

        if "out" in inspect.signature(self.umat.hessian).parameters:
            kwargs["out"] = self.results.hessian

        # evaluate the second partial derivative of the strain energy density w.r.t. the
        # deformation gradient
        self.results.elasticity = self.umat.hessian(
            [*self.results.kinematics, self.results.statevars], *args, **kwargs
        )

        # store the partial derivative of the first Piola-Kirchhoff stress tensor w.r.t.
        # the deformation gradient in the results
        self.results.hessian = self.results.elasticity[0]

        return self.results.elasticity

    def _kirchhoff_stress(self, field=None):
        r"""Evaluate the gradient, see ``evaluate.gradient()``, and return the Kirchhoff
        stress tensor, see Eq. :eq:`solidbody-kirchhoff-stress`. This method is called
        by ``evaluate.kirchhoff_stress()``.

        ..  math::
            :label: solidbody-kirchhoff-stress

            \boldsymbol{\tau} = \boldsymbol{P}\ \boldsymbol{F}^T

        Parameters
        ----------
        field : FieldContainer or None, optional
            A field container which replaces the field container of the solid body. If
            None, the field container of the solid body is used (default is None).

        Returns
        -------
        ndarray
            The Kirchhoff stress tensor.

        See Also
        --------
        felupe.mechanics.kirchhoff_stress : Return the Kirchhoff stress tensor for given
            first Piola-Kirchhoff stress and deformation gradient tensors.
        """
        self._gradient(field)

        # the stress tensor of the formulation and the deformation gradient tensor
        P = self.results.stress[0]
        F = self.results.kinematics[0]

        return kirchhoff_stress(P, F)

    def _cauchy_stress(self, field=None):
        r"""Evaluate the gradient, see ``evaluate.gradient()``, and return the Cauchy
        stress tensor, see Eq. :eq:`solidbody-cauchy-stress`. This method is called by
        ``evaluate.cauchy_stress()``.

        ..  math::
            :label: solidbody-cauchy-stress

            \boldsymbol{\sigma} = \frac{1}{J}\ \boldsymbol{P}\ \boldsymbol{F}^T

        For two-dimensional tensors, the volume ratio :math:`J` is not available and the
        Kirchhoff stress tensor is returned (with a warning).

        Parameters
        ----------
        field : FieldContainer or None, optional
            A field container which replaces the field container of the solid body. If
            None, the field container of the solid body is used (default is None).

        Returns
        -------
        ndarray
            The Cauchy stress tensor.

        See Also
        --------
        felupe.mechanics.cauchy_stress : Return the Cauchy stress tensor for given first
            Piola-Kirchhoff stress and deformation gradient tensors.
        """
        self._gradient(field)

        # the stress tensor of the formulation and the deformation gradient tensor
        P = self.results.stress[0]
        F = self.results.kinematics[0]

        return cauchy_stress(P, F)

    def _mass(self, density=None):
        if density is None:
            density = self.density

        return mass_matrix(self.field, density)
