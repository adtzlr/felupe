# SPDX-License-Identifier: GPL-3.0-or-later

import inspect

import numpy as np

from ..assembly import IntegralForm
from ..constitution import AreaChange
from ..constitution.hyperelasticity._volumetric_strain_energy import (
    _volumetric_strain_energy,
)
from ..field import FieldAxisymmetric
from ..math import ddot, dya
from ._helpers import (
    Assemble,
    Evaluate,
    Results,
    StateNearlyIncompressible,
    cauchy_stress,
    kirchhoff_stress,
    mass_matrix,
)
from ._solidbody import Solid


class SolidBodyNearlyIncompressible(Solid):
    r"""A (nearly) incompressible solid body with methods for the assembly of sparse
    vectors/matrices. The constitutive material definition must provide the distortional
    part of the strain energy density function per unit undeformed volume only. The
    volumetric part of the strain energy density function is automatically added on
    additional internal (dual) cell-wise constant fields.

    Parameters
    ----------
    umat : class
        A class which provides methods for evaluating the gradient and the hessian of
        the isochoric part of the strain energy density function per unit undeformed
        volume :math:`\hat\psi(\boldsymbol{F})`. The function signatures must be
        ``dψdF, ζ_new = umat.gradient([F, ζ])`` for the gradient and
        ``d2ψdFdF = umat.hessian([F, ζ])`` for the hessian of
        the strain energy density function :math:`\hat{\psi}(\boldsymbol{F})`, where
        :math:`\boldsymbol{F}` is the deformation gradient tensor and :math:`\zeta`
        holds the array of internal state variables. A time-dependent material, i.e. a
        material with an attribute ``time_dependent`` which is True, takes the time
        increment as additional keyword-argument, ``umat.gradient([F, ζ], dtime=Δt)``
        and ``umat.hessian([F, ζ], dtime=Δt)``.
    field : FieldContainer
        A field container with one or more fields.
    bulk : float or None, optional
        The bulk modulus :math:`K` of the volumetric part of the strain energy density
        function :math:`U(\bar{J})`, which is required if ``volumetric`` is a kind. It
        must be None if ``volumetric`` is an instance, which holds its own parameters.
        Default is None.
    state : StateNearlyIncompressible or None, optional
        A valid initial state for a (nearly) incompressible solid (default is None).
    statevars : ndarray or None, optional
        Array of initial internal state variables (default is None).
    density : float or None, optional
        The density of the solid body.
    volumetric : str or VolumetricStrainEnergy, optional
        The volumetric part of the strain energy density function :math:`U(\bar{J})`,
        given by a kind with the bulk modulus, ``"volume-ratio"`` for
        :math:`U(\bar{J})=K(\bar{J}-1)^2/2`, ``"stretch"`` for
        :math:`U(\bar{J})=9K(\bar{J}^{1/3}-1)^2/2` or ``"log"`` for
        :math:`U(\bar{J})=K\ln(\bar{J})^2/2`, or by an instance of
        :class:`~felupe.VolumetricStrainEnergy`, e.g. of a custom subclass. Default is
        ``"volume-ratio"``.
    time_step : float or None, optional
        The time increment :math:`\Delta t` of a time-dependent material, which is
        usually updated by a :class:`~felupe.TimeStep` (default is None).

    Attributes
    ----------
    evaluate : mechanics.Evaluate
        Methods to evaluate the constitutive material of the solid body, which store
        their results in ``results``. A given field container replaces the field
        container of the solid body and updates the internal fields of the pressure
        and of the volume ratio by one Newton-Raphson iteration.

        * ``evaluate.gradient(field=None, parallel=False, args=(), kwargs=None)``: a
          list with the first Piola-Kirchhoff stress tensor
          :math:`\boldsymbol{P} = \partial \hat{\psi} / \partial \boldsymbol{F} +
          p\ \partial J / \partial \boldsymbol{F}`. The arguments are passed to the
          gradient of the material.
        * ``evaluate.hessian(field=None, parallel=False, args=(), kwargs=None)``: a
          list with the fourth-order elasticity tensor, including the contribution of
          the internal field of the pressure.
        * ``evaluate.stress(field=None)``: the first Piola-Kirchhoff stress tensor.
        * ``evaluate.kirchhoff_stress(field=None)``: the Kirchhoff stress tensor
          :math:`\boldsymbol{\tau} = \boldsymbol{P}\ \boldsymbol{F}^T`.
        * ``evaluate.cauchy_stress(field=None)``: the Cauchy stress tensor
          :math:`\boldsymbol{\sigma} = J^{-1}\ \boldsymbol{P}\ \boldsymbol{F}^T`.

    Notes
    -----
    ..  note::

        This nearly-incompressible solid body works best with
        :class:`~felupe.RegionQuad` and :class:`~felupe.RegionHexahedron` regions.
        :class:`~felupe.RegionQuadraticTriangle` and
        :class:`~felupe.RegionQuadraticTetra` regions are also supported.

    The total potential energy of internal forces for a three-field variational
    approach, suitable for nearly-incompressible material behaviour, is given in Eq.
    :eq:`nearlyincompressible`

    ..  math::
        :label: nearlyincompressible

        \Pi_{int}(\boldsymbol{F}, p, \bar{J}) =
            \int_V \hat{\psi}(\boldsymbol{F})\ dV +
            \int_V U(\bar{J})\ dV +
            \int_V p (J - \bar{J})\ dV

    with the volumetric part of the strain energy density function :math:`U(\bar{J})`,
    see :class:`~felupe.VolumetricStrainEnergy`. Its first and second derivatives
    w.r.t. the volume ratio are abbreviated by :math:`\bar{U}'=U'(\bar{J})` and
    :math:`\bar{U}''=U''(\bar{J})`. The variations of the total potential energy are
    given in Eq. :eq:`nearlyinc-variations`

    ..  math::
        :label: nearlyinc-variations

        \delta_\boldsymbol{u}(\Pi_{int}) &=
            \int_V \left( \frac{\partial \hat{\psi}}{\partial \boldsymbol{F}} +
            p\ \frac{\partial J}{\partial \boldsymbol{F}} \right) :
            \delta\boldsymbol{F}\ dV
        \longrightarrow \boldsymbol{r}_\boldsymbol{u}

        \delta_p(\Pi_{int}) &=
            \int_V \left( J - \bar{J} \right)\ \delta p\ dV
        \longrightarrow r_p

        \delta_\bar{J}(\Pi_{int}) &=
            \int_V \left( \bar{U}' - p \right)\ \delta \bar{J}\ dV
        \longrightarrow r_{\bar{J}}

    and linearizations, see Eq. :eq:`nearlyinc-linearizations` [1]_ [2]_ [3]_. The
    right-arrows in Eq. :eq:`nearlyinc-variations` and Eq.
    :eq:`nearlyinc-linearizations` represent the assembly into system scalars, vectors
    or matrices.

    ..  math::
        :label: nearlyinc-linearizations

        \delta_\boldsymbol{u}\Delta_\boldsymbol{u}(\Pi_{int}) &=
            \int_V \delta\boldsymbol{F} : \left(
                \frac{\partial^2 \hat{\psi}}{
                    \partial \boldsymbol{F}\ \partial \boldsymbol{F}
                } +
                p \frac{\partial^2 J}{\partial \boldsymbol{F}\ \partial \boldsymbol{F}}
            \right) : \Delta\boldsymbol{F}\ dV
        \longrightarrow \boldsymbol{K}_{\boldsymbol{u}\boldsymbol{u}}


        \delta_\boldsymbol{u}\Delta_p(\Pi_{int}) &= \int_V \delta \boldsymbol{F} :
            \frac{\partial J}{\partial \boldsymbol{F}}\ \Delta p\ dV
        \longrightarrow \boldsymbol{K}_{\boldsymbol{u}p}

        \delta_p\Delta_{\bar{J}}(\Pi_{int}) &=
            \int_V \delta p\ (-1)\ \Delta \bar{J}\ dV
        \longrightarrow -V

        \delta_{\bar{J}}\Delta_{\bar{J}}(\Pi_{int}) &=
            \int_V \delta \bar{J}\ \bar{U}''\ \Delta \bar{J}\ dV
        \longrightarrow \bar{U}''\ V

    The assembled constraint equations for the variations w.r.t. the dual fields
    :math:`p` and :math:`\bar{J}` are given in Eq. :eq:`nearlyinc-constraints`.

    ..  math::
        :label: nearlyinc-constraints

        r_p &= \left( \frac{v}{V} - \bar{J} \right) V

        r_{\bar{J}} &= \left( \bar{U}' - p \right) V


    The volumetric part of the strain energy density function is given by
    ``volumetric``, see :class:`~felupe.VolumetricStrainEnergy` for the kinds
    ``"volume-ratio"`` (default), ``"stretch"`` and ``"log"`` and for a custom
    volumetric part. The undeformed configuration is free of stress only if
    :math:`U'(1)=0`, and a positive second derivative :math:`U''(\bar{J})>0` is
    required for a stable volumetric response.


    **Hu-Washizu Three-Field-Variational Principle**

    The Three-Field-Variation :math:`(\boldsymbol{u},p,\bar{J})` leads to a linearized
    equation system with nine sub block-matrices, see Eq. :eq:`hu-washizu` [4]_.
    Due to the fact that the equation system is derived by a potential, the matrix is
    symmetric and hence, only six independent sub-matrices have to be evaluated.
    Furthermore, by the application of the mean dilatation technique, two of the
    remaining six sub-matrices are identified to be zero. That means four sub-matrices
    are left to be evaluated, where two non-zero sub-matrices are scalar-valued entries.

    ..  math::
        :label: hu-washizu

        \begin{bmatrix}
            \boldsymbol{K}_{\boldsymbol{u}\boldsymbol{u}}
                & \boldsymbol{K}_{\boldsymbol{u}p} & \boldsymbol{0} \\
            \boldsymbol{K}_{\boldsymbol{u}p}^T & 0 & -V \\
            \boldsymbol{0}^T & -V  & \bar{U}''\ V
        \end{bmatrix} \cdot \begin{bmatrix}
            \delta \boldsymbol{u} \\
            \delta p \\
            \delta \bar{J}
        \end{bmatrix} + \begin{bmatrix}
            \boldsymbol{r}_\boldsymbol{u} \\
            r_p \\
            r_\bar{J}
        \end{bmatrix} =
        \begin{bmatrix}
            \boldsymbol{0}\\
            0 \\
            0
        \end{bmatrix}

    A condensed representation of the equation system, only dependent on the primary
    unknowns :math:`\boldsymbol{u}` is carried out. To do so, the second line is
    multiplied by the second derivative :math:`\bar{U}''`, see Eq.
    :eq:`nearlyinc-condensed`.

    ..  math::
        :label: nearlyinc-condensed

        \begin{bmatrix}
            \boldsymbol{K}_{\boldsymbol{u}\boldsymbol{u}}
                & \boldsymbol{K}_{\boldsymbol{u}p} & \boldsymbol{0} \\
            \bar{U}'' \boldsymbol{K}_{\boldsymbol{u}p}^T & 0 & -\bar{U}''\ V \\
            \boldsymbol{0}^T & -V  & \bar{U}''\ V
        \end{bmatrix} \cdot \begin{bmatrix}
            \delta \boldsymbol{u} \\
            \delta p \\
            \delta \bar{J}
        \end{bmatrix} + \begin{bmatrix}
            \boldsymbol{r}_\boldsymbol{u} \\
            \bar{U}''\ r_p \\
            r_\bar{J}
        \end{bmatrix} =
        \begin{bmatrix}
            \boldsymbol{0}\\
            0 \\
            0
        \end{bmatrix}

    Lines two and three are contracted by summation as given in Eq.
    :eq:`nearlyinc-contracted-sum`. This eliminates :math:`\bar{J}` from the unknowns.

    ..  math::
        :label: nearlyinc-contracted-sum

        \begin{bmatrix}
            \boldsymbol{K}_{\boldsymbol{u}\boldsymbol{u}}
                & \boldsymbol{K}_{\boldsymbol{u}p} \\
            \bar{U}'' \boldsymbol{K}_{\boldsymbol{u}p}^T & -V
        \end{bmatrix} \cdot \begin{bmatrix}
            \delta \boldsymbol{u} \\
            \delta p
        \end{bmatrix} + \begin{bmatrix}
            \boldsymbol{r}_\boldsymbol{u} \\
            \bar{U}''\ r_p + r_\bar{J}
        \end{bmatrix} =
        \begin{bmatrix}
            \boldsymbol{0}\\
            0
        \end{bmatrix}

    Next, the second line is left-expanded by
    :math:`\frac{1}{V}~\boldsymbol{K}_{\boldsymbol{u}p}` and both equations are summed
    up again, see :eq:`nearlyinc-contracted-sum-final`.

    ..  math::
        :label: nearlyinc-contracted-sum-final

        \left(
            \boldsymbol{K}_{\boldsymbol{u}\boldsymbol{u}}
                + \frac{\bar{U}''}{V}~\boldsymbol{K}_{\boldsymbol{u}p} \otimes
                    \boldsymbol{K}_{\boldsymbol{u}p}
        \right) \cdot \delta \boldsymbol{u} +
        \boldsymbol{r}_\boldsymbol{u} + \frac{\bar{U}''~r_p + r_\bar{J}}{V}
            \boldsymbol{K}_{\boldsymbol{u}p} = \boldsymbol{0}

    The secondary unknowns are evaluated after solving the primary unknowns, see
    Eq. :eq:`nearlyinc-final`.

    ..  math::
        :label: nearlyinc-final

        \delta \bar{J} &= \frac{1}{V} \delta \boldsymbol{u} \cdot
            \boldsymbol{K}_{\boldsymbol{u}p} + \frac{v}{V} - \bar{J}

        \delta p &= \bar{U}' + \bar{U}''\ \delta \bar{J} - p

    The condensed constraint equation in Eq. :eq:`nearlyinc-contracted-sum-final` is
    given in Eq. :eq:`nearlyinc-constraint`

    ..  math::
        :label: nearlyinc-constraint

        \frac{\bar{U}''~r_p + r_{\bar{J}}}{V} =
            \bar{U}' + \bar{U}'' \left( \frac{v}{V} - \bar{J} \right) - p

    and the deformed volume is evaluated by Eq. :eq:`nearlyinc-deformed-volume`.

    ..  math::
        :label: nearlyinc-deformed-volume

        v = \int_V J\ dV

    The terms :math:`\bar{U}' + \bar{U}''\ (\dots)` in Eq. :eq:`nearlyinc-final` and
    Eq. :eq:`nearlyinc-constraint` are the linearizations of
    :math:`U'(\bar{J} + \delta \bar{J})` and :math:`U'(v/V)`. These linearizations
    are used as given, i.e. each evaluation of the deformation gradient updates the
    internal fields by Eq. :eq:`nearlyinc-final` (one Newton-Raphson iteration of the
    three-field variational principle) and the condensed constraint is evaluated by
    Eq. :eq:`nearlyinc-constraint`.

    For a converged solution, the internal fields are given by :math:`\bar{J} = v/V`
    and :math:`p = U'(\bar{J})`. Hence, the assembled vector is the gradient of
    the total potential energy of internal forces of the mean dilatation technique,
    see Eq. :eq:`nearlyinc-mean-dilatation`, where the sum is taken over the cells.

    ..  math::
        :label: nearlyinc-mean-dilatation

        \Pi_{int}(\boldsymbol{u}) = \int_V \hat{\psi}(\boldsymbol{F})\ dV +
            \sum V\ U\left( \frac{v}{V} \right)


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
        >>> umat = fem.NeoHooke(mu=1)
        >>> solid = fem.SolidBodyNearlyIncompressible(umat, field, bulk=5000)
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

    References
    ----------
    ..  [1] J. Bonet, A. J. Gil, and R. D. Wood, "Nonlinear Solid Mechanics for Finite
        Element Analysis: Statics". Cambridge University Press, Jun. 05, 2016.
        doi: 10.1017/cbo9781316336144.

    ..  [2] O. C. Zienkiewicz, R. L. Taylor and J.Z. Zhu, "The Finite Element Method:
        its Basis and Fundamentals". Elsevier, 2013. doi: 10.1016/c2009-0-24909-9.

    ..  [3] G. A. Holzapfel, "Nonlinear Solid Mechanics. A Continuum Approach for
        Engineering". Wiley, 2000. isbn: 047182304X.

    ..  [4] J. A. Schönherr, P. Schneider, and C. Mittelstedt, "Robust hybrid/mixed
        finite elements for rubber-like materials under severe compression",
        Computational Mechanics, vol. 70, no. 1. Springer Science and Business Media
        LLC, pp. 101–122, Mar. 31, 2022. doi: 10.1007/s00466-022-02157-y.

    See Also
    --------
    felupe.StateNearlyIncompressible : A State with internal cell-wise constant fields
        for (nearly) incompressible solid bodies.
    """

    def __init__(
        self,
        umat,
        field,
        bulk=None,
        state=None,
        statevars=None,
        density=None,
        volumetric="volume-ratio",
        time_step=None,
    ):
        self.umat = umat
        self.field = field
        self.bulk = bulk
        self.density = density
        self.time_step = time_step

        # volumetric part of the strain energy density function U(J), given by a kind
        # (with the bulk modulus) or by an instance
        self._volumetric = volumetric

        if _volumetric_strain_energy(volumetric, bulk) is None:
            raise ValueError(
                f'volumetric="{volumetric}" requires the bulk modulus, e.g. bulk=5000.'
            )

        self._area_change = AreaChange()
        self._form = IntegralForm

        # volume of undeformed configuration
        if isinstance(self.field[0], FieldAxisymmetric):
            R = self.field[0].radius
            dA = self.field.region.dV
            dV = 2 * np.pi * R * dA
        else:
            dV = self.field.region.dV
        self.V = dV.sum(0)

        self.results = Results(stress=True, elasticity=True)

        if statevars is not None:
            self.results.statevars = statevars
        else:
            statevars_shape = (0,)
            if hasattr(umat, "x"):
                statevars_shape = umat.x[-1].shape
            self.results.statevars = np.zeros(
                (
                    *statevars_shape,
                    field.region.quadrature.npoints,
                    field.region.mesh.ncells,
                ),
                dtype=self.field[0].values.dtype,
            )

        if state is None:
            # init state of internal fields
            self.results.state = StateNearlyIncompressible(field)
        else:
            self.results.state = state

        self.results.kinematics = self._extract(self.field)

        if state is None:
            # the internal fields of the initial deformation, J = v / V and p = U'(J)
            self.results.state.p[:] = self.volumetric.dUdJ(self.results.state.J)

        self.assemble = Assemble(
            vector=self._vector, matrix=self._matrix, mass=self._mass
        )

        self.evaluate = Evaluate(
            gradient=self._gradient,
            hessian=self._hessian,
            cauchy_stress=self._cauchy_stress,
            kirchhoff_stress=self._kirchhoff_stress,
        )

    @property
    def volumetric(self):
        """The volumetric part of the strain energy density function, see
        :class:`~felupe.VolumetricStrainEnergy`. For a kind, it is created with the
        current bulk modulus.
        """
        return _volumetric_strain_energy(self._volumetric, self.bulk)

    def checkpoint(self):
        """Return a checkpoint of the nearly-incompressible solid body.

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

            umat = fem.NeoHooke(mu=1)
            solid = fem.SolidBodyNearlyIncompressible(umat=umat, field=field, bulk=5000)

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
        felupe.SolidBody.restore : Restore a checkpoint of a nearly-incompressible solid
            body inplace.
        """

        return {
            **self.field.checkpoint(),
            "results.state.u": self.results.state.u.copy(),
            "results.state.p": self.results.state.p.copy(),
            "results.state.J": self.results.state.J.copy(),
            "results.statevars": self.results.statevars.copy(),
        }

    def restore(self, checkpoint, restore_statevars=True, restore_state=True):
        r"""Restore a checkpoint inplace.

        Parameters
        ----------
        checkpoint : dict
            A dict with checkpoint arrays / objects.
        restore_statevars : bool, optional
            Flag to restore state variables. This is a power feature and must be used
            with caution! Default is True.
        restore_state : bool, optional
            Flag to restore the internal fields, i.e. the pressure :math:`p` and the
            volume ratio :math:`\bar{J}`, of the checkpoint. If False, the internal
            fields are re-initialized by the deformation of the restored field,
            :math:`\bar{J} = v / V` and :math:`p = U'(\bar{J})`. Default is True.

        Notes
        -----
        The deformation gradient is evaluated for the restored field before the
        results are re-evaluated. Hence, the internal fields are not updated by the
        deformation gradient of the last evaluation (e.g. of a failed Newton
        iteration).

        See Also
        --------
        felupe.SolidBodyNearlyIncompressible.checkpoint : Return a checkpoint of the
            nearly-incompressible solid body.
        """

        self.field.restore(checkpoint)

        # deformation gradient of the restored field. The internal fields must not be
        # updated w.r.t. the deformation gradient of the last evaluation.
        state = self.results.state
        self.results.kinematics = state.F = self.field.extract(
            out=self.results.kinematics
        )

        if restore_state:
            state.u[:] = checkpoint["results.state.u"]
            state.p[:] = checkpoint["results.state.p"]
            state.J[:] = checkpoint["results.state.J"]
        else:
            state.u[:] = self.field[0].values
            state.J[:] = state.volume() / self.V
            state.p[:] = self.volumetric.dUdJ(state.J)

        if restore_statevars:
            self.results.statevars[:] = checkpoint["results.statevars"]

        # results must be re-evaluated (without an update of the internal fields)
        self.evaluate.gradient()
        self.evaluate.hessian()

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

        See Also
        --------
        SolidBody.revolve : Return a revolved solid body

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
        new_solid = SolidBodyNearlyIncompressible(
            umat=self.umat,
            field=new_field,
            density=self.density,
            bulk=self.bulk,
            volumetric=self._volumetric,
            time_step=self.time_step,
        )

        # expand state variables along the trailing axes of the quadrature points and
        # the cells, i.e. the components are not repeated (no rotation is applied here)
        new_shape = np.array(new_solid.results.statevars.shape)
        old_shape = np.array(self.results.statevars.shape)

        reps = np.ones(len(new_shape), dtype=int)
        reps[-2:] = new_shape[-2:] // old_shape[-2:]

        new_solid.results.statevars[:] = np.tile(self.results.statevars, reps)

        # expand internal field variables (displacement)
        new_shape_internal = np.array(new_solid.results.state.p.shape)
        old_shape_internal = np.array(self.results.state.p.shape)

        # ratio of shape of new vs. old internal field variables
        reps_internal = new_shape_internal // old_shape_internal

        new_solid.results.state.u[:] = new_field[0].values
        new_solid.results.state.p[:] = np.tile(self.results.state.p, reps_internal)
        new_solid.results.state.J[:] = np.tile(self.results.state.J, reps_internal)

        return new_solid

    def _vector(
        self, field=None, parallel=False, items=None, args=(), kwargs=None, block=True
    ):
        if kwargs is None:
            kwargs = {}

        self.results.stress = self._gradient(
            field, parallel=parallel, args=args, kwargs=kwargs
        )

        form = self._form(
            fun=self.results.stress,
            v=self.field,
            dV=self.field.region.dV,
        )

        h = self.results.state.integrate_shape_function_gradient(
            parallel=parallel, out=self.results._force_values
        )
        v = self.results.state.volume()
        p = self.results.state.p
        J = self.results.state.J
        U = self.volumetric

        # condensed constraint (U'' r_p + r_J) / V, i.e. the linearization of U'(v/V)
        dUdJ = U.dUdJ(J) + U.d2UdJdJ(J) * (v / self.V - J)
        constraint = np.multiply(h, dUdJ - p, out=h)

        self.results.force_values = form.integrate(
            parallel=parallel, out=self.results.force_values
        )
        np.add(
            self.results.force_values[0], constraint, out=self.results.force_values[0]
        )

        self.results.force = form.assemble(
            values=self.results.force_values, block=block
        )

        return self.results.force

    def _matrix(
        self, field=None, parallel=False, items=None, args=(), kwargs=None, block=True
    ):
        if kwargs is None:
            kwargs = {}

        self.results.elasticity = self._hessian(
            field, parallel=parallel, args=args, kwargs=kwargs
        )

        form = self._form(
            fun=self.results.elasticity,
            v=self.field,
            u=self.field,
            dV=self.field.region.dV,
        )

        h = self.results.state.integrate_shape_function_gradient(
            parallel=parallel, out=self.results._force_values
        )
        H = dya(h, h, out=self.results._stiffness_values)
        bulk_H = np.multiply(H, self.volumetric.d2UdJdJ(self.results.state.J), out=H)
        constraint = np.divide(bulk_H, self.V, out=bulk_H)

        self.results.stiffness_values = form.integrate(
            parallel=parallel, out=self.results.stiffness_values
        )
        np.add(
            self.results.stiffness_values[0],
            constraint,
            out=self.results.stiffness_values[0],
        )

        self.results.stiffness = form.assemble(
            values=self.results.stiffness_values, block=block
        )

        return self.results.stiffness

    def _extract(self, field, parallel=False):
        u = field[0].values
        u0 = self.results.state.u
        h = self.results.state.integrate_shape_function_gradient(
            parallel=parallel, out=self.results._force_values
        )
        v = self.results.state.volume()

        du = (u - u0)[field.region.mesh.cells].transpose([1, 2, 0])

        self.field = field
        self.results.kinematics = self.results.state.F = self.field.extract(
            out=self.results.kinematics
        )

        # update the internal fields by one Newton-Rhapson iteration of the three-field
        # variational principle, i.e. by the linearizations of U'(J + dJ)
        state = self.results.state
        U = self.volumetric
        J_new = (ddot(du, h, mode=(2, 2)) + v) / self.V
        state.p[:] = U.dUdJ(state.J) + U.d2UdJdJ(state.J) * (J_new - state.J)
        state.J[:] = J_new
        state.u[:] = u

        return self.results.kinematics

    def _gradient(self, field=None, parallel=False, args=(), kwargs=None):
        r"""Evaluate the first Piola-Kirchhoff stress tensor, i.e. the gradient of the
        distortional part of the strain energy density function w.r.t. the deformation
        gradient and the contribution of the internal field of the pressure, see Eq.
        :eq:`nearlyinc-gradient`, and store it in the results. This method is called by
        ``evaluate.gradient()``.

        ..  math::
            :label: nearlyinc-gradient

            \boldsymbol{P} = \frac{\partial \hat{\psi}}{\partial \boldsymbol{F}} +
                p\ \frac{\partial J}{\partial \boldsymbol{F}}

        Parameters
        ----------
        field : FieldContainer or None, optional
            A field container which replaces the field container of the solid body. It
            also updates the internal fields of the pressure and of the volume ratio by
            one Newton-Raphson iteration. If None, the field container and the internal
            fields of the solid body are used (default is None).
        parallel : bool, optional
            A flag to update the internal fields in parallel (threaded) for a given
            field container (default is False).
        args : tuple, optional
            Optional positional arguments for the gradient of the material (default is
            an empty tuple).
        kwargs : dict or None, optional
            Optional keyword arguments for the gradient of the material (default is
            None).

        Returns
        -------
        list of ndarray
            A list with the first Piola-Kirchhoff stress tensor.

        Notes
        -----
        The updated state variables are stored as temporary state variables in the
        results, ``results._statevars``. They become the state variables
        ``results.statevars`` only for a valid solution, e.g. after a converged
        Newton-Raphson iteration.
        """
        if kwargs is None:
            kwargs = {}

        if field is not None:
            self.results.kinematics = self._extract(field, parallel=parallel)

        dJdF = self._area_change.function
        F = self.results.kinematics[0]
        statevars = self.results.statevars

        p = self.results.state.p

        # the time increment of a time-dependent material
        kwargs = self._with_time_increment(kwargs)

        if "out" in inspect.signature(self.umat.gradient).parameters:
            kwargs["out"] = self.results.gradient

        [self.results.gradient, self.results._statevars] = self.umat.gradient(
            [F, statevars], *args, **kwargs
        )
        self.results.stress = [
            np.add(self.results.gradient, p * dJdF([F])[0], out=self.results.gradient)
        ]

        return self.results.stress

    def _hessian(self, field=None, parallel=False, args=(), kwargs=None):
        r"""Evaluate the fourth-order elasticity tensor, i.e. the hessian of the
        distortional part of the strain energy density function w.r.t. the deformation
        gradient and the contribution of the internal field of the pressure, see Eq.
        :eq:`nearlyinc-hessian`, and store it in the results. This method is called by
        ``evaluate.hessian()``.

        ..  math::
            :label: nearlyinc-hessian

            \mathbb{A} = \frac{\partial^2 \hat{\psi}}{
                \partial \boldsymbol{F}\ \partial \boldsymbol{F}} +
                p\ \frac{\partial^2 J}{\partial \boldsymbol{F}\ \partial \boldsymbol{F}}

        Parameters
        ----------
        field : FieldContainer or None, optional
            A field container which replaces the field container of the solid body. It
            also updates the internal fields of the pressure and of the volume ratio by
            one Newton-Raphson iteration. If None, the field container and the internal
            fields of the solid body are used (default is None).
        parallel : bool, optional
            A flag to update the internal fields in parallel (threaded) for a given
            field container (default is False).
        args : tuple, optional
            Optional positional arguments for the hessian of the material (default is
            an empty tuple).
        kwargs : dict or None, optional
            Optional keyword arguments for the hessian of the material (default is
            None).

        Returns
        -------
        list of ndarray
            A list with the fourth-order elasticity tensor.
        """
        if kwargs is None:
            kwargs = {}

        if field is not None:
            self.results.kinematics = self._extract(field, parallel=parallel)

        d2JdF2 = self._area_change.gradient
        F = self.results.kinematics[0]
        statevars = self.results.statevars
        p = self.results.state.p

        # the time increment of a time-dependent material
        kwargs = self._with_time_increment(kwargs)

        if "out" in inspect.signature(self.umat.hessian).parameters:
            kwargs["out"] = self.results.hessian

        self.results.hessian = self.umat.hessian([F, statevars], *args, **kwargs)[0]
        self.results.elasticity = [
            np.add(self.results.hessian, p * d2JdF2([F])[0], out=self.results.hessian)
        ]

        return self.results.elasticity

    def _kirchhoff_stress(self, field=None):
        r"""Evaluate the gradient, see ``evaluate.gradient()``, and return the Kirchhoff
        stress tensor, see Eq. :eq:`nearlyinc-kirchhoff-stress`. This method is called
        by ``evaluate.kirchhoff_stress()``.

        ..  math::
            :label: nearlyinc-kirchhoff-stress

            \boldsymbol{\tau} = \boldsymbol{P}\ \boldsymbol{F}^T

        Parameters
        ----------
        field : FieldContainer or None, optional
            A field container which replaces the field container of the solid body. It
            also updates the internal fields of the pressure and of the volume ratio by
            one Newton-Raphson iteration. If None, the field container and the internal
            fields of the solid body are used (default is None).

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
        stress tensor, see Eq. :eq:`nearlyinc-cauchy-stress`. This method is called by
        ``evaluate.cauchy_stress()``.

        ..  math::
            :label: nearlyinc-cauchy-stress

            \boldsymbol{\sigma} = \frac{1}{J}\ \boldsymbol{P}\ \boldsymbol{F}^T

        For two-dimensional tensors, the volume ratio :math:`J` is not available and the
        Kirchhoff stress tensor is returned (with a warning).

        Parameters
        ----------
        field : FieldContainer or None, optional
            A field container which replaces the field container of the solid body. It
            also updates the internal fields of the pressure and of the volume ratio by
            one Newton-Raphson iteration. If None, the field container and the internal
            fields of the solid body are used (default is None).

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

        return mass_matrix(self.field, density, form=self._form)
