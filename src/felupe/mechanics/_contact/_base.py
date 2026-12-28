# SPDX-License-Identifier: GPL-3.0-or-later

from abc import ABC, abstractmethod
from collections import namedtuple

import numpy as np
from scipy.sparse import coo_matrix

from .._helpers import Assemble, Results, remove_points_without_cells
from .._rodrigues import _rotation
from ._rotation import (
    _assemble_matrix_rotation,
    _assemble_vector_rotation,
    _moment,
    _rotation_axes,
    _rotation_increment,
)

ContactMultipliers = namedtuple("ContactMultipliers", ["normal", "tangential"])

ContactTrial = namedtuple(
    "ContactTrial",
    [
        "contact",
        "force",
        "stiffness",
        "dx",
        "dx_ref",
        "active",
        "slip",
        "stiffness_consistent",
        "rotation",
    ],
)


class ContactResults(Results):
    """The results of a rigid contact. After a converged increment, the trial state
    variables are accepted and the contact is notified by a callback, e.g. to evaluate
    the stiffness-based multipliers of the converged increment.

    Parameters
    ----------
    converged : callable
        A function without arguments, which is called after the trial state variables
        are accepted.
    **kwargs : dict, optional
        Optional keyword arguments for :class:`~felupe.mechanics.Results`.
    """

    def __init__(self, converged, **kwargs):
        super().__init__(**kwargs)
        self._converged = converged

    def update_statevars(self):
        updated = self._statevars is not None
        super().update_statevars()

        if updated:
            self._converged()


def _assemble_vector(dof, dof_center, forces, size, dtype):
    "Assemble the forces (m, dim) of the points and the reaction of the center-point."

    rows = np.concatenate([dof.ravel(), dof_center.ravel()])
    data = np.concatenate([forces.ravel(), -forces.sum(axis=0)])
    cols = np.zeros_like(rows)

    return coo_matrix((data, (rows, cols)), shape=(size, 1), dtype=dtype).tocsr()


def _assemble_matrix(dof, dof_center, blocks, size, dtype):
    """Assemble the stiffness blocks (m, dim, dim) of the points, which are connected
    to the center-point."""

    m, dim, _ = blocks.shape
    center = np.broadcast_to(dof_center.ravel(), (m, dim))

    rows, cols, data = [], [], []
    for row, col, sign in [
        (dof, dof, 1),
        (dof, center, -1),
        (center, dof, -1),
        (center, center, 1),
    ]:
        rows.append(np.broadcast_to(row[:, :, None], blocks.shape).ravel())
        cols.append(np.broadcast_to(col[:, None, :], blocks.shape).ravel())
        data.append(sign * blocks.ravel())

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    data = np.concatenate(data)

    return coo_matrix((data, (rows, cols)), shape=(size, size), dtype=dtype).tocsr()


def _condensed_blocks(stiffness, field, dof, size=2**22):
    r"""Return the diagonal blocks (m, dim, dim) of the stiffness matrix of an item at
    the given degrees of freedom (m, dim) of its first field, which are subtracted by
    the static condensation of its other fields (e.g. the dual fields of mixed fields).

    Notes
    -----
    The stiffness matrix of an item with mixed fields is partitioned into the first
    field :math:`u` (the displacements) and the other fields :math:`d`. The static
    condensation of the other fields gives the stiffness of the displacements

    ..  math::

        \boldsymbol{K}_{uu} - \boldsymbol{K}_{ud} \boldsymbol{K}_{dd}^{-1}
        \boldsymbol{K}_{du}

    and this function returns the diagonal blocks of the second term. E.g. for
    :class:`~felupe.NearlyIncompressible`, the stiffness of the volumetric part of the
    strain energy density function is only included in the coupling with the dual
    fields, not in :math:`\boldsymbol{K}_{uu}`. The diagonal blocks are zero for an
    item with a single field, and they are not evaluated if :math:`\boldsymbol{K}_{dd}`
    is singular.

    Only the degrees of freedom :math:`c` of the other fields which are coupled with
    the given degrees of freedom are required, i.e. the block
    :math:`(\boldsymbol{K}_{dd}^{-1})_{cc}` of the inverse, e.g. of the cells on the
    contact surface of continuous dual fields. It is evaluated column by column by a
    sparse LU decomposition of :math:`\boldsymbol{K}_{dd}` in a nested dissection
    ordering (:func:`~felupe.solve.nested_dissection`), which reduces the fill-in of
    continuous dual fields. The columns are solved in chunks of at most ``size``
    values.
    """

    m, dim = dof.shape
    blocks = np.zeros((m, dim, dim))

    fieldsizes = getattr(field, "fieldsizes", None)

    if fieldsizes is None or len(fieldsizes) < 2 or m == 0:
        return blocks

    from scipy.sparse.linalg import splu

    from ...solve import nested_dissection

    stiffness = stiffness.tocsr()
    nu = fieldsizes[0]

    # the rows of the other fields without stiffness (e.g. points without cells or
    # explicitly stored zeros) are skipped
    Kdd = abs(stiffness[nu:, nu:]).tocsr()
    Kdd.eliminate_zeros()
    other = np.flatnonzero(np.diff(Kdd.indptr) > 0) + nu
    if len(other) == 0:
        return blocks

    # the other degrees of freedom in a nested dissection ordering
    other = other[nested_dissection(stiffness[other][:, other])]

    Kdd = stiffness[other][:, other].tocsc()
    Kud = stiffness[dof.ravel()][:, other].tocsc()
    Kdu = stiffness[other][:, dof.ravel()].tocsr()

    # the other degrees of freedom which are coupled with the given ones
    coupled = np.union1d(
        np.flatnonzero(np.diff(Kud.indptr) > 0),
        np.flatnonzero(np.diff(Kdu.indptr) > 0),
    )
    Kuc = Kud[:, coupled].tocsr()
    Kcu = Kdu[coupled].tocsr()

    try:
        lu = splu(Kdd, permc_spec="NATURAL")
    except RuntimeError:
        # a singular stiffness matrix of the other fields, e.g. without a volumetric
        # part (fully incompressible): no condensation
        return blocks

    # the diagonal blocks of Kuc (Kdd^-1)_cc Kcu, by chunks of the columns of the
    # inverse
    condensed = blocks.reshape(m, dim * dim)
    chunk = max(1, size // max(len(other), m * dim))

    for a in range(0, len(coupled), chunk):
        columns = coupled[a : a + chunk]
        unit = np.zeros((len(other), len(columns)))
        unit[columns, np.arange(len(columns))] = 1.0

        # the products of the rows of Kuc with the columns of the inverse
        products = Kuc @ lu.solve(unit)[coupled]
        rows = Kcu[a : a + chunk]

        for i in range(dim):
            for j in range(dim):
                # the products of the rows (i) and the columns (j) of the same points
                values = rows[:, j::dim].multiply(products[i::dim].T)
                condensed[:, i * dim + j] += np.asarray(values.sum(axis=0)).ravel()

    return blocks


class ContactRigidBase(ABC):
    r"""A base class for a node-to-surface contact, where the surface is given by a
    rigid body which is connected to a center-point.

    Parameters
    ----------
    field : FieldContainer
        A field container with the displacement field as first field.
    points : (n,) ndarray
        An array with indices of points to be connected to the center-point.
    centerpoint : int
        The index of the centerpoint.
    friction : float, optional
        Coulomb friction coefficient :math:`\mu`. Default is 0.0.
    multiplier : float, optional
        A scale factor for the multiplier to penalize the relative displacements between
        the center-point and the points in contact. Default is 1.0.
    multiplier_tangential : float or None, optional
        A scale factor for the multiplier to penalize the relative tangential
        displacements between the center-point and the points in contact. Default is
        0.1.
    items : list or None, optional
        A list of items to be considered for the evaluation of the mean stiffness-based
        multipliers. An item without a stiffness matrix is assembled with its own
        field. Default is None.
    multiplier_update : str, optional
        The update of the mean stiffness-based multipliers, either ``"once"`` (only on
        the first evaluation), ``"increment"`` (after each converged increment, for the
        next increment) or ``"iteration"``. Default is ``"once"``.
    symmetric : bool, optional
        A flag to return the symmetric part of the stiffness matrix. Default is False.
    elastic_slip : float or None, optional
        The allowable elastic slip of sticking points. Default is None.
    curvature : str or None, optional
        The gaps for the curvature term of the normal stiffness, either
        ``"converged"``, ``"trial"`` or None. Default is ``"converged"``.
    rotationpoint : int or None, optional
        The index of an additional point, whose degrees of freedom are the rotations
        (in rad) of the rigid surface about the center-point, see the notes below. Its
        coordinates are not used, i.e. it may be located at the center-point. If None,
        the rotations are locked. Default is None.

    Attributes
    ----------
    results : ContactResults
        The results of the last evaluation. With a rotation-point, these include the
        rotation matrix ``results.rotation`` with shape (3, 3) and the moment
        ``results.moment`` with shape (3,) of the contact forces, which act on the
        points, w.r.t. the center-point.

    Notes
    -----
    The geometry of the rigid surface is defined by the method ``_kinematics(dx)`` of a
    subclass. For given gap vectors :math:`\Delta \boldsymbol{x}` between the points and
    the center-point, it returns the gaps :math:`g`, the outward normal vectors
    :math:`\boldsymbol{n} = \partial g / \partial \Delta \boldsymbol{x}` and the
    derivatives of the normal vectors w.r.t. the gap vectors (the curvatures)
    :math:`\boldsymbol{H} = \partial \boldsymbol{n} / \partial \Delta \boldsymbol{x}`,
    or None for a flat surface. Without a rotation-point, the rigid surface does not
    rotate, i.e. only the translational degrees of freedom of the center-point are
    coupled.

    **Rotation of the rigid surface**

    With a rotation-point, the rigid surface rotates about the center-point. The
    rotation-vector :math:`\boldsymbol{\psi}` are the values of the displacement field at
    the rotation-point and the rotation matrix :math:`\boldsymbol{R}` is parametrized
    incrementally, based on the last converged increment, as described in the notes of
    :class:`~felupe.MultiPointConstraint`. For a rotation about a fixed axis, the values
    are the angles about this axis, also beyond :math:`2\pi`. For 2d-meshes, the first
    value is the angle of the rotation about the :math:`z`-axis and the second value is
    locked by the normal multiplier.

    The contact is evaluated in the reference frame of the rigid body, which rotates
    with the rigid surface, see Eq. :eq:`contact-rotation`. Hence, the method
    ``_kinematics(dx)`` of a subclass doesn't depend on the rotation and the reference
    (stick) gap vectors are attached to the rotating surface, e.g. for a rolling
    cylinder. The state variables ``results.statevars`` are the gap vectors and the
    reference gap vectors in the reference frame of the rigid body, the contact flags,
    the rotation-vector and the rotation matrix.

    ..  math::
        :label: contact-rotation

        \Delta \bar{\boldsymbol{x}} &= \boldsymbol{R}^T \Delta \boldsymbol{x}

        \boldsymbol{f} &= \boldsymbol{R}\
            \bar{\boldsymbol{f}}(\Delta \bar{\boldsymbol{x}}), \quad
        \boldsymbol{K} = \boldsymbol{R}\ \bar{\boldsymbol{K}}\ \boldsymbol{R}^T

    The moment of the contact forces, which act on the points, and the residuals of the
    rotation-point are given in Eq. :eq:`contact-moment`, with the tangent operator
    :math:`\boldsymbol{J}` of the exponential map, i.e. the residuals are
    work-conjugate to the rotation-vector.

    ..  math::
        :label: contact-moment

        \boldsymbol{m} = -\sum_a \Delta \boldsymbol{x}_a \times \boldsymbol{f}_a,
        \qquad \boldsymbol{r}_\psi = \boldsymbol{J}^T\ \boldsymbol{m}

    The derivatives of the contact forces w.r.t. a spin
    :math:`\delta \boldsymbol{\theta} = \boldsymbol{J}\ \delta \boldsymbol{\psi}` of
    the rigid surface are given by the stiffness blocks :math:`\boldsymbol{K}`, see Eq.
    :eq:`contact-rotation-stiffness`. For this coupling, the consistent curvature term
    is always used, independent of the parameter ``curvature``.

    ..  math::
        :label: contact-rotation-stiffness

        \delta \boldsymbol{f} = \delta \boldsymbol{\theta} \times \boldsymbol{f}
            - \boldsymbol{K} \left( \delta \boldsymbol{\theta} \times
            \Delta \boldsymbol{x} \right)

    ..  note::

        A free rotation without a resistance leads to a singular stiffness matrix, e.g.
        the rotation of a cylinder about its axis without contact or without friction.
        Prescribe the rotations by a :class:`~felupe.Boundary` until the contact is
        established and release them in a following :class:`~felupe.Step`. If the
        rotation-point is located at the center-point, both points must be selected by
        a mask.

    The base class provides the penalty-based normal contact, the Coulomb friction with
    the return mapping from the converged state, the stiffness-based multipliers, the
    checkpoints and the assembly of the sparse vector and matrix. With curvatures, the
    stiffness matrix includes the derivatives of the normal vectors, see
    :class:`~felupe.ContactRigidCylinder`. The parameters are explained in more detail
    in :class:`~felupe.ContactRigidPlane` and :class:`~felupe.ContactRigidCylinder`.

    A subclass, e.g. for a new shape of the rigid surface, only has to implement
    ``_kinematics(dx)``. The attributes, which are used by ``_kinematics(dx)``, have to
    be set before ``super().__init__()`` is called, because the initial contact state
    is evaluated there.

    Examples
    --------
    A custom contact with a rigid sphere (a rigid circle for 2d-meshes) is created by
    the gaps, the normal vectors and the curvatures of the sphere.

    >>> import numpy as np
    >>> import felupe as fem
    >>>
    >>> class ContactRigidSphere(fem.mechanics.ContactRigidBase):
    ...     "A node-to-surface contact with a rigid sphere."
    ...
    ...     def __init__(self, field, points, centerpoint, radius, **kwargs):
    ...         self.radius = radius  # required by _kinematics(), set it first
    ...         super().__init__(field, points, centerpoint, **kwargs)
    ...
    ...     def _kinematics(self, dx):
    ...         distance = np.linalg.norm(dx, axis=1)
    ...         normal = dx / distance.reshape(-1, 1)
    ...         nn = np.einsum("ai,aj->aij", normal, normal)
    ...         curvature = (np.eye(dx.shape[1]) - nn) / distance.reshape(-1, 1, 1)
    ...         return distance - self.radius, normal, curvature

    A block is indented by the rigid sphere. An additional center-point is added to the
    mesh, which is moved downwards.

    >>> mesh = fem.Cube(n=6)
    >>> mesh.add_points([0.5, 0.5, 1.5])
    >>> region = fem.RegionHexahedron(mesh)
    >>> displacement = fem.Field(region, dim=3)
    >>> field = fem.FieldContainer([displacement])
    >>> solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=5.0), field)
    >>>
    >>> contact = ContactRigidSphere(
    ...     field,
    ...     points=np.arange(mesh.npoints)[mesh.z == 1],
    ...     centerpoint=-1,
    ...     radius=0.5,
    ...     multiplier=10.0,
    ... )
    >>> boundaries = {
    ...     "fixed": fem.Boundary(displacement, fz=0),
    ...     "move": fem.Boundary(displacement, fz=1.5),
    ... }
    >>> move = fem.math.linsteps([0, -0.1], num=2, axis=2, axes=3)
    >>> step = fem.Step(
    ...     items=[solid, contact],
    ...     ramp={boundaries["move"]: move},
    ...     boundaries=boundaries,
    ... )
    >>> job = fem.Job(steps=[step]).evaluate(verbose=0)

    Some points of the top face are in contact with the sphere.

    >>> print(np.any(contact.results.statevars["active"]))
    True

    See Also
    --------
    felupe.ContactRigidPlane : A node-to-surface contact with a rigid plane.
    felupe.ContactRigidCylinder : A node-to-surface contact with a rigid cylinder.
    """

    def __init__(
        self,
        field,
        points,
        centerpoint,
        friction=0.0,
        multiplier=1.0,
        multiplier_tangential=0.1,
        items=None,
        multiplier_update="once",
        symmetric=False,
        elastic_slip=None,
        curvature="converged",
        rotationpoint=None,
    ):
        self.field = field
        self.mesh = field.region.mesh
        self.points = np.array(points)
        self.centerpoint = centerpoint

        if len(self.points) == 0:
            self.points = self.points.astype(int)

        if self.points.dtype == bool:
            self.points = np.where(self.points)[0]

        if self.centerpoint < 0:
            self.centerpoint = self.mesh.npoints + self.centerpoint

        remove_points_without_cells(self.field, self.centerpoint)

        self.rotationpoint = rotationpoint

        if self.rotationpoint is not None:
            if self.mesh.dim not in [2, 3]:
                raise ValueError("A rotation-point requires a 2d- or a 3d-mesh.")

            if self.rotationpoint < 0:
                self.rotationpoint = self.mesh.npoints + self.rotationpoint

            if self.rotationpoint in [self.centerpoint, *self.points]:
                raise ValueError(
                    "The rotation-point must differ from the center-point and the "
                    "points."
                )

            remove_points_without_cells(self.field, self.rotationpoint)

        self.friction = friction
        self.items = items

        updates = ["increment", "iteration", "once"]
        if multiplier_update not in updates:
            raise ValueError(f"The multiplier update must be one of {updates}.")

        self.multiplier = multiplier
        self.multiplier_tangential = multiplier_tangential
        self.multiplier_update = multiplier_update
        self.multipliers = None
        self.symmetric = symmetric

        if elastic_slip is not None and not elastic_slip > 0:
            raise ValueError("The elastic slip must be positive.")

        self.elastic_slip = elastic_slip

        curvatures = ["converged", "trial", None]
        if curvature not in curvatures:
            raise ValueError(f"The curvature must be one of {curvatures}.")

        self.curvature = curvature

        self.assemble = Assemble(vector=self._vector, matrix=self._matrix)
        self.results = ContactResults(
            converged=self._converged, stress=False, elasticity=False
        )

        # differences of undeformed coordinates between points in potential contact
        # and center-point (initial gap vectors)
        self.dX = self.mesh.points[self.points] - self.mesh.points[self.centerpoint]

        # initial state variables: gap vectors, reference (stick) gap vectors and
        # contact flags of the last converged increment
        dx = self._gap_vectors()
        statevars = {}

        if self.rotationpoint is not None:
            # initial rotation-vector and rotation matrix
            vector = self._rotation_vector()
            matrix = _rotation(vector, derivatives=False)
            statevars = {"rotation_vector": vector, "rotation": matrix}

            self.results.rotation = matrix
            self.results.moment = np.zeros(3)
            dx = self._rotate(dx, matrix.T)

        active = self._kinematics(dx)[0] < 0.0

        self.results.statevars = {
            "dx": dx,
            "dx_ref": dx.copy(),
            "active": active,
            **statevars,
        }
        self.results._statevars = None

        # trial results of the last evaluation
        self.results.dx_ref = dx.copy()
        self.results.active = active.copy()
        self.results.slip = np.zeros(len(self.points), dtype=bool)

    @abstractmethod
    def _kinematics(self, dx):
        r"""Return the gaps, the outward normal vectors and their derivatives w.r.t.
        the gap vectors (or None for constant normal vectors).

        This method has to be implemented by a subclass, it defines the geometry of the
        rigid surface.

        Parameters
        ----------
        dx : (n, dim) ndarray
            The gap vectors :math:`\Delta \boldsymbol{x}` between the points and the
            center-point in the current configuration. With a rotation-point, these are
            given in the reference frame of the rigid body.

        Returns
        -------
        gap : (n,) ndarray
            The signed distances :math:`g` of the points to the rigid surface. A
            negative gap is a penetration, i.e. the point is in contact.
        normal : (n, dim) ndarray
            The outward unit normal vectors of the rigid surface,
            :math:`\boldsymbol{n} = \partial g / \partial \Delta \boldsymbol{x}`.
        curvature : (n, dim, dim) ndarray or None
            The (symmetric) derivatives of the normal vectors w.r.t. the gap vectors,
            :math:`\boldsymbol{H} = \partial \boldsymbol{n} / \partial \Delta
            \boldsymbol{x}`, or None if the normal vectors are constant (a flat
            surface).
        """

    def _gap_vectors(self):
        "Return the gap vectors between the points and the center-point."

        u = self.field[0].values

        return (self.dX + (u[self.points] - u[self.centerpoint])).astype(
            u.dtype, copy=False
        )

    def _rotation_vector(self):
        "Return the rotation-vector (three components) of the rotation-point."

        values = self.field[0].values[self.rotationpoint].astype(float)

        return values @ _rotation_axes(self.mesh.dim)

    def _current_rotation(self):
        """Return the rotation of the rigid body for the values of the rotation-point
        or None without a rotation-point."""

        if self.rotationpoint is None:
            return None

        statevars = self.results.statevars

        return _rotation_increment(
            self._rotation_vector(), statevars["rotation_vector"], statevars["rotation"]
        )

    def _rotate(self, vectors, rotation):
        "Rotate vectors (n, dim) by a rotation matrix (3, 3)."

        dim = self.mesh.dim

        return (vectors @ rotation[:dim, :dim].T).astype(vectors.dtype, copy=False)

    def _plot_state(self, deformed=True):
        """Return the points of the mesh and the rotation matrix of the rigid body for
        a plot. The values of the rotation-point are not displacements."""

        x = self.mesh.points
        rotation = np.eye(3)

        if deformed:
            x = x + self.field[0].values

            if self.rotationpoint is not None:
                x[self.rotationpoint] = self.mesh.points[self.rotationpoint]
                rotation = self._current_rotation().matrix

        return x, rotation

    def checkpoint(self):
        """Return a checkpoint of the state of the contact.

        Returns
        -------
        dict
            A dict with copies of the state variables of the last converged increment
            (the gap vectors, the reference gap vectors of the tangential (frictional)
            contact, the mask of active contact points and, with a rotation-point, the
            rotation-vector and the rotation matrix) and the multipliers (with
            ``multiplier_update="increment"``, the multipliers of the next increment,
            evaluated after the last converged increment).

        Notes
        -----
        The state variables are only updated after a converged increment. The field is
        not included in the checkpoint, see e.g.
        :meth:`SolidBody.checkpoint() <felupe.SolidBody.checkpoint>`.

        See Also
        --------
        felupe.CutbackPlugin : A cutback of the increment of failed substeps.
        """

        statevars = {k: v.copy() for k, v in self.results.statevars.items()}

        return {"results.statevars": statevars, "multipliers": self.multipliers}

    def restore(self, checkpoint):
        """Restore a checkpoint of the state of the contact inplace.

        Parameters
        ----------
        checkpoint : dict
            A dict with checkpoint arrays.
        """

        statevars = {k: v.copy() for k, v in checkpoint["results.statevars"].items()}

        self.results.statevars = statevars
        self.results._statevars = None

        self.results.dx_ref = statevars["dx_ref"].copy()
        self.results.active = statevars["active"].copy()
        self.results.slip = np.zeros(len(self.points), dtype=bool)

        if self.rotationpoint is not None:
            self.results.rotation = statevars["rotation"].copy()

        # the multipliers of the converged increment
        self.multipliers = checkpoint["multipliers"]

        # reset force and stiffness
        self.results.force = None
        self.results.stiffness = None

    def contact_multipliers(self):
        """Return the normal and tangential multipliers.

        Returns
        -------
        ContactMultipliers
            The normal and the tangential multipliers. If items are given, the scale
            factors are multiplied by the mean normal and the mean tangential stiffness
            of the diagonal blocks of the stiffness matrices of the items, evaluated at
            all points in potential contact.
        """

        base_multiplier = 1.0
        base_multiplier_tangential = 1.0

        npoints = len(self.points)

        if self.items is not None and npoints > 0:
            dim = self.mesh.dim
            dof = self.field[0].indices.dof[self.points]

            shape = (npoints, dim, dim)
            rows = np.broadcast_to(dof[:, :, None], shape).ravel()
            cols = np.broadcast_to(dof[:, None, :], shape).ravel()

            blocks = np.zeros(shape)

            for item in self.items:
                if item.results.stiffness is None:
                    # assemble the item with its own field
                    _ = item.assemble.matrix()

                stiffness = item.results.stiffness
                values = stiffness[rows, cols]
                blocks += np.asarray(values).reshape(shape)
                blocks -= _condensed_blocks(stiffness, item.field, dof)

            # normal and tangential parts of the diagonal blocks
            dx = self._gap_vectors()
            rotation = self._current_rotation()

            if rotation is None:
                normal = self._kinematics(dx)[1]
            else:
                normal = self._kinematics(self._rotate(dx, rotation.matrix.T))[1]
                normal = self._rotate(normal, rotation.matrix)

            stiffness_normal = np.einsum("aij,ai,aj->", blocks, normal, normal)
            stiffness_tangential = np.einsum("aii->", blocks) - stiffness_normal

            base_multiplier = stiffness_normal / npoints
            base_multiplier_tangential = stiffness_tangential / (
                npoints * max(dim - 1, 1)
            )

        return ContactMultipliers(
            self.multiplier * base_multiplier,
            self.multiplier_tangential * base_multiplier_tangential,
        )

    def _update_multipliers(self):
        """Return the multipliers of an evaluation. They are evaluated on the first
        evaluation and, with ``multiplier_update="iteration"``, on each evaluation."""

        if self.multipliers is None or self.multiplier_update == "iteration":
            self.multipliers = self.contact_multipliers()

        return self.multipliers

    def _converged(self):
        """Evaluate the multipliers of a converged increment, with
        ``multiplier_update="increment"``. This is called by
        ``results.update_statevars()``, i.e. the multipliers are evaluated with the
        stiffness matrices, which the items have at the end of the increment. They are
        stored in the state of the contact, i.e. the next increment (and a copy or a
        :meth:`checkpoint` of the contact) doesn't need the stiffness matrices of the
        items."""

        if self.multiplier_update == "increment" and self.items is not None:
            self.multipliers = self.contact_multipliers()

    @staticmethod
    def _tangential(w, n, projection, curvature):
        """Return the projections of vectors to the tangent planes and their
        derivatives w.r.t. the gap vectors (the vectors depend on the gap vectors
        with an identity derivative)."""

        e = np.einsum("aij,aj->ai", projection, w)
        E = projection.copy()

        if curvature is not None:
            nw = np.einsum("ai,ai->a", n, w)
            Hw = np.einsum("aij,aj->ai", curvature, w)
            E -= nw.reshape(-1, 1, 1) * curvature + np.einsum("ai,aj->aij", n, Hw)

        return e, E

    def _evaluate(self, field=None):
        """Evaluate the contact forces and the stiffness blocks of the points in
        contact for the trial state, based on the converged state variables."""

        if field is not None:
            self.field = field

        dim = self.mesh.dim
        statevars = self.results.statevars

        dx = self._gap_vectors()
        dtype = dx.dtype
        rotation = self._current_rotation()

        if rotation is not None:
            # evaluate the contact in the reference frame of the rigid body
            dx = self._rotate(dx, rotation.matrix.T)

        gap, normal, curvature = self._kinematics(dx)
        active = gap < 0.0
        contact = np.where(active)[0]
        m = len(contact)

        # trial reference gap vectors and sliding flags
        dx_ref = dx.copy()
        slip = np.zeros(len(self.points), dtype=bool)

        force = np.zeros((m, dim), dtype=dtype)
        stiffness = np.zeros((m, dim, dim), dtype=dtype)

        # missing part of the curvature term for a consistent stiffness
        missing = np.zeros((m, dim, dim), dtype=dtype)

        # multipliers (constant within an increment, except for "iteration")
        multipliers = self._update_multipliers()
        lambda_n = multipliers.normal
        lambda_t = multipliers.tangential

        if m > 0:
            g = gap[contact]
            n = normal[contact]
            H = None if curvature is None else curvature[contact]
            nn = np.einsum("ai,aj->aij", n, n)

            # normal contribution
            force += lambda_n * g.reshape(-1, 1) * n
            stiffness += lambda_n * nn

            if H is not None:
                missing += lambda_n * g.reshape(-1, 1, 1) * H

            if H is not None and self.curvature is not None:
                # curvature term of the normal stiffness, evaluated with the gaps of
                # the trial state (consistent) or with the gaps of the last converged
                # increment (zero for points which come into contact)
                g_curvature = g

                if self.curvature == "converged":
                    g_n = self._kinematics(statevars["dx"][contact])[0]
                    g_curvature = np.where(
                        statevars["active"][contact], np.minimum(g_n, 0.0), 0.0
                    )

                stiffness += lambda_n * g_curvature.reshape(-1, 1, 1) * H
                missing -= lambda_n * g_curvature.reshape(-1, 1, 1) * H

            if self.friction > 0.0:
                dx_c = dx[contact]
                P_t = np.eye(dim) - nn

                # trial elastic slip and its derivative w.r.t. the gap vector
                e, E = self._tangential(dx_c - statevars["dx_ref"][contact], n, P_t, H)

                # points which come into contact within the increment: the reference
                # is the interpolated point of first contact (zero gap)
                new = ~statevars["active"][contact]

                if np.any(new):
                    dx_n = statevars["dx"][contact][new]
                    g_n = self._kinematics(dx_n)[0]
                    g_new = g[new]

                    delta, D = self._tangential(
                        dx_c[new] - dx_n,
                        n[new],
                        P_t[new],
                        None if H is None else H[new],
                    )

                    s = np.ones_like(g_new)
                    ds = np.zeros_like(g_new)

                    first = g_n > 0.0
                    s[first] = -g_new[first] / (g_n[first] - g_new[first])
                    ds[first] = -g_n[first] / (g_n[first] - g_new[first]) ** 2

                    e[new] = s.reshape(-1, 1) * delta
                    E[new] = s.reshape(-1, 1, 1) * D + ds.reshape(-1, 1, 1) * np.einsum(
                        "ai,aj->aij", delta, n[new]
                    )

                force_n_abs = -lambda_n * g
                force_t_limit = self.friction * force_n_abs

                # tangential multipliers: constant or proportional to the normal force
                if self.elastic_slip is None:
                    lambda_t_points = np.full(m, lambda_t, dtype=dtype)
                else:
                    mu = self.friction if np.isfinite(self.friction) else 1.0
                    lambda_t_points = mu * force_n_abs / self.elastic_slip

                force_t_trial = lambda_t_points.reshape(-1, 1) * e
                force_t_norm = np.linalg.norm(force_t_trial, axis=1)

                # points with friction: sticking or sliding
                stick = np.ones(m, dtype=bool)
                if np.isfinite(self.friction):
                    tol = np.sqrt(np.finfo(float).eps) * np.maximum(force_t_limit, 1.0)
                    stick = force_t_norm <= (force_t_limit + tol)

                slide = (~stick) & (force_t_norm > 0.0)

                force_t = force_t_trial
                stiffness_t = lambda_t_points.reshape(-1, 1, 1) * E

                # elastic slip of the (trial) reference gap vectors
                e_ref = e

                if self.elastic_slip is not None:
                    # derivative of the tangential multipliers w.r.t. the gap vector
                    stiffness_t -= (mu * lambda_n / self.elastic_slip) * np.einsum(
                        "ai,aj->aij", e, n
                    )

                if np.any(slide):
                    t_hat = force_t_trial[slide] / force_t_norm[slide].reshape(-1, 1)
                    e_norm = np.linalg.norm(e[slide], axis=1)

                    force_t = force_t_trial.copy()
                    force_t[slide] = force_t_limit[slide].reshape(-1, 1) * t_hat

                    # return mapping of the elastic slip
                    e_ref = e.copy()
                    e_ref[slide] *= (
                        force_t_limit[slide] / force_t_norm[slide]
                    ).reshape(-1, 1)

                    # consistent stiffness of the return mapping
                    projection_slip = (
                        np.eye(dim) - np.einsum("ai,aj->aij", t_hat, t_hat)
                    ) / e_norm.reshape(-1, 1, 1)

                    stiffness_t[slide] = self.friction * (
                        force_n_abs[slide].reshape(-1, 1, 1)
                        * projection_slip
                        @ E[slide]
                        - lambda_n * np.einsum("ai,aj->aij", t_hat, n[slide])
                    )

                force += force_t
                stiffness += stiffness_t

                slip[contact] = slide

                # updated (trial) reference gap vectors
                dx_ref[contact] = dx_c - e_ref

        stiffness_consistent = stiffness + missing

        if self.symmetric:
            stiffness = (stiffness + stiffness.transpose(0, 2, 1)) / 2

        # trial state variables, these are taken after a converged increment
        self.results._statevars = {"dx": dx, "dx_ref": dx_ref, "active": active}

        if rotation is not None:
            self.results._statevars["rotation_vector"] = rotation.vector
            self.results._statevars["rotation"] = rotation.matrix
            self.results.rotation = rotation.matrix

            # rotate the forces and the stiffness blocks of the rigid body
            R = rotation.matrix[:dim, :dim].astype(dtype)
            force = force @ R.T
            stiffness = R @ stiffness @ R.T
            stiffness_consistent = R @ stiffness_consistent @ R.T

        self.results.dx_ref = dx_ref
        self.results.active = active
        self.results.slip = slip

        return ContactTrial(
            contact=contact,
            force=force,
            stiffness=stiffness,
            dx=dx,
            dx_ref=dx_ref,
            active=active,
            slip=slip,
            stiffness_consistent=stiffness_consistent,
            rotation=rotation,
        )

    def _vector(self, field=None, parallel=False):

        trial = self._evaluate(field)
        dof = self.field[0].indices.dof

        self.results.force = _assemble_vector(
            dof=dof[self.points[trial.contact]],
            dof_center=dof[self.centerpoint],
            forces=trial.force,
            size=self.mesh.npoints * self.mesh.dim,
            dtype=trial.dx.dtype,
        )

        if trial.rotation is not None:
            dx = self._gap_vectors()[trial.contact]
            self.results.moment = _moment(dx, trial.force)
            self.results.force += _assemble_vector_rotation(
                dof=dof[self.rotationpoint],
                moment=self.results.moment,
                rotation=trial.rotation,
                values=self.field[0].values[self.rotationpoint],
                multiplier=self.multipliers.normal,
                size=self.mesh.npoints * self.mesh.dim,
                dtype=trial.dx.dtype,
            )

        return self.results.force

    def _matrix(self, field=None, parallel=False):

        trial = self._evaluate(field)
        dof = self.field[0].indices.dof

        self.results.stiffness = _assemble_matrix(
            dof=dof[self.points[trial.contact]],
            dof_center=dof[self.centerpoint],
            blocks=trial.stiffness,
            size=self.mesh.npoints * self.mesh.dim,
            dtype=trial.dx.dtype,
        )

        if trial.rotation is not None:
            stiffness = _assemble_matrix_rotation(
                dof=dof[self.points[trial.contact]],
                dof_center=dof[self.centerpoint],
                dof_rotation=dof[self.rotationpoint],
                dx=self._gap_vectors()[trial.contact],
                forces=trial.force,
                blocks=trial.stiffness_consistent,
                rotation=trial.rotation,
                multiplier=self.multipliers.normal,
                size=self.mesh.npoints * self.mesh.dim,
                dtype=trial.dx.dtype,
            )

            if self.symmetric:
                stiffness = (stiffness + stiffness.T) / 2

            self.results.stiffness += stiffness

        return self.results.stiffness
