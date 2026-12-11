# SPDX-License-Identifier: GPL-3.0-or-later

from copy import deepcopy

import numpy as np

from ..math import rotate_points
from ..mesh import MeshContainer
from ..mesh._discrete_geometry import DiscreteGeometry
from ..region import (
    Region,
    RegionBiQuadraticQuad,
    RegionHexahedron,
    RegionQuad,
    RegionTriQuadraticHexahedron,
    RegionVertex,
)
from ..view import ViewField
from ..view._backends import take_screenshot
from ._evaluate import EvaluateFieldContainer
from ._indices import Indices
from ._merge import merge

# objects which are shared by a checkpoint of a field container (they are not modified
# during the evaluation of a job)
SHARED_BY_CHECKPOINT = (Region, DiscreteGeometry, MeshContainer, Indices)


def shared_geometry_memo(*objects):
    """Return a memo for :func:`copy.deepcopy`, which shares the regions, meshes, mesh
    containers and indices of the given objects (e.g. field containers).

    Parameters
    ----------
    *objects : object
        The objects, e.g. field containers, which are searched for regions, meshes, mesh
        containers and indices.

    Returns
    -------
    dict
        A memo for :func:`copy.deepcopy`, where the shared objects are mapped to
        themselves.

    Notes
    -----
    The attributes of FElupe objects (e.g. field containers, fields and their helpers)
    as well as lists, tuples and dicts are searched recursively. Shared objects are not
    searched. Other objects, e.g. user-defined attributes of other packages, are not
    searched and they are copied by :func:`copy.deepcopy` as usual.
    """

    memo = {}
    visited = set()
    stack = list(objects)

    while stack:
        obj = stack.pop()

        if id(obj) in visited:
            continue

        visited.add(id(obj))

        if isinstance(obj, SHARED_BY_CHECKPOINT):
            memo[id(obj)] = obj

        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)

        elif isinstance(obj, dict):
            stack.extend(obj.values())

        elif (
            not isinstance(obj, type)
            and type(obj).__module__.startswith("felupe")
            and hasattr(obj, "__dict__")
        ):
            stack.extend(vars(obj).values())

    return memo


class FieldContainer:
    """A container for fields which holds a list or a tuple of :class:`Field`
    instances.

    Parameters
    ----------
    fields : list or tuple of :class:`~felupe.Field`, :class:``~felupe.FieldAxisymmetric`, :class:``~felupe.FieldPlaneStrain` or :class:`~felupe.FieldContainer`
        List with fields. The region is linked to the first field.
    take : list of int, optional
        Take custom fields by field indices, used for
        :meth:`~felupe.FieldContainer.extract`. If None, the fields are used in their
        original list item order. Default is None.
    **kwargs : dict, optional
        Extra class attributes for the field container.

    Attributes
    ----------
    evaluate : field.EvaluateFieldContainer
        Methods to evaluate the deformation gradient and strain measures, see
        :class:`~felupe.field.EvaluateFieldContainer` for details on the provided
        methods.
    slots : list of int or None
        The indices of the fields of a top-level field container, which belong to the
        fields of this field container, e.g. set by :func:`~felupe.field.merge`. If
        None, the fields belong to the first fields of the top-level field container
        (in the same order). Default is None.

    Examples
    --------
    ..  pyvista-plot::
        :context:

        >>> import felupe as fem
        >>>
        >>> mesh = fem.Cube(n=3)
        >>> region = fem.RegionHexahedron(mesh)
        >>> region_dual = fem.RegionConstantHexahedron(mesh.dual(points_per_cell=1))
        >>> displacement = fem.Field(region, dim=3)
        >>> pressure = fem.Field(region_dual)
        >>> field = fem.FieldContainer([displacement, pressure])
        >>> field
        <felupe FieldContainer object>
          Number of fields: 2
          Dimension of fields:
            Field: 3
            Field: 1

    A new :class:`~felupe.FieldContainer` is also created by one of the logical-and
    combinations of a :class:`~felupe.Field`, :class:`~felupe.FieldAxisymmetric`,
    :class:`~felupe.FieldPlaneStrain` or :class:`~felupe.FieldContainer`.

    ..  pyvista-plot::
        :context:

        >>> displacement & pressure
        <felupe FieldContainer object>
          Number of fields: 2
          Dimension of fields:
            Field: 3
            Field: 1

        >>> volume_ratio = fem.Field(region_dual)
        >>> field & volume_ratio  # displacement & pressure & volume_ratio
        <felupe FieldContainer object>
          Number of fields: 3
          Dimension of fields:
            Field: 3
            Field: 1
            Field: 1

    See Also
    --------
    felupe.Field : Field on points of a :class:`~felupe.Region` with dimension ``dim``
        and initial point ``values``.
    felupe.FieldAxisymmetric : An axisymmetric :class:`~felupe.Field` on points of a
        two dimensional :class:`~felupe.Region` with dimension ``dim`` (default is 2)
        and initial point ``values`` (default is 0).
    felupe.FieldPlaneStrain : A plane strain :class:`~felupe.Field` on points of a
        two dimensional :class:`~felupe.Region` with dimension ``dim`` (default is 2)
        and initial point ``values`` (default is 0).

    """

    def __init__(self, fields, take=None, **kwargs):

        self.evaluate = EvaluateFieldContainer(self)
        self.is_container = True
        self.take = take
        self.slots = None

        # set optional user-defined attributes
        for key, value in kwargs.items():
            setattr(self, key, value)

        self.reload(fields)

    def __repr__(self):
        header = "<felupe FieldContainer object>"
        size = f"  Number of fields: {len(self.fields)}"
        fields_header = "  Dimension of fields:"
        fields = [
            f"    {type(field).__name__}: {field.dim}"
            for a, field in enumerate(self.fields)
        ]

        return "\n".join([header, size, fields_header, *fields])

    def reload(self, fields=None):
        """Reload the Field Container with new fields.

        Parameters
        ----------
        fields : list
            List of fields.

        """
        if fields is not None:
            self._list_of_fields_and_field_containers = fields

            # create list of fields (unpack field containers)
            self.fields = []

            for field in fields:
                if isinstance(field, FieldContainer):
                    self.fields.extend(field.fields)
                else:
                    self.fields.append(field)

        self.region = self.fields[0].region

        # get sizes of fields and calculate offsets
        self.fieldsizes = [f.indices.dof.size for f in self.fields]
        self.offsets = np.cumsum(self.fieldsizes)[:-1]

    def extracted_fields(self):
        """Return the list of fields, optionally taken by field indices.

        Returns
        -------
        list of Field
            The list of fields of the field container. If the field container was
            created with the ``take``-argument, only the fields selected by the
            indices of ``take`` are returned, in the order given by ``take``.

        See Also
        --------
        felupe.FieldContainer.extract : Generalized extraction method which evaluates
            either the gradient or the field values.
        """
        if self.take is None:
            return self.fields
        return [self.fields[i] for i in self.take]

    def extract(
        self, grad=True, sym=False, add_identity=True, dtype=None, out=None, order="C"
    ):
        r"""Generalized extraction method which evaluates either the gradient or the
        field values at the integration points of all cells in the region. Optionally,
        the symmetric part of the gradient is evaluated and/or the identity matrix is
        added to the gradient.

        Parameters
        ----------
        grad : bool or list of bool, optional
            Flag(s) for gradient evaluation(s). A boolean value is applied on the first
            field only and all other fields are extracted with ``grad=False``. To
            enable or disable gradients per-field, use a list of boolean values instead
            (default is True).
        sym : bool, optional
            Flag for symmetric part if the gradient is evaluated (default is False).
        add_identity : bool or list of bool, optional
            Flag(s) for the addition of the identity matrix if the gradient is
            evaluated. A boolean value is applied on the first gradient only and all
            other gradients are extracted with ``add_identity=False``. To
            enable or disable the addition of the identity matrix on gradients
            per-field, use a list of boolean values instead (default is True).
        dtype : data-type or None, optional
            If provided, forces the calculation to use the data type specified. Default
            is None.
        out : None or ndarray, optional
            A location into which the result is stored. If provided, it must have a
            shape that the inputs broadcast to. If not provided or None, a freshly-
            allocated array is returned (default is None).
        order : str or list of str, optional
            Controls the memory layout of the outputs. 'C' means it should be C
            contiguous. 'F' means it should be Fortran contiguous, 'A' means it should
            be 'F' if the inputs are all 'F', 'C' otherwise. 'K' means it should be as
            close to the layout as the inputs as is possible, including arbitrarily
            permuted axes. Default is 'C'.

        Returns
        -------
        tuple of ndarray
            (Symmetric) gradient or interpolated field values evaluated at
            the integration points of each cell in the region.

        Notes
        -----
        If the gradient is not requested, the interpolation method returns the field
        values evaluated at the numeric integration  points ``q`` for each cell ``c`` in
        the region (so-called *trailing axes*).

        ..  math::

            u_{i(qc)} = \hat{u}_{ai}\ h_{a(qc)}

        On the other hand, the gradient method returns the gradient of the field values
        w.r.t. the undeformed mesh point coordinates, evaluated at the integration
        points of all cells in the region.

        ..  math::

            \left( \frac{\partial u_i}{\partial X_J} \right)_{(qc)} =
                \hat{u}_{ai} \left( \frac{\partial h_a}{\partial X_J} \right)_{(qc)}

        See Also
        --------
        felupe.Field.interpolate : Interpolate field values located at mesh-points to
            the quadrature points in the region.
        felupe.Field.grad : Gradient as partial derivative of field values w.r.t.
            undeformed coordinates.

        """
        fields = self.extracted_fields()

        if isinstance(grad, bool):
            grad = (grad,)

        if isinstance(add_identity, bool):
            add_identity = (add_identity,)

        if isinstance(order, str):
            order = (order,)

        if out is None:
            out = [None] * len(fields)

        grads = np.pad(grad, (0, len(fields) - 1))
        add_identities = np.pad(add_identity, (0, len(fields) - 1))
        orders = order * len(fields)

        return tuple(
            f.extract(g, sym, add_identity=ai, dtype=dtype, out=res, order=od)
            for g, ai, f, res, od in zip(grads, add_identities, fields, out, orders)
        )

    def values(self):
        "Return the field values."
        return tuple(f.values for f in self.fields)

    def copy(self):
        "Return a copy of the field."
        return deepcopy(self)

    def link(self, other_field=None):
        """Link value array of other field.

        Parameters
        ----------
        other_field : FieldContainer or None, optional
            The other field container (default is None). If None, all fields are
            linked to the first field. If the field container has ``slots`` and the
            other field container has no ``slots`` (e.g. a top-level field container),
            the fields are linked to the fields of the other field container, given by
            the ``slots``. Otherwise, the fields are linked 1-to-1 by their position.
        """
        if other_field is None:
            for u in self.fields[1:]:  # link n-to-1 (all-to-first)
                u.values = self.fields[0].values
        elif self.slots is not None and getattr(other_field, "slots", None) is None:
            # link to the fields of a top-level field container
            for field, slot in zip(self.fields, self.slots):
                field.values = other_field.fields[slot].values
        else:
            for field, newfield in zip(self.fields, other_field.fields):  # link 1-to-1
                field.values = newfield.values

    def checkpoint(self):
        """Return a checkpoint of the field container.

        Returns
        -------
        dict
            A dict with a copy of the field container ``"field"`` and, if available, a
            copy of the top-level field container ``"field.x0"``.

        Notes
        -----
        The field containers, their fields and the values of the fields are copied.
        The regions, meshes, mesh containers and indices of the fields are not copied,
        i.e. they are shared with the field container. These are not modified during
        the evaluation of a job. Changes of the region or the mesh after a checkpoint
        is created (e.g. by :func:`~felupe.field.merge`) are also visible in the copied
        field container of the checkpoint, but they do not affect
        :meth:`~felupe.FieldContainer.restore`, which only restores the values of the
        fields. The copied field container of the checkpoint holds the copied
        top-level field container ``"field.x0"`` as attribute ``x0``.

        See Also
        --------
        felupe.FieldContainer.restore : Restore a checkpoint of a field container
            inplace.
        """

        # share the regions, meshes, mesh containers and indices, copy the values
        memo = shared_geometry_memo(self)
        state = {"field": deepcopy(self, memo)}

        x0 = getattr(self, "x0", None)
        if x0 is not None:
            # the copied field container holds the same copy of x0
            state["field.x0"] = deepcopy(x0, memo)

        return state

    def restore(self, checkpoint):
        """Restore a checkpoint inplace.

        Parameters
        ----------
        checkpoint : dict
            A dict with checkpoint arrays / objects.

        See Also
        --------
        felupe.FieldContainer.checkpoint : Return a checkpoint of the field container.
        """

        for field, newfield in zip(self.fields, checkpoint["field"].fields):
            field.values[:] = newfield.values

        x0 = checkpoint.get("field.x0")
        if x0 is not None:
            for field, newfield in zip(self.x0.fields, checkpoint["field.x0"].fields):
                field.values[:] = newfield.values

    def revolve(self, n=11, phi=180):
        """Return a revolved field container.

        Parameters
        ----------
        n : int, optional
            Number of n-point revolutions (or (n-1) cell revolutions), default is 11.
        phi : float or ndarray, optional
            Revolution angle in degree (default is 180).

        Returns
        -------
        FieldContainer
            The revolved field container.

        Examples
        --------
        First, create an axisymmetric field.

        ..  pyvista-plot::
            :context:
            :force_static:

            >>> import felupe as fem
            >>>
            >>> region = fem.RegionQuad(mesh=fem.Rectangle(n=6))
            >>> field = fem.FieldContainer([fem.FieldAxisymmetric(region, dim=2)])
            >>> field.plot().show()

        The first field of the field container is now revolved around the x-axis.

        ..  pyvista-plot::
            :context:
            :force_static:

            >>> new_field = field.revolve(n=11, phi=180)
            >>> new_field.plot().show()

        See Also
        --------
        SolidBody.revolve : Return a revolved solid body
        SolidBodyNearlyIncompressible.revolve : Return a revolved solid body

        """

        if len(self.fields) > 1:
            raise ValueError("Revolve is not supported for more than one field.")

        # revolve the mesh around the x-axis and create new region and new field
        new_mesh = self.region.mesh.revolve(n=n, phi=phi, axis=0, expand_dim=True)

        new_region = {
            RegionBiQuadraticQuad: RegionTriQuadraticHexahedron,
            RegionQuad: RegionHexahedron,
            RegionVertex: RegionVertex,
        }[type(self.region)](new_mesh)

        if type(new_region) is RegionTriQuadraticHexahedron:
            n = 2 * n - 1

        if np.isscalar(phi):
            rotation_angles = np.linspace(0, phi, n)
        else:
            rotation_angles = phi
            n = len(rotation_angles)

        if np.isclose(abs(rotation_angles[-1] - rotation_angles[0]), 360):
            rotation_angles = rotation_angles[:-1]

        new_values = []
        for angle_deg in rotation_angles:
            new_values.append(
                rotate_points(
                    points=np.pad(self.fields[0].values, ((0, 0), (0, 1))),
                    angle_deg=angle_deg,
                    axis=0,
                )
            )

        dim = new_values[-1].shape[1]
        Field = self.fields[0].__field__

        return FieldContainer(
            [Field(new_region, dim=dim, values=np.array(new_values).reshape(-1, dim))]
        )

    def merge(self, decimals=None, **kwargs):
        """Merge all fields and return a list of field containers as well as the
        top-level field container.

        Parameters
        ----------
        decimals : int or None, optional
            Precision decimals for merging duplicated mesh points. Default is None.
        **kwargs : dict, optional
            Additional keyword arguments for :class:`~felupe.MeshContainer`.

        Returns
        -------
        FieldContainer
            The top-level field container, to be used as the ``x0``-argument in
            :meth:`~felupe.Job.evaluate` and for the creation of boundary conditions.
            The given field containers are modified & reloaded in-place, along with a
            new attribute ``x0`` that points to this top-level field container.

        Notes
        -----
        Mixed field containers, e.g. :class:`~felupe.FieldsMixed`, are supported, see
        :func:`~felupe.field.merge` for details.

        Examples
        --------
        ..  pyvista-plot::

            >>> import felupe as fem
            >>>
            >>> mesh1 = fem.Rectangle(n=3)
            >>> displacement1 = fem.FieldAxisymmetric(fem.RegionQuad(mesh1), dim=2)
            >>> field1 = fem.FieldContainer([displacement1])
            >>>
            >>> mesh2 = fem.Rectangle(a=(1, 0), b=(2, 1), n=3)
            >>> displacement2 = fem.FieldAxisymmetric(fem.RegionQuad(mesh2), dim=2)
            >>> field2 = fem.FieldContainer([displacement2])
            >>>
            >>> x0 = (field1 & field2).merge()
            >>>
            >>> umat = fem.NeoHookeCompressible(mu=1, lmbda=2)
            >>> solid1 = fem.SolidBody(umat, field1)
            >>> solid2 = fem.SolidBody(umat, field2)
            >>>
            >>> boundaries = fem.dof.uniaxial(x0, clamped=True)
            >>>
            >>> step = fem.Step(items=[solid1, solid2], boundaries=boundaries)
            >>> job = fem.Job(steps=[step]).evaluate()

        """

        return merge(
            self._list_of_fields_and_field_containers,
            decimals=decimals,
            **kwargs,
        )

    def view(self, point_data=None, cell_data=None, cell_type=None, project=None):
        """View the field with optional given dicts of point- and cell-data items.

        Parameters
        ----------
        point_data : dict or None, optional
            Additional point-data dict (default is None).
        cell_data : dict or None, optional
            Additional cell-data dict (default is None).
        cell_type : pyvista.CellType or None, optional
            Cell-type of PyVista (default is None).
        project : callable or None, optional
            Project internal cell-data at quadrature-points to mesh-points (default is
            None).

        Returns
        -------
        felupe.ViewField
            A object which provides visualization methods for
            :class:`felupe.FieldContainer`.

        See Also
        --------
        felupe.ViewField : Visualization methods for :class:`felupe.FieldContainer`.
        felupe.project: Project given values at quadrature-points to mesh-points.
        felupe.topoints: Shift given values at quadrature-points to mesh-points.
        """

        return ViewField(
            self,
            point_data=point_data,
            cell_data=cell_data,
            cell_type=cell_type,
            project=project,
        )

    def plot(self, *args, project=None, **kwargs):
        """Plot the first field of the container.

        See Also
        --------
        felupe.Scene.plot: Plot method of a scene.
        felupe.project: Project given values at quadrature-points to mesh-points.
        felupe.topoints: Shift given values at quadrature-points to mesh-points.
        """
        return self.view(project=project).plot(*args, **kwargs)

    def screenshot(
        self,
        *args,
        filename="field.png",
        transparent_background=None,
        scale=None,
        **kwargs,
    ):
        """Take a screenshot of the first field of the container.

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
        """Take a screenshot of the first field of the container, show the image data in
        a figure and return the ax.
        """

        if ax is None:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(dpi=dpi)

        ax.imshow(self.screenshot(*args, filename=None, **kwargs))
        ax.set_axis_off()

        return ax

    def __add__(self, newvalues):
        fields = deepcopy(self)
        if len(newvalues) != len(self.fields):
            newvalues = np.split(newvalues, self.offsets)

        for field, dfield in zip(fields, newvalues):
            field += dfield

        return fields

    def __sub__(self, newvalues):
        fields = deepcopy(self)
        if len(newvalues) != len(self.fields):
            newvalues = np.split(newvalues, self.offsets)

        for field, dfield in zip(fields, newvalues):
            field -= dfield

        return fields

    def __mul__(self, newvalues):
        fields = deepcopy(self)
        if len(newvalues) != len(self.fields):
            newvalues = np.split(newvalues, self.offsets)

        for field, dfield in zip(fields, newvalues):
            field *= dfield

        return fields

    def __truediv__(self, newvalues):
        fields = deepcopy(self)
        if len(newvalues) != len(self.fields):
            newvalues = np.split(newvalues, self.offsets)

        for field, dfield in zip(fields, newvalues):
            field /= dfield

        return fields

    def __iadd__(self, newvalues):
        if len(newvalues) != len(self.fields):
            newvalues = np.split(newvalues, self.offsets)
        for field, dfield in zip(self.fields, newvalues):
            field += dfield
        return self

    def __isub__(self, newvalues):
        if len(newvalues) != len(self.fields):
            newvalues = np.split(newvalues, self.offsets)
        for field, dfield in zip(self.fields, newvalues):
            field -= dfield
        return self

    def __imul__(self, newvalues):
        if len(newvalues) != len(self.fields):
            newvalues = np.split(newvalues, self.offsets)
        for field, dfield in zip(self.fields, newvalues):
            field *= dfield
        return self

    def __itruediv__(self, newvalues):
        if len(newvalues) != len(self.fields):
            newvalues = np.split(newvalues, self.offsets)
        for field, dfield in zip(self.fields, newvalues):
            field /= dfield
        return self

    def __getitem__(self, idx):
        "Slice-based access to underlying fields."

        return self.fields[idx]

    def __len__(self):
        "Number of fields inside the container."

        return len(self.fields)

    def __and__(self, field):
        fields = [self]

        if field is not None:
            fields.append(field)

        return FieldContainer(fields)
