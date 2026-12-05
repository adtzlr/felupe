# SPDX-License-Identifier: GPL-3.0-or-later

import warnings
from copy import deepcopy

import numpy as np

from ..math import det, inv
from ..view._backends import take_screenshot


class Region:
    r"""
    A numeric region as a combination of a mesh, an element and a numeric integration
    scheme (quadrature rule).

    Parameters
    ----------
    mesh : Mesh
        A mesh with points and cells.
    element : Element
        The finite element formulation to be applied on the cells.
    quadrature: Quadrature
        An element-compatible numeric integration scheme with points and weights.
    grad : bool, optional
        A flag to invoke gradient evaluation (default is True). If True, the partial
        derivatives of the element shape functions w.r.t. undeformed coordinates
        :math:`\frac{\partial \boldsymbol{h}}{\partial \boldsymbol{X}}`
        and the differential volumes :math:`dV` are evaluated.
    hess : bool, optional
        A flag to invoke hessian evaluation in addition to the gradient (default is
        False). If True, the second partial derivatives of the element shape functions
        w.r.t. undeformed coordinates
        :math:`\frac{\partial^2 \boldsymbol{h}}{\partial \boldsymbol{X}\ \partial \boldsymbol{X}}`
        are evaluated.
    uniform : bool, optional
        A flag to activate a compressed storage of the element shape functions and their
        gradients for a uniform grid mesh. This is a performance feature. Default is
        False.

    Attributes
    ----------
    mesh : Mesh
        A mesh with points and cells.
    element : Finite element
        The finite element formulation to be applied on the cells.
    quadrature: Quadrature scheme
        An element-compatible numeric integration scheme with points and weights.
    h : ndarray
        Element shape function array ``h_aq`` of shape function ``a`` evaluated at
        quadrature point ``q``.
    dhdr : ndarray
        Partial derivative of element shape function array ``dhdr_aJq`` with shape
        function ``a`` w.r.t. natural element coordinate ``J`` evaluated at quadrature
        point ``q`` for every cell ``c`` (geometric gradient or **Jacobian**
        transformation between ``X`` and ``r``).
    dXdr : ndarray
        Geometric gradient ``dXdr_IJqc`` as partial derivative of undeformed coordinate
        ``I`` w.r.t. natural element coordinate ``J`` evaluated at quadrature point
        ``q`` for every cell ``c`` (geometric gradient or **Jacobian** transformation
        between ``X`` and ``r``).
    drdX : ndarray
        Inverse of dXdr.
    dV : ndarray
        Numeric *differential volume element* as product of determinant of geometric
        gradient  ``dV_qc = det(dXdr)_qc w_q`` and quadrature weight ``w_q``, evaluated
        at quadrature point ``q`` for every cell ``c``.
    dhdX : ndarray
        Partial derivative of element shape functions ``dhdX_aJqc`` of shape function
        ``a`` w.r.t. undeformed coordinate ``J`` evaluated at quadrature point ``q`` for
        every cell ``c``.
    dtype : numpy.dtype or None
        The data type of the arrays of the region, which is set by
        :meth:`~felupe.Region.astype`. The arrays are casted to this data type after
        each evaluation by :meth:`~felupe.Region.reload`. Default is None, i.e. the
        arrays are not casted.

    Notes
    -----
    The gradients of the element shape functions w.r.t the undeformed coordinates are
    evaluated at all integration points of each cell in the region if the optional
    gradient argument is ``True``.

    .. math::

       \frac{\partial X_I}{\partial r_J} &= \hat{X}_{aI} \frac{
               \partial h_a}{\partial r_J
           }

       \frac{\partial h_a}{\partial X_J} &= \frac{\partial h_a}{\partial r_I}
       \frac{\partial r_I}{\partial X_J}

       dV &= \det\left(\frac{\partial X_I}{\partial r_J}\right) w

    Examples
    --------
    >>> import felupe as fem

    >>> mesh = fem.Rectangle(n=(3, 2))
    >>> element = fem.Quad()
    >>> quadrature = fem.GaussLegendre(order=1, dim=2)

    >>> region = fem.Region(mesh, element, quadrature)
    >>> region
    <felupe Region object>
      Element formulation: Quad
      Quadrature rule: GaussLegendre
      Gradient evaluated: True
      Hessian evaluated: False

    The numeric differential volumes are the products of the determinant of the
    geometric gradient :math:`\frac{\partial X_I}{\partial r_J}` and the weights `w` of
    the quadrature points. The differential volume array is of shape
    ``(nquadraturepoints, ncells)``.

    >>> region.dV
    array([[0.125, 0.125],
           [0.125, 0.125],
           [0.125, 0.125],
           [0.125, 0.125]])

    Cell-volumes may be obtained by cell-wise sums of the differential volumes located
    at the quadrature points.

    >>> region.dV.sum(axis=0)
    array([0.5, 0.5])

    The partial derivative of the first element shape function w.r.t. the undeformed
    coordinates evaluated at the second integration point of the last element of the
    region:

    >>> region.dhdX[0, :, 1, -1]
    array([-1.57735027, -0.21132487])

    """

    def __init__(self, mesh, element, quadrature, grad=True, hess=False, uniform=False):
        self.evaluate_gradient = grad
        self.evaluate_hessian = hess
        self.dtype = None
        self.reload(mesh=mesh, element=element, quadrature=quadrature, uniform=uniform)

    def astype(self, dtype, copy=True):
        """Copy the region and cast the arrays to a specified type.

        Parameters
        ----------
        dtype : str or dtype
            Typecode or data-type to which the arrays of the region are cast.
        copy : bool, optional
            By default, astype always returns a copy of the region with newly allocated
            arrays. If False, the arrays of the input region are modified and the input
            region is returned. Default is True.

        Returns
        -------
        Region
            A copy of the region with arrays casted to a specified type.

        Notes
        -----
        The data type is stored in the attribute ``dtype`` of the region, i.e. the
        region keeps its precision: the arrays are casted to this data type again after
        they are re-evaluated by :meth:`~felupe.Region.reload`, e.g. by
        :meth:`~felupe.Region.copy` or by :func:`~felupe.field.merge`.

        The arrays of a copy are re-evaluated from the undeformed coordinates and
        casted once, also if the region was casted before (e.g. from single back to
        double precision).

        See Also
        --------
        felupe.Region.copy : Return a copy of the region and reload it if necessary.
        """

        if copy:
            # the arrays of the copy are re-evaluated and casted once by reload()
            region = deepcopy(self)
            region.dtype = np.dtype(dtype)
            region.reload(uniform=self.uniform)

            return region

        region = self
        region.dtype = np.dtype(dtype)

        region.h = region.h.astype(dtype)
        region.dhdr = region.dhdr.astype(dtype)

        if region.evaluate_gradient:
            region.drdX = region.drdX.astype(dtype)
            region.dXdr = region.dXdr.astype(dtype)
            region.dhdX = region.dhdX.astype(dtype)
            region.dV = region.dV.astype(dtype)

        if region.evaluate_hessian:
            region.d2hdrdr = region.d2hdrdr.astype(dtype)
            region.d2hdXdX = region.d2hdXdX.astype(dtype)

        return region

    def copy(
        self,
        mesh=None,
        element=None,
        quadrature=None,
        grad=None,
        hess=None,
        uniform=None,
    ):
        r"""Return a copy of the region and reload it if necessary.

        Parameters
        ----------
        mesh : Mesh or None, optional
            A mesh with points and cells (default is None).
        element : Element or None, optional
            The finite element formulation to be applied on the cells (default is None).
        quadrature: Quadrature or None, optional
            An element-compatible numeric integration scheme with points and weights
            (default is None).
        grad : bool or None, optional
            A flag to invoke gradient evaluation (default is None). If True, the partial
            derivatives of the element shape functions w.r.t. undeformed coordinates
            :math:`\frac{\partial \boldsymbol{h}}{\partial \boldsymbol{X}}`
            and the differential volumes :math:`dV` are evaluated.
        hess : bool or None, optional
            A flag to invoke hessian evaluation in addition to the gradient (default is
            None). If True, the second partial derivatives of the element shape functions
            w.r.t. undeformed coordinates
            :math:`\frac{\partial^2 \boldsymbol{h}}{\partial \boldsymbol{X}\ \partial \boldsymbol{X}}`
            are evaluated.
        uniform : bool or None, optional
            A flag to activate a compressed storage of the element shape functions and
            their gradients for a uniform grid mesh. This is a performance feature.
            Default is None.

        Returns
        -------
        Region
            A copy of the reloaded region.

        Notes
        -----
        The copy keeps the data type of the region, see :meth:`~felupe.Region.astype`.

        See Also
        --------
        felupe.Region.reload : Reload the numeric region inplace.
        """

        region = deepcopy(self)
        region.reload(
            mesh=mesh,
            element=element,
            quadrature=quadrature,
            grad=grad,
            hess=hess,
            uniform=uniform,
        )

        return region

    def reload(
        self,
        mesh=None,
        element=None,
        quadrature=None,
        grad=None,
        hess=None,
        uniform=None,
    ):
        r"""Reload the numeric region inplace.

        Parameters
        ----------
        mesh : Mesh or None, optional
            A mesh with points and cells (default is None).
        element : Element or None, optional
            The finite element formulation to be applied on the cells (default is None).
        quadrature: Quadrature or None, optional
            An element-compatible numeric integration scheme with points and weights
            (default is None).
        grad : bool or None, optional
            A flag to invoke gradient evaluation (default is None). If True, the partial
            derivatives of the element shape functions w.r.t. undeformed coordinates
            :math:`\frac{\partial \boldsymbol{h}}{\partial \boldsymbol{X}}`
            and the differential volumes :math:`dV` are evaluated.
        hess : bool or None, optional
            A flag to invoke hessian evaluation in addition to the gradient (default is
            None). If True, the second partial derivatives of the element shape functions
            w.r.t. undeformed coordinates
            :math:`\frac{\partial^2 \boldsymbol{h}}{\partial \boldsymbol{X}\ \partial \boldsymbol{X}}`
            are evaluated.
        uniform : bool or None, optional
            A flag to activate a compressed storage of the element shape functions and
            their gradients for a uniform grid mesh. This is a performance feature.
            Default is None.

        Notes
        -----
        The arrays of the region are evaluated from the undeformed coordinates of the
        mesh. If the region was casted by :meth:`~felupe.Region.astype`, the arrays are
        casted to the data type of the region afterwards, i.e. the region keeps its
        precision.

        Examples
        --------
        ..  warning::
            If the points of a mesh are modified and a region was already created with
            the mesh, it is important to re-evaluate (reload) the
            :class:`~felupe.Region` inplace.

        >>> import felupe as fem
        >>>
        >>> mesh = fem.Cube(n=6)
        >>> region = fem.RegionHexahedron(mesh)
        >>> field = fem.FieldContainer([fem.Field(region, dim=3)])
        >>>
        >>> new_points = mesh.rotate(angle_deg=-90, axis=2).points
        >>> mesh.update(points=new_points, callback=region.reload)

        See Also
        --------
        felupe.Mesh.update : Update the mesh with given points and cells arrays inplace.
            Optionally, a callback is evaluated.
        """

        region = self

        if mesh is not None:
            if "container" in type(mesh).__name__.lower():
                raise TypeError(
                    "A mesh container is not supported by a region, use a mesh instead."
                )

            region.mesh = mesh

        if element is not None:
            region.element = element

        if quadrature is not None:
            region.quadrature = quadrature

        if grad is not None:
            region.evaluate_gradient = grad

        if hess is not None:
            region.evaluate_hessian = hess

        if uniform is None:
            uniform = False

        region.uniform = uniform

        region._evaluate()

        # keep the precision of the region
        if region.dtype is not None:
            region.astype(region.dtype, copy=False)

    def _evaluate(self):
        "Evaluate the arrays of the region from the undeformed coordinates of the mesh."

        region = self

        # element shape function
        region.element_h = np.array(
            [region.element.function(q) for q in region.quadrature.points]
        ).T
        region.h = np.ascontiguousarray(np.expand_dims(region.element_h, -1))

        # partial derivative of element shape function
        region.element_dhdr = np.array(
            [region.element.gradient(q) for q in region.quadrature.points]
        ).transpose(1, 2, 0)

        region.dhdr = np.ascontiguousarray(np.expand_dims(region.element_dhdr, -1))

        if region.evaluate_gradient:
            # geometric gradient

            cells = region.mesh.cells
            if region.uniform:
                cells = cells[:1]

            region.dXdr = np.einsum(
                "caI,aJqc->IJqc", region.mesh.points[cells], region.dhdr, order="C"
            )

            # determinant and inverse of dXdr
            J = det(region.dXdr)
            region.drdX = inv(region.dXdr, determinant=J)

            # check the sign of the determinant, not of the differential volumes,
            # because some quadratures have negative weights
            negative = J < 0

            # numeric **differential volume element**
            region.dV = np.multiply(J, region.quadrature.weights.reshape(-1, 1), out=J)

            # check for negative volumes of the cells (at the quadrature points)
            if np.any(negative):
                negative_all = np.all(negative, axis=0)
                negative_any = np.any(negative, axis=0)
                cells_negative_volume = np.where(negative_any)[0]
                cells_distorted = np.where(negative_any & ~negative_all)[0]
                message_negative_volumes = [
                    f"Negative volumes for cells \n {cells_negative_volume}\n",
                ]
                if np.any(negative_all):
                    message_negative_volumes += [
                        "Try ``mesh = mesh.flip(np.all(fem.math.det(region.dXdr) < 0, ",
                        "axis=0))`` and reload the region by ``region.reload(mesh)``.\n",
                    ]
                if len(cells_distorted) > 0:
                    message_negative_volumes += [
                        f"The cells \n {cells_distorted}\n are distorted, i.e. their ",
                        "volumes are negative only at some of the quadrature points. ",
                        "A flip of these cells doesn't fix them.",
                    ]
                warnings.warn("".join(message_negative_volumes).strip())

            # Partial derivative of element shape function w.r.t. undeformed
            # coordinates
            region.dhdX = np.einsum("aIqc,IJqc->aJqc", region.dhdr, region.drdX)

            # Second partial derivative of element shape function w.r.t. undeformed
            # coordinates
            if region.evaluate_hessian:
                region.element_d2hdrdr = np.array(
                    [region.element.hessian(q) for q in region.quadrature.points]
                ).transpose(1, 2, 3, 0)

                region.d2hdrdr = np.ascontiguousarray(
                    np.expand_dims(region.element_d2hdrdr, -1)
                )

                region.d2hdXdX = np.einsum(
                    "aIJqc,IKqc,JLqc->aKLqc",
                    region.d2hdrdr,
                    region.drdX,
                    region.drdX,
                )

                d2Xdrdr = np.einsum(
                    "caM,aIJqc->MIJqc",
                    region.mesh.points[cells],
                    region.d2hdrdr,
                )
                region.d2hdXdX -= np.einsum(
                    "aMqc,MIJqc,IKqc,JLqc->aKLqc",
                    region.dhdX,
                    d2Xdrdr,
                    region.drdX,
                    region.drdX,
                )

    def __repr__(self):
        header = "<felupe Region object>"
        element = f"  Element formulation: {type(self.element).__name__}"
        quadrature = f"  Quadrature rule: {type(self.quadrature).__name__}"
        grad = f"  Gradient evaluated: {self.evaluate_gradient}"
        hess = f"  Hessian evaluated: {self.evaluate_hessian}"

        return "\n".join([header, element, quadrature, grad, hess])

    def plot(self, **kwargs):
        """Plot the element with point-ids and the quadrature points,
        scaled by their weights."""

        return self.quadrature.plot(plotter=self.element.plot(**kwargs))

    def screenshot(
        self,
        filename=None,
        transparent_background=None,
        scale=None,
        **kwargs,
    ):
        """Take a screenshot of the element with the applied quadrature.

        See Also
        --------
        pyvista.Plotter.screenshot: Take a screenshot of a PyVista plotter.
        """

        if filename is None:
            filename = f"region-{self.element.cell_type}.png"

        return take_screenshot(
            self.plot,
            filename=filename,
            transparent_background=transparent_background,
            scale=scale,
            **kwargs,
        )
