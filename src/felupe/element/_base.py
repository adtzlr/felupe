# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np

from ..view._backends import require_pyvista, take_screenshot


class Element:
    r"""
    Base-class for a finite element which provides methods for plotting.

    Notes
    -----
    The geometry of a cell is interpolated by the shape functions of the element and
    the coordinates of the points of the cell, i.e. the geometric gradient (Jacobian)
    of a :class:`~felupe.Region` is evaluated by

    ..  math::

        \frac{\partial \boldsymbol{X}}{\partial \boldsymbol{r}} = \sum_a
            \hat{\boldsymbol{X}}_a \otimes
            \frac{\partial h_a}{\partial \boldsymbol{r}}

    This requires interpolating shape functions, which sum up to one. An element with
    enriched (hierarchical) shape functions, e.g. the bubble of a MINI element, may
    define the optional attribute ``geometry_points`` with the indices of the points
    whose shape functions interpolate the geometry. The coefficients of the other
    shape functions are amplitudes and not coordinates, i.e. they are excluded from
    the sum above. By default, all points are used.

    Examples
    --------
    This example shows how to implement a hexahedron element.

    ..  pyvista-plot::
        :force_static:

        >>> import felupe as fem
        >>> import numpy as np
        >>>
        >>> class Hexahedron(fem.Element):
        ...     def __init__(self):
        ...         a = [-1, 1, 1, -1, -1, 1, 1, -1]
        ...         b = [-1, -1, 1, 1, -1, -1, 1, 1]
        ...         c = [-1, -1, -1, -1, 1, 1, 1, 1]
        ...         self.points = np.vstack([a, b, c]).T
        ...
        ...         # additional attributes for plotting, optional
        ...         self.cells = np.array([[0, 1, 2, 3, 4, 5, 6, 7]])
        ...         self.cell_type = "hexahedron"
        ...
        ...     def function(self, rst):
        ...         r, s, t = rst
        ...         a, b, c = self.points.T
        ...         ar, bs, ct = 1 + a * r, 1 + b * s, 1 + c * t
        ...         return (ar * bs * ct) / 8
        ...
        ...     def gradient(self, rst):
        ...         r, s, t = rst
        ...         a, b, c = self.points.T
        ...         ar, bs, ct = 1 + a * r, 1 + b * s, 1 + c * t
        ...         return np.stack([a * bs * ct, ar * b * ct, ar * bs * c], axis=1)
        >>>
        >>> mesh = fem.Cube(n=6)
        >>> element = Hexahedron()
        >>> quadrature = fem.GaussLegendre(order=1, dim=3)
        >>> region = fem.Region(mesh, element, quadrature)

    The gradient (and optionally the hessian) may be carried out using automatic
    differentiation.

    ..  warning::
        It is important to use only differentiable math-functions from
        :mod:`tensortrax.math`!

    ..  pyvista-plot::
        :force_static:

        >>> import felupe as fem
        >>> import tensortrax as tr
        >>> import numpy as np
        >>>
        >>> class Hexahedron(fem.Element):
        ...     def __init__(self):
        ...         a = [-1, 1, 1, -1, -1, 1, 1, -1]
        ...         b = [-1, -1, 1, 1, -1, -1, 1, 1]
        ...         c = [-1, -1, -1, -1, 1, 1, 1, 1]
        ...         self.points = np.vstack([a, b, c]).T
        ...
        ...         # additional attributes for plotting, optional
        ...         self.cells = np.array([[0, 1, 2, 3, 4, 5, 6, 7]])
        ...         self.cell_type = "hexahedron"
        ...
        ...     def fun(self, rst):
        ...         a, b, c = tr.math.array(self.points.T, shape=(3, 8), like=rst)
        ...         r, s, t = rst
        ...         ar, bs, ct = 1 + a * r, 1 + b * s, 1 + c * t
        ...         return (ar * bs * ct) / 8
        ...
        ...     def function(self, rst):
        ...         return tr.function(self.fun)(rst)
        ...
        ...     def gradient(self, rst):
        ...         return tr.jacobian(self.fun)(rst)
        ...
        ...     def hessian(self, rst):
        ...         return tr.hessian(self.fun)(rst)
        >>>
        >>> mesh = fem.Cube(n=6)
        >>> element = Hexahedron()
        >>> quadrature = fem.GaussLegendre(order=1, dim=3)
        >>> region = fem.Region(mesh, element, quadrature, hess=True)

    """

    def view(self, point_data=None, cell_data=None, cell_type=None):
        """View the element with optional given dicts of point- and cell-data items.

        Parameters
        ----------
        point_data : dict or None, optional
            Additional point-data dict (default is None).
        cell_data : dict or None, optional
            Additional cell-data dict (default is None).
        cell_type : pyvista.CellType or None, optional
            Cell-type of PyVista (default is None).

        Returns
        -------
        felupe.ViewMesh
            A object which provides visualization methods for
            :class:`felupe.element.Element`.

        See Also
        --------
        felupe.ViewMesh : Visualization methods for :class:`felupe.Mesh`.
        """

        from ..mesh import Mesh

        mesh = Mesh(points=self.points, cells=self.cells, cell_type=self.cell_type)

        return mesh.view(
            point_data=point_data,
            cell_data=cell_data,
            cell_type=cell_type,
        )

    def plot(
        self,
        *args,
        style="wireframe",
        color="black",
        add_axes_at_origin=True,
        add_point_labels=True,
        show_points=True,
        font_size=26,
        **kwargs,
    ):
        """Plot the element. This requires the plotting backend of PyVista.

        See Also
        --------
        felupe.Scene.plot: Plot method of a scene.
        """

        require_pyvista(kwargs.get("plotter"), "plots of finite elements")

        view = self.view()
        if self.points.shape[1] > 1:
            view.mesh = view.mesh.extract_surface(
                algorithm=None
            ).extract_feature_edges()

        plotter = view.plot(
            *args,
            show_undeformed=False,
            opacity=0.8,
            add_axes=False,
            show_edges=False,
            style=style,
            color=color,
            **kwargs,
        )
        if add_point_labels:
            plotter.add_point_labels(
                points=np.pad(self.points, ((0, 0), (0, 3 - self.points.shape[1]))),
                labels=[f"{a}" for a in np.arange(len(self.points))],
                font_size=font_size,
                show_points=show_points,
                point_size=20,
                point_color="black",
                shape=None,
                fill_shape=False,
                render_points_as_spheres=True,
                always_visible=True,
            )

        if add_axes_at_origin:
            actor = plotter.add_axes_at_origin(xlabel="r", ylabel="s", zlabel="t")
            actor.SetNormalizedShaftLength((0.9, 0.9, 0.9))
            actor.SetNormalizedTipLength((0.1, 0.1, 0.1))

            if self.points.shape[1] == 3:
                actor.SetTotalLength([1.3, 1.3, 1.3])
            elif self.points.shape[1] == 2:
                actor.SetZAxisLabelText("")
                actor.SetTotalLength([1.3, 1.3, 0])
            elif self.points.shape[1] == 1:
                actor.SetYAxisLabelText("")
                actor.SetZAxisLabelText("")
                actor.SetTotalLength([1.3, 0, 0])

            plotter.camera.zoom(0.7)

        if self.points.shape[1] == 3:
            plotter.camera.azimuth = -17

        return plotter

    def screenshot(
        self,
        *args,
        filename=None,
        transparent_background=None,
        scale=None,
        **kwargs,
    ):
        """Take a screenshot of the element.

        See Also
        --------
        pyvista.Plotter.screenshot: Take a screenshot of a PyVista plotter.
        """

        if filename is None:
            filename = f"{self.cell_type}.png"

        return take_screenshot(
            self.plot,
            *args,
            filename=filename,
            transparent_background=transparent_background,
            scale=scale,
            **kwargs,
        )
