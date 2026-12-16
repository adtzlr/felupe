# SPDX-License-Identifier: GPL-3.0-or-later

from functools import partial

from ..element import (
    ArbitraryOrderLagrange,
    BiQuadraticQuad,
    ConstantHexahedron,
    ConstantQuad,
    Hexahedron,
    Line,
    Quad,
    QuadraticHexahedron,
    QuadraticQuad,
    QuadraticTetra,
    QuadraticTriangle,
    Tetra,
    TetraMINI,
    Triangle,
    TriangleMINI,
    TriQuadraticHexahedron,
    Vertex,
)
from ..mesh import Mesh
from ..quadrature import GaussLegendre, GaussLegendreBoundary, GaussLobatto
from ..quadrature import Tetrahedron as TetraQuadrature
from ..quadrature import TetrahedronBoundary as TetraBoundaryQuadrature
from ..quadrature import Triangle as TriangleQuadrature
from ..quadrature import TriangleBoundary as TriangleBoundaryQuadrature
from ._boundary import RegionBoundary
from ._region import Region


class RegionConstantQuad(Region):
    "A region with a constant quad element."

    cell_type = "quad"
    Element = ConstantQuad
    Quadrature = staticmethod(partial(GaussLegendre, order=1, dim=2))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=False,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()
        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionQuad(Region):
    r"""A region with a quad element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Rectangle()
       >>> region = fem.RegionQuad(mesh)
       >>> region
       <felupe Region object>
         Element formulation: Quad
         Quadrature rule: GaussLegendre
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()
    """

    cell_type = "quad"
    Element = Quad
    Quadrature = staticmethod(partial(GaussLegendre, order=1, dim=2))

    def __init__(self, mesh, quadrature=None, grad=True, **kwargs):
        if "container" in type(mesh).__name__.lower():
            raise TypeError(
                "A mesh container is not supported by a region, use a mesh instead."
            )

        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()

        if len(mesh.cells.T) > 4:
            mesh = Mesh(mesh.points, mesh.cells[:, :4], "quad")

        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionQuadraticQuad(Region):
    r"""A region with a (serendipity) quadratic quad element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Rectangle().add_midpoints_edges()
       >>> region = fem.RegionQuadraticQuad(mesh)
       >>> region
       <felupe Region object>
         Element formulation: QuadraticQuad
         Quadrature rule: GaussLegendre
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()
    """

    cell_type = "quad8"
    Element = QuadraticQuad
    Quadrature = staticmethod(partial(GaussLegendre, order=2, dim=2))

    def __init__(self, mesh, quadrature=None, grad=True, **kwargs):
        if "container" in type(mesh).__name__.lower():
            raise TypeError(
                "A mesh container is not supported by a region, use a mesh instead."
            )

        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()

        if len(mesh.cells.T) > 8:
            mesh = Mesh(mesh.points, mesh.cells[:, :8], "quad8")

        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionBiQuadraticQuad(Region):
    r"""A region with a bi-quadratic (Lagrange) quad element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> rect = fem.Rectangle()
       >>> mesh = rect.add_midpoints_edges().add_midpoints_faces()
       >>> region = fem.RegionBiQuadraticQuad(mesh)
       >>> region
       <felupe Region object>
         Element formulation: BiQuadraticQuad
         Quadrature rule: GaussLegendre
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()
    """

    cell_type = "quad9"
    Element = BiQuadraticQuad
    Quadrature = staticmethod(partial(GaussLegendre, order=2, dim=2))

    def __init__(self, mesh, quadrature=None, grad=True, **kwargs):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()

        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionQuadBoundary(RegionBoundary):
    """A region with a quad element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Rectangle()
       >>> region = fem.RegionQuadBoundary(mesh)
       >>> region
       <felupe Region object>
         Element formulation: Quad
         Quadrature rule: GaussLegendreBoundary
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()

    See Also
    --------
    felupe.RegionBoundary : A numeric boundary-region as a combination of a mesh, an
        element and a numeric integration scheme (quadrature rule).
    """

    cell_type = "quad"
    Element = Quad
    Quadrature = staticmethod(partial(GaussLegendreBoundary, order=1, dim=2))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        only_surface=True,
        mask=None,
        ensure_3d=False,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()

        super().__init__(
            mesh,
            element,
            quadrature,
            grad=grad,
            only_surface=only_surface,
            mask=mask,
            ensure_3d=ensure_3d,
            **kwargs,
        )


class RegionQuadraticQuadBoundary(RegionBoundary):
    r"""A boundary region with a quadratic quad element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Rectangle().add_midpoints_edges()
       >>> region = fem.RegionQuadraticQuadBoundary(mesh)
       >>> region
       <felupe Region object>
         Element formulation: QuadraticQuad
         Quadrature rule: GaussLegendreBoundary
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()

    See Also
    --------
    felupe.RegionBoundary : A numeric boundary-region as a combination of a mesh, an
        element and a numeric integration scheme (quadrature rule).
    """

    cell_type = "quad8"
    Element = QuadraticQuad
    Quadrature = staticmethod(partial(GaussLegendreBoundary, order=2, dim=2))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        only_surface=True,
        mask=None,
        ensure_3d=False,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()

        super().__init__(
            mesh,
            element,
            quadrature,
            grad=grad,
            only_surface=only_surface,
            mask=mask,
            ensure_3d=ensure_3d,
            **kwargs,
        )


class RegionBiQuadraticQuadBoundary(RegionBoundary):
    """A boundary region with a bi-quadratic quad element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Rectangle().add_midpoints_edges().add_midpoints_faces()
       >>> region = fem.RegionBiQuadraticQuadBoundary(mesh)
       >>> region
       <felupe Region object>
         Element formulation: BiQuadraticQuad
         Quadrature rule: GaussLegendreBoundary
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()

    See Also
    --------
    felupe.RegionBoundary : A numeric boundary-region as a combination of a mesh, an
        element and a numeric integration scheme (quadrature rule).
    """

    cell_type = "quad9"
    Element = BiQuadraticQuad
    Quadrature = staticmethod(partial(GaussLegendreBoundary, order=2, dim=2))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        only_surface=True,
        mask=None,
        ensure_3d=False,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()

        super().__init__(
            mesh,
            element,
            quadrature,
            grad=grad,
            only_surface=only_surface,
            mask=mask,
            ensure_3d=ensure_3d,
            **kwargs,
        )


class RegionConstantHexahedron(Region):
    "A region with a constant hexahedron element."

    cell_type = "hexahedron"
    Element = ConstantHexahedron
    Quadrature = staticmethod(partial(GaussLegendre, order=1, dim=3))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=False,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()
        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionHexahedron(Region):
    r"""A region with a hexahedron element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Cube()
       >>> region = fem.RegionHexahedron(mesh)
       >>> region
       <felupe Region object>
         Element formulation: Hexahedron
         Quadrature rule: GaussLegendre
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()

    The cell type, the element and the default quadrature of the template are class
    attributes, which are also available without a region. ``Element`` is the class of
    the element and ``Quadrature`` returns a new instance of the default quadrature,
    which is used if ``quadrature=None``.

    >>> fem.RegionHexahedron.cell_type
    'hexahedron'

    >>> element = fem.RegionHexahedron.Element()
    >>> element.points.shape
    (8, 3)

    >>> quadrature = fem.RegionHexahedron.Quadrature()
    >>> quadrature.points.shape
    (8, 3)

    >>> region = fem.RegionHexahedron(mesh, quadrature=quadrature)
    """

    cell_type = "hexahedron"
    Element = Hexahedron
    Quadrature = staticmethod(partial(GaussLegendre, order=1, dim=3))

    def __init__(self, mesh, quadrature=None, grad=True, **kwargs):
        if "container" in type(mesh).__name__.lower():
            raise TypeError(
                "A mesh container is not supported by a region, use a mesh instead."
            )

        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()

        if len(mesh.cells.T) > 8:
            mesh = Mesh(mesh.points, mesh.cells[:, :8], "hexahedron")

        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionHexahedronBoundary(RegionBoundary):
    """A boundary region with a hexahedron element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Cube()
       >>> region = fem.RegionHexahedronBoundary(mesh)
       >>> region
       <felupe Region object>
         Element formulation: Hexahedron
         Quadrature rule: GaussLegendreBoundary
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()

    See Also
    --------
    felupe.RegionBoundary : A numeric boundary-region as a combination of a mesh, an
        element and a numeric integration scheme (quadrature rule).
    """

    cell_type = "hexahedron"
    Element = Hexahedron
    Quadrature = staticmethod(partial(GaussLegendreBoundary, order=1, dim=3))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        only_surface=True,
        mask=None,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()
        super().__init__(
            mesh,
            element,
            quadrature,
            grad=grad,
            only_surface=only_surface,
            mask=mask,
            **kwargs,
        )


class RegionQuadraticHexahedron(Region):
    """A region with a (serendipity) quadratic hexahedron element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Cube().add_midpoints_edges()
       >>> region = fem.RegionQuadraticHexahedron(mesh)
       >>> region
       <felupe Region object>
         Element formulation: QuadraticHexahedron
         Quadrature rule: GaussLegendre
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()
    """

    cell_type = "hexahedron20"
    Element = QuadraticHexahedron
    Quadrature = staticmethod(partial(GaussLegendre, order=2, dim=3))

    def __init__(self, mesh, quadrature=None, grad=True, **kwargs):
        if "container" in type(mesh).__name__.lower():
            raise TypeError(
                "A mesh container is not supported by a region, use a mesh instead."
            )

        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()

        if len(mesh.cells.T) > 20:
            mesh = Mesh(mesh.points, mesh.cells[:, :20], "hexahedron20")

        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionQuadraticHexahedronBoundary(RegionBoundary):
    """A boundary region with a (serendipity) quadratic hexahedron element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Cube().add_midpoints_edges()
       >>> region = fem.RegionQuadraticHexahedronBoundary(mesh)
       >>> region
       <felupe Region object>
         Element formulation: QuadraticHexahedron
         Quadrature rule: GaussLegendreBoundary
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()

    See Also
    --------
    felupe.RegionBoundary : A numeric boundary-region as a combination of a mesh, an
        element and a numeric integration scheme (quadrature rule).
    """

    cell_type = "hexahedron20"
    Element = QuadraticHexahedron
    Quadrature = staticmethod(partial(GaussLegendreBoundary, order=2, dim=3))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        only_surface=True,
        mask=None,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()
        super().__init__(
            mesh,
            element,
            quadrature,
            grad=grad,
            only_surface=only_surface,
            mask=mask,
            **kwargs,
        )


class RegionTriQuadraticHexahedron(Region):
    """A region with a tri-quadratic (Lagrange) hexahedron element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> cube = fem.Cube().add_midpoints_edges()
       >>> mesh = cube.add_midpoints_faces().add_midpoints_volumes()
       >>> region = fem.RegionTriQuadraticHexahedron(mesh)
       >>> region
       <felupe Region object>
         Element formulation: TriQuadraticHexahedron
         Quadrature rule: GaussLegendre
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()
    """

    cell_type = "hexahedron27"
    Element = TriQuadraticHexahedron
    Quadrature = staticmethod(partial(GaussLegendre, order=2, dim=3))

    def __init__(self, mesh, quadrature=None, grad=True, **kwargs):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()
        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionTriQuadraticHexahedronBoundary(RegionBoundary):
    """A boundary region with a tri-quadratic (Lagrange) hexahedron element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> cube = fem.Cube().add_midpoints_edges()
       >>> mesh = cube.add_midpoints_faces().add_midpoints_volumes()
       >>> region = fem.RegionTriQuadraticHexahedronBoundary(mesh)
       >>> region
       <felupe Region object>
         Element formulation: TriQuadraticHexahedron
         Quadrature rule: GaussLegendreBoundary
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()

    See Also
    --------
    felupe.RegionBoundary : A numeric boundary-region as a combination of a mesh, an
        element and a numeric integration scheme (quadrature rule).
    """

    cell_type = "hexahedron27"
    Element = TriQuadraticHexahedron
    Quadrature = staticmethod(partial(GaussLegendreBoundary, order=2, dim=3))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        only_surface=True,
        mask=None,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()
        super().__init__(
            mesh,
            element,
            quadrature,
            grad=grad,
            only_surface=only_surface,
            mask=mask,
            **kwargs,
        )


class RegionLagrange(Region):
    """A region with an arbitrary order Lagrange element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.mesh.CubeArbitraryOrderHexahedron(order=3)
       >>> region = fem.RegionLagrange(mesh, order=3, dim=3)
       >>> region
       <felupe Region object>
         Element formulation: ArbitraryOrderLagrange
         Quadrature rule: GaussLegendre
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()
    """

    def __init__(
        self, mesh, order, dim, quadrature=None, grad=True, permute=True, **kwargs
    ):
        if quadrature is None:
            quadrature = GaussLegendre(order=order, dim=dim, permute=permute)

        element = ArbitraryOrderLagrange(order, dim, permute=permute)
        self.order = order

        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionTriangle(Region):
    """A region with a triangle element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.mesh.Rectangle().triangulate()
       >>> region = fem.RegionTriangle(mesh)
       >>> region
       <felupe Region object>
         Element formulation: Triangle
         Quadrature rule: Triangle
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()
    """

    cell_type = "triangle"
    Element = Triangle
    Quadrature = staticmethod(partial(TriangleQuadrature, order=1))

    def __init__(self, mesh, quadrature=None, grad=True, **kwargs):
        if "container" in type(mesh).__name__.lower():
            raise TypeError(
                "A mesh container is not supported by a region, use a mesh instead."
            )

        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()

        if len(mesh.cells.T) > 3:
            m = Mesh(mesh.points, mesh.cells[:, :3], "triangle")
        else:
            m = mesh

        super().__init__(m, element, quadrature, grad=grad, **kwargs)


class RegionTriangleBoundary(RegionBoundary):
    """A boundary region with a triangle element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Rectangle().triangulate()
       >>> region = fem.RegionTriangleBoundary(mesh)
       >>> region
       <felupe Region object>
         Element formulation: Triangle
         Quadrature rule: TriangleBoundary
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()

    See Also
    --------
    felupe.RegionBoundary : A numeric boundary-region as a combination of a mesh, an
        element and a numeric integration scheme (quadrature rule).
    """

    cell_type = "triangle"
    Element = Triangle
    Quadrature = staticmethod(partial(TriangleBoundaryQuadrature, order=1))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        only_surface=True,
        mask=None,
        ensure_3d=False,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()

        if len(mesh.cells.T) > 3:
            m = Mesh(mesh.points, mesh.cells[:, :3], "triangle")
        else:
            m = mesh

        super().__init__(
            m,
            element,
            quadrature,
            grad=grad,
            only_surface=only_surface,
            mask=mask,
            ensure_3d=ensure_3d,
            **kwargs,
        )


class RegionTetra(Region):
    """A region with a tetra element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Cube().triangulate()
       >>> region = fem.RegionTetra(mesh)
       >>> region
       <felupe Region object>
         Element formulation: Tetra
         Quadrature rule: Tetrahedron
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()
    """

    cell_type = "tetra"
    Element = Tetra
    Quadrature = staticmethod(partial(TetraQuadrature, order=1))

    def __init__(self, mesh, quadrature=None, grad=True, **kwargs):
        if "container" in type(mesh).__name__.lower():
            raise TypeError(
                "A mesh container is not supported by a region, use a mesh instead."
            )

        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()

        if len(mesh.cells.T) > 4:
            m = Mesh(mesh.points, mesh.cells[:, :4], "tetra")
        else:
            m = mesh

        super().__init__(m, element, quadrature, grad=grad, **kwargs)


class RegionTetraBoundary(RegionBoundary):
    """A boundary region with a tetra element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Cube().triangulate()
       >>> region = fem.RegionTetraBoundary(mesh)
       >>> region
       <felupe Region object>
         Element formulation: Tetra
         Quadrature rule: TetrahedronBoundary
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()

    See Also
    --------
    felupe.RegionBoundary : A numeric boundary-region as a combination of a mesh, an
        element and a numeric integration scheme (quadrature rule).
    """

    cell_type = "tetra"
    Element = Tetra
    Quadrature = staticmethod(partial(TetraBoundaryQuadrature, order=1))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        only_surface=True,
        mask=None,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()

        if len(mesh.cells.T) > 4:
            m = Mesh(mesh.points, mesh.cells[:, :4], "tetra")
        else:
            m = mesh

        super().__init__(
            m,
            element,
            quadrature,
            grad=grad,
            only_surface=only_surface,
            mask=mask,
            **kwargs,
        )


class RegionTriangleMINI(Region):
    """A region with a triangle-MINI element.

    The multiplier of the bubble ``bubble_multiplier`` defaults to the one of the
    element (the normalized bubble), see :class:`~felupe.TriangleMINI`.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Rectangle().triangulate().add_midpoints_faces()
       >>> region = fem.RegionTriangleMINI(mesh)
       >>> region
       <felupe Region object>
         Element formulation: TriangleMINI
         Quadrature rule: Triangle
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()
    """

    cell_type = "triangle"
    Element = TriangleMINI
    Quadrature = staticmethod(partial(TriangleQuadrature, order=2))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        bubble_multiplier=None,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        if bubble_multiplier is None:
            element = self.Element()
        else:
            element = self.Element(bubble_multiplier=bubble_multiplier)

        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionTriangleMINIBoundary(RegionBoundary):
    """A boundary region with a triangle-MINI element.

    The multiplier of the bubble ``bubble_multiplier`` defaults to the one of the
    element (the normalized bubble), see :class:`~felupe.TriangleMINI`.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Rectangle().triangulate().add_midpoints_faces()
       >>> region = fem.RegionTriangleMINIBoundary(mesh)
       >>> region
       <felupe Region object>
         Element formulation: TriangleMINI
         Quadrature rule: TriangleBoundary
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()

    See Also
    --------
    felupe.RegionBoundary : A numeric boundary-region as a combination of a mesh, an
        element and a numeric integration scheme (quadrature rule).
    """

    cell_type = "triangle"
    Element = TriangleMINI
    Quadrature = staticmethod(partial(TriangleBoundaryQuadrature, order=2))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        only_surface=True,
        mask=None,
        ensure_3d=False,
        bubble_multiplier=None,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        if bubble_multiplier is None:
            element = self.Element()
        else:
            element = self.Element(bubble_multiplier=bubble_multiplier)

        m = Mesh(mesh.points, mesh.cells, "triangle")

        super().__init__(
            m,
            element,
            quadrature,
            grad=grad,
            only_surface=only_surface,
            mask=mask,
            ensure_3d=ensure_3d,
            **kwargs,
        )


class RegionTetraMINI(Region):
    """A region with a tetra-MINI element.

    The multiplier of the bubble ``bubble_multiplier`` defaults to the one of the
    element (the normalized bubble), see :class:`~felupe.TetraMINI`.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Cube().triangulate().add_midpoints_volumes()
       >>> region = fem.RegionTetraMINI(mesh)
       >>> region
       <felupe Region object>
         Element formulation: TetraMINI
         Quadrature rule: Tetrahedron
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()
    """

    cell_type = "tetra"
    Element = TetraMINI
    Quadrature = staticmethod(partial(TetraQuadrature, order=2))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        bubble_multiplier=None,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        if bubble_multiplier is None:
            element = self.Element()
        else:
            element = self.Element(bubble_multiplier=bubble_multiplier)

        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionTetraMINIBoundary(RegionBoundary):
    """A boundary region with a tetra-MINI element.

    The multiplier of the bubble ``bubble_multiplier`` defaults to the one of the
    element (the normalized bubble), see :class:`~felupe.TetraMINI`.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Cube().triangulate().add_midpoints_volumes()
       >>> region = fem.RegionTetraMINIBoundary(mesh)
       >>> region
       <felupe Region object>
         Element formulation: TetraMINI
         Quadrature rule: TetrahedronBoundary
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()

    See Also
    --------
    felupe.RegionBoundary : A numeric boundary-region as a combination of a mesh, an
        element and a numeric integration scheme (quadrature rule).
    """

    cell_type = "tetra"
    Element = TetraMINI
    Quadrature = staticmethod(partial(TetraBoundaryQuadrature, order=2))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        only_surface=True,
        mask=None,
        bubble_multiplier=None,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        if bubble_multiplier is None:
            element = self.Element()
        else:
            element = self.Element(bubble_multiplier=bubble_multiplier)

        m = Mesh(mesh.points, mesh.cells, "tetra")

        super().__init__(
            m,
            element,
            quadrature,
            grad=grad,
            only_surface=only_surface,
            mask=mask,
            **kwargs,
        )


class RegionQuadraticTriangle(Region):
    """A region with a quadratic triangle element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Rectangle().triangulate().add_midpoints_edges()
       >>> region = fem.RegionQuadraticTriangle(mesh)
       >>> region
       <felupe Region object>
         Element formulation: QuadraticTriangle
         Quadrature rule: Triangle
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()
    """

    cell_type = "triangle6"
    Element = QuadraticTriangle
    Quadrature = staticmethod(partial(TriangleQuadrature, order=2))

    def __init__(self, mesh, quadrature=None, grad=True, **kwargs):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()
        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionQuadraticTriangleBoundary(RegionBoundary):
    """A boundary region with a quadratic triangle element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Rectangle().triangulate().add_midpoints_edges()
       >>> region = fem.RegionQuadraticTriangleBoundary(mesh)
       >>> region
       <felupe Region object>
         Element formulation: QuadraticTriangle
         Quadrature rule: TriangleBoundary
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()

    See Also
    --------
    felupe.RegionBoundary : A numeric boundary-region as a combination of a mesh, an
        element and a numeric integration scheme (quadrature rule).
    """

    cell_type = "triangle6"
    Element = QuadraticTriangle
    Quadrature = staticmethod(partial(TriangleBoundaryQuadrature, order=2))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        only_surface=True,
        mask=None,
        ensure_3d=False,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()
        super().__init__(
            mesh,
            element,
            quadrature,
            grad=grad,
            only_surface=only_surface,
            mask=mask,
            ensure_3d=ensure_3d,
            **kwargs,
        )


class RegionQuadraticTetra(Region):
    """A region with a quadratic tetra element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Cube().triangulate().add_midpoints_edges()
       >>> region = fem.RegionQuadraticTetra(mesh)
       >>> region
       <felupe Region object>
         Element formulation: QuadraticTetra
         Quadrature rule: Tetrahedron
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()
    """

    cell_type = "tetra10"
    Element = QuadraticTetra
    Quadrature = staticmethod(partial(TetraQuadrature, order=2))

    def __init__(self, mesh, quadrature=None, grad=True, **kwargs):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()
        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionQuadraticTetraBoundary(RegionBoundary):
    """A boundary region with a quadratic tetra element.

    Examples
    --------
    Plot the element with its point-ids and the applied quadrature rule.

    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> mesh = fem.Cube().triangulate().add_midpoints_edges()
       >>> region = fem.RegionQuadraticTetraBoundary(mesh)
       >>> region
       <felupe Region object>
         Element formulation: QuadraticTetra
         Quadrature rule: TetrahedronBoundary
         Gradient evaluated: True
         Hessian evaluated: False

       >>> region.plot().show()

    See Also
    --------
    felupe.RegionBoundary : A numeric boundary-region as a combination of a mesh, an
        element and a numeric integration scheme (quadrature rule).
    """

    cell_type = "tetra10"
    Element = QuadraticTetra
    Quadrature = staticmethod(partial(TetraBoundaryQuadrature, order=2))

    def __init__(
        self,
        mesh,
        quadrature=None,
        grad=True,
        only_surface=True,
        mask=None,
        **kwargs,
    ):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()
        super().__init__(
            mesh,
            element,
            quadrature,
            grad=grad,
            only_surface=only_surface,
            mask=mask,
            **kwargs,
        )


class RegionVertex(Region):
    "A region with a vertex element."

    cell_type = "vertex"
    Element = Vertex
    Quadrature = staticmethod(partial(GaussLegendre, order=0, dim=1))

    def __init__(self, mesh, quadrature=None, grad=False, **kwargs):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()
        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)


class RegionTruss(Region):
    "A region with a truss element."

    cell_type = "line"
    Element = Line
    Quadrature = staticmethod(partial(GaussLobatto, order=0, dim=1))

    def __init__(self, mesh, quadrature=None, grad=False, **kwargs):
        if quadrature is None:
            quadrature = self.Quadrature()

        element = self.Element()
        super().__init__(mesh, element, quadrature, grad=grad, **kwargs)
