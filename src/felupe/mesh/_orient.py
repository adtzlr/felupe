# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np

from ..math import det


class NegativeVolumeError(ValueError):
    r"""An error which is raised if cells have negative or zero volumes.

    This error is raised by a :class:`~felupe.Region` (with ``check_volumes=True``,
    the default) if the determinant of the geometric gradient
    :math:`\det(\partial \boldsymbol{X} / \partial \boldsymbol{r})` of some cells is
    negative or zero at one or more quadrature points, and by
    :func:`~felupe.mesh.orient_cells` for distorted cells.

    Notes
    -----
    A cell with negative volumes at all of its quadrature points is reversed, i.e. its
    points are given in the reversed order. Its points are reordered by
    :meth:`Mesh.orient_cells() <felupe.Mesh.orient_cells>`. A cell with negative or
    zero volumes only at some of its quadrature points (or with zero volumes) is
    distorted or degenerated and must be corrected in the mesh.

    It is a subclass of :class:`ValueError`. Hence, existing code which catches a
    :class:`ValueError` is not affected.

    Examples
    --------
    ..  code-block::

        try:
            region = fem.RegionHexahedron(mesh)
        except fem.NegativeVolumeError:
            mesh = mesh.orient_cells()
            region = fem.RegionHexahedron(mesh)

    """


def _element_quadrature(cell_type, points_per_cell):
    "Return the element and the default quadrature of a cell type (or None)."

    # import on demand
    from ..region import (
        RegionBiQuadraticQuad,
        RegionHexahedron,
        RegionQuad,
        RegionQuadraticHexahedron,
        RegionQuadraticQuad,
        RegionQuadraticTetra,
        RegionQuadraticTriangle,
        RegionTetra,
        RegionTetraMINI,
        RegionTriangle,
        RegionTriangleMINI,
        RegionTriQuadraticHexahedron,
    )

    # the templates of the regions with gradients of the volume cells
    templates = [
        RegionTriangle,
        RegionTriangleMINI,
        RegionQuadraticTriangle,
        RegionTetra,
        RegionTetraMINI,
        RegionQuadraticTetra,
        RegionQuad,
        RegionQuadraticQuad,
        RegionBiQuadraticQuad,
        RegionHexahedron,
        RegionQuadraticHexahedron,
        RegionTriQuadraticHexahedron,
    ]

    # the cell types of the MINI-cells, e.g. of meshes from felupe-studio
    cell_type = {"triangle4": "triangle", "tetra5": "tetra"}.get(cell_type, cell_type)

    for Region in templates:
        element = Region.Element()

        if Region.cell_type == cell_type and len(element.points) == points_per_cell:
            return element, Region.Quadrature()

    return None, None


def _reflection(element):
    """Return the permutation of the points of a cell, which reflects its reference
    element: the first two coordinates are swapped for a simplex (with points in
    ``[0, 1]``), else the first coordinate is negated (with points in ``[-1, 1]``)."""

    X = np.asarray(element.points, dtype=float)
    Y = X.copy()

    if np.all(X >= 0):  # simplex
        Y[:, [0, 1]] = X[:, [1, 0]]
    else:
        Y[:, 0] = -X[:, 0]

    distance = np.linalg.norm(Y[:, None] - X[None], axis=-1)
    permutation = distance.argmin(axis=1)

    if not np.allclose(distance.min(axis=1), 0) or len(np.unique(permutation)) < len(
        permutation
    ):
        raise NotImplementedError("The reflection of the element is not supported.")

    return permutation


def orient_cells(mesh, return_mask=False):
    r"""Return a mesh with reordered points of the reversed cells to ensure positive
    cell volumes.

    The cells are classified by the sign of the determinant of the geometric gradient
    :math:`\det(\partial \boldsymbol{X} / \partial \boldsymbol{r})` at the quadrature
    points of the default quadrature of the cell type. A cell with negative volumes at
    all of its quadrature points is reversed, and its points are reordered by the
    reflection of its reference element. For a simplex, the first two coordinates of
    the reference element are swapped, else the first coordinate is negated. This
    includes the mid-edge, mid-face and mid-volume points of the quadratic cells. A
    cell with negative or zero volumes only at some of its quadrature points (or with
    zero volumes) is distorted or degenerated. A reflection doesn't fix it and a
    :class:`~felupe.NegativeVolumeError` is raised.

    Parameters
    ----------
    mesh : felupe.Mesh
        A mesh with the cell types `triangle`, `triangle6`, `quad`, `quad8` and
        `quad9` (in 2d-space), `tetra`, `tetra10`, `hexahedron`, `hexahedron20` and
        `hexahedron27` (in 3d-space) or the MINI-cells `triangle4` and `tetra5` (also
        `triangle` with four and `tetra` with five points per cell). The element and
        the default quadrature of a cell type are taken from the template of the
        region, e.g. :class:`~felupe.RegionHexahedron`.
        The bubble-points of the MINI-cells are not changed by a reflection, i.e. a mesh
        may also be oriented before the bubble-points are added.
    return_mask : bool, optional
        A flag to return the mask of the reordered cells (default is False).

    Returns
    -------
    felupe.Mesh
        A copy of the mesh with reordered points of the reversed cells. The points and
        the order of the cells are not changed.
    ndarray of bool, optional
        The mask of the reordered cells, only returned if ``return_mask=True``.

    Raises
    ------
    felupe.NegativeVolumeError
        If cells are distorted or degenerated, i.e. their volumes are negative or zero
        only at some of their quadrature points, or zero. This also happens if the
        points of the cells are ordered in another convention than the one of the cell
        type.

    Notes
    -----
    ..  note::
        A region, which was created before with the mesh, must be created again or
        reloaded with the oriented mesh, e.g. by ``region.reload(mesh)``.

    Examples
    --------
    A quad mesh with negative cell volumes occurs if one coordinate axis is multiplied
    by -1. A region raises an error with this mesh.

    >>> import numpy as np
    >>> import felupe as fem
    >>>
    >>> mesh = fem.Rectangle(n=3)
    >>> mesh.update(points=mesh.points * np.array([[-1, 1]]))
    >>> mesh.cells
    array([[0, 1, 4, 3],
           [1, 2, 5, 4],
           [3, 4, 7, 6],
           [4, 5, 8, 7]])

    The points of the reversed cells are reordered, the points of the mesh are not
    changed.

    >>> mesh_oriented, mask = mesh.orient_cells(return_mask=True)
    >>> mask
    array([ True,  True,  True,  True])

    >>> mesh_oriented.cells
    array([[1, 0, 3, 4],
           [2, 1, 4, 5],
           [4, 3, 6, 7],
           [5, 4, 7, 8]])

    A region now correctly evaluates the total volume of the mesh to 1.0.

    >>> region = fem.RegionQuad(mesh_oriented)
    >>> print(region.dV.sum())
    1.0

    See Also
    --------
    felupe.Mesh.orient_cells : Return a mesh with reordered points of the reversed
        cells to ensure positive cell volumes.
    felupe.mesh.flip : Ensure positive cell volumes for `tria`, `tetra`, `quad` and
        `hexahedron` cell types.
    """

    points = np.asarray(mesh.points)
    cells = np.asarray(mesh.cells)

    element, quadrature = _element_quadrature(str(mesh.cell_type), cells.shape[1])

    if element is None:
        raise NotImplementedError(
            f"The orientation of cells of type {mesh.cell_type} with "
            f"{cells.shape[1]} points per cell is not supported. A mesh with "
            "bubble-points (MINI) may be oriented before the bubble-points are added."
        )

    dim = element.points.shape[1]

    if points.shape[1] != dim:
        raise ValueError(
            f"The orientation of {mesh.cell_type}-cells requires points in "
            f"{dim}d-space, but the points are given in {points.shape[1]}d-space."
        )

    # determinant of the geometric gradient at the quadrature points of the cells
    # (the geometry is interpolated by the geometry points of the element, e.g.
    # without the bubble of a MINI element)
    dhdr = np.array([element.gradient(q) for q in quadrature.points])
    geometry_points = getattr(element, "geometry_points", None)

    if geometry_points is not None:
        dhdr = dhdr[:, geometry_points]
        points_cells = points[cells[:, geometry_points]]
    else:
        points_cells = points[cells]

    J = det(np.einsum("caI,qaJ->IJqc", points_cells, dhdr))

    reversed_cells = np.all(J < 0, axis=0)
    distorted_cells = ~reversed_cells & ~np.all(J > 0, axis=0)

    if np.any(distorted_cells):
        raise NegativeVolumeError(
            "".join(
                [
                    f"The {np.sum(distorted_cells)} cells \n ",
                    f"{np.where(distorted_cells)[0]}\n are distorted or degenerated, ",
                    "i.e. their volumes are negative or zero only at some of the ",
                    "quadrature points, or zero. A reflection of their points ",
                    "doesn't fix them. The mesh must be corrected, or the points of ",
                    "the cells are ordered in another convention than the one of the ",
                    f"cell type {mesh.cell_type}.",
                ]
            )
        )

    new_mesh = mesh.copy()

    if np.any(reversed_cells):
        new_cells = cells.copy()
        new_cells[reversed_cells] = cells[reversed_cells][:, _reflection(element)]
        new_mesh.update(cells=new_cells)

    if return_mask:
        return new_mesh, reversed_cells

    return new_mesh
