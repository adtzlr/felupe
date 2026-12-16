# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np

from ._base import Element


class Triangle(Element):
    r"""A 2D triangle element formulation with linear shape functions.

    Notes
    -----
    The triangle element is defined by three points (0-2). [1]

    The shape functions :math:`\boldsymbol{h}` are given in terms of the coordinates
    :math:`(r,s)` [2]_.

    .. math::

       \boldsymbol{h}(r,s) = \begin{bmatrix}
               1-r-s \\
               r \\
               s
           \end{bmatrix}

    Examples
    --------
    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> element = fem.Triangle()
       >>> element.plot().show()

    References
    ----------
    .. [1] W. Schroeder, K. Martin and B. Lorensen. The Visualization
       Toolkit, 4th ed. Kitware, 2006. ISBN: 978-1-930934-19-1.
    .. [2] K. J. Bathe, Finite element procedures, 2nd ed. K. J. Bathe, Watertown, MA,
       2014.
    """

    def __init__(self):
        self.points = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
        self.cells = np.arange(len(self.points)).reshape(1, -1)
        self.cell_type = "triangle"

    def function(self, rs):
        "Return the shape functions at given coordinates (r, s)."
        r, s = rs
        return np.array([1 - r - s, r, s])

    def gradient(self, rs):
        "Return the gradient of shape functions at given coordinates (r, s)."
        r, s = rs
        return np.array([[-1, -1], [1, 0], [0, 1]], dtype=float)

    def hessian(self, rs):
        "Return the hessian of shape functions at given coordinates (r, s)."
        r, s = rs
        return np.zeros((3, 2, 2))


class TriangleMINI(Element):
    r"""A 2D triangle element formulation with bubble-enriched linear shape functions.

    Parameters
    ----------
    bubble_multiplier : float, optional
        The multiplier :math:`a` of the shape function of the bubble (default is
        27.0). The default value normalizes the bubble, i.e. it is one at the bubble
        point (the centroid). The results don't depend on the multiplier, only the
        values of a field at the bubble points, which are scaled by :math:`1 / a`.

    Notes
    -----
    The MINI triangle element is defined by four points (0-3). [1]

    The geometry is interpolated by the linear shape functions only, see the attribute
    ``geometry_points``. The bubble is an enrichment, i.e. the coefficient of its
    shape function is an amplitude and not a coordinate. For the default (normalized)
    bubble, the coefficient is the value of the bubble at the bubble point.

    The shape functions :math:`\boldsymbol{h}` are given in terms of the coordinates
    :math:`(r,s)`.

    .. math::

       \boldsymbol{h}(r,s) = \begin{bmatrix}
               1-r-s \\
               r \\
               s \\
               a\ r s (1-r-s)
           \end{bmatrix}

    Examples
    --------
    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> element = fem.TriangleMINI()
       >>> element.plot().show()

    References
    ----------
    .. [1] W. Schroeder, K. Martin and B. Lorensen. The Visualization
       Toolkit, 4th ed. Kitware, 2006. ISBN: 978-1-930934-19-1.
    """

    def __init__(self, bubble_multiplier=27.0):
        self.points = np.array([[0, 0], [1, 0], [0, 1], [1 / 3, 1 / 3]], dtype=float)
        self.cells = np.arange(len(self.points) - 1).reshape(1, -1)
        self.cell_type = "triangle"
        self.bubble_multiplier = bubble_multiplier

        # the geometry is interpolated by the linear shape functions. the bubble is an
        # enrichment, its coefficient is an amplitude and not a coordinate.
        self.geometry_points = np.arange(3)

    def function(self, rs):
        "Return the shape functions at given coordinates (r, s)."
        r, s = rs
        a = self.bubble_multiplier
        return np.array([1 - r - s, r, s, a * r * s * (1 - r - s)])

    def gradient(self, rs):
        "Return the gradient of shape functions at given coordinates (r, s)."
        r, s = rs
        a = self.bubble_multiplier
        return np.array(
            [
                [-1, -1],
                [1, 0],
                [0, 1],
                [a * (s * (1 - r - s) - r * s), a * (r * (1 - r - s) - r * s)],
            ],
            dtype=float,
        )

    def hessian(self, rs):
        "Return the hessian of shape functions at given coordinates (r, s)."
        r, s = rs
        hess = np.zeros((4, 2, 2))
        hess[3] = self.bubble_multiplier * np.array(
            [
                [-2 * s, (1 - r - s) - (s + r)],
                [(1 - r - s) - (r + s), -2 * r],
            ]
        )
        return hess


class QuadraticTriangle(Element):
    r"""A 2D triangle element formulation with quadratic shape functions.

    Notes
    -----
    The quadratic triangle element is defined by six points (0-5). The element includes
    three mid-edge points besides the three triangle vertices. The ordering of the three
    points defining the element is point ids (0-2,3-5) where id #3 is the mid-edge point
    between points (0,1); id #4 is the mid-edge point between points (1,2); and id #5 is
    the mid-edge point between points (2,0). [1]

    The shape functions :math:`\boldsymbol{h}` are given in terms of the coordinates
    :math:`(r,s)` [2]_.

    .. math::

       \boldsymbol{h}(r,s) = \begin{bmatrix}
               t_1 (2 t_1 - 1) \\
               t_2 (2 t_2 - 1) \\
               t_3 (2 t_3 - 1) \\
               4 t_1 t_2 \\
               4 t_2 t_3 \\
               4 t_3 t_1
           \end{bmatrix}

    with

    .. math::

       t_1 &= 1 - r - s

       t_2 &= r

       t_3 &= s

    The shape functions of the vertices are evaluated by the linear shape functions
    :math:`t_i`, which are corrected by the halves of the shape functions of the two
    adjacent mid-edge points, e.g. :math:`h_1 = t_1 - (h_4 + h_6) / 2`.

    Examples
    --------
    .. pyvista-plot::
       :force_static:

       >>> import felupe as fem
       >>>
       >>> element = fem.QuadraticTriangle()
       >>> element.plot().show()

    References
    ----------
    .. [1] W. Schroeder, K. Martin and B. Lorensen. The Visualization
       Toolkit, 4th ed. Kitware, 2006. ISBN: 978-1-930934-19-1.
    .. [2] K. J. Bathe, Finite element procedures, 2nd ed. K. J. Bathe, Watertown, MA,
       2014.
    """

    def __init__(self):
        self.points = np.zeros((6, 2))
        self.points[:3] = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
        self.points[3] = np.mean(self.points[[0, 1]], axis=0)
        self.points[4] = np.mean(self.points[[1, 2]], axis=0)
        self.points[5] = np.mean(self.points[[2, 0]], axis=0)

        self.cells = np.arange(len(self.points)).reshape(1, -1)
        self.cell_type = "triangle6"

    def function(self, rs):
        "Return the shape functions at given coordinates (r, s)."
        r, s = rs
        h = np.array(
            [1 - r - s, r, s, 4 * r * (1 - r - s), 4 * r * s, 4 * s * (1 - r - s)]
        )
        h[0] += -h[3] / 2 - h[5] / 2
        h[1] += -h[3] / 2 - h[4] / 2
        h[2] += -h[4] / 2 - h[5] / 2

        return h

    def gradient(self, rs):
        "Return the gradient of shape functions at given coordinates (r, s)."
        r, s = rs

        t1 = 1 - r - s
        t2 = r
        t3 = s

        dhdr_a = np.array([[-1, -1], [1, 0], [0, 1]], dtype=float)
        dhdr_b = np.array(
            [
                [4 * (t1 - t2), -4 * t2],
                [4 * t3, 4 * t2],
                [-4 * t3, 4 * (t1 - t3)],
            ]
        )
        dhdr = np.vstack((dhdr_a, dhdr_b))
        dhdr[0] += -dhdr[3] / 2 - dhdr[5] / 2
        dhdr[1] += -dhdr[3] / 2 - dhdr[4] / 2
        dhdr[2] += -dhdr[4] / 2 - dhdr[5] / 2

        return dhdr

    def hessian(self, rs):
        "Return the hessian of shape functions at given coordinates (r, s)."

        # the hessians of the linear shape functions are zero, the hessians of the
        # quadratic (mid-edge) shape functions 4 r (1 - r - s), 4 r s, 4 s (1 - r - s)
        # are constant
        d2hdrdr = np.zeros((6, 2, 2))
        d2hdrdr[3] = [[-8, -4], [-4, 0]]
        d2hdrdr[4] = [[0, 4], [4, 0]]
        d2hdrdr[5] = [[0, -4], [-4, -8]]

        d2hdrdr[0] += -d2hdrdr[3] / 2 - d2hdrdr[5] / 2
        d2hdrdr[1] += -d2hdrdr[3] / 2 - d2hdrdr[4] / 2
        d2hdrdr[2] += -d2hdrdr[4] / 2 - d2hdrdr[5] / 2

        return d2hdrdr
