# SPDX-License-Identifier: GPL-3.0-or-later

from collections import namedtuple

import numpy as np
from scipy.sparse import coo_matrix

from .._rodrigues import _SKEW_BASE, _rotation

ContactRotation = namedtuple(
    "ContactRotation", ["vector", "matrix", "tangent", "dtangent"]
)


def _rotation_axes(dim):
    """Return the components of the rotation-vector of the values of the rotation-point
    (rows). The second value of 2d-meshes is not used (rotation about the z-axis)."""

    if dim == 2:
        return np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])

    return np.eye(3)


def _rotation_increment(vector, vector_n, matrix_n):
    r"""Return the rotation of a rigid body for a given rotation-vector, based on the
    rotation-vector and the rotation matrix of the last converged increment.

    Notes
    -----
    The rotation matrix is :math:`R = Q R_n` with :math:`Q = \exp([\psi - \psi_n]_\times)`.
    The tangent operator :math:`J` of the exponential map connects the (spatial) spin
    with the variation of the rotation-vector, :math:`\delta\theta = J\ \delta\psi`,
    where :math:`[\delta\theta]_\times = \delta Q\ Q^T`. The derivative of the tangent
    operator w.r.t. the rotation-vector has the shape (3, 3, 3), where the axis of the
    derivative comes last.
    """

    Q, dQ, ddQ = _rotation(vector - vector_n)

    # skew-symmetric matrices of the spins and their derivatives
    spin = dQ @ Q.T
    dspin = ddQ @ Q.T + np.einsum("aik,bjk->abij", dQ, dQ)

    return ContactRotation(
        vector=vector,
        matrix=Q @ matrix_n,
        tangent=np.einsum("iab,cab->ic", _SKEW_BASE, spin) / 2,
        dtangent=np.einsum("iab,cdab->icd", _SKEW_BASE, dspin) / 2,
    )


def _pad(array):
    "Pad the last axis of an array to three components (float64)."
    pad = [(0, 0)] * (array.ndim - 1) + [(0, 3 - array.shape[-1])]
    return np.pad(array, pad).astype(float)


def _moment(dx, forces):
    """Return the moment w.r.t. the center-point of the contact forces which act on the
    points, i.e. of the negative residual forces of the points."""

    return -np.cross(_pad(dx), _pad(forces)).sum(axis=0)


def _assemble_vector_rotation(dof, moment, rotation, values, multiplier, size, dtype):
    """Assemble the residuals of the rotation-point with the degrees of freedom (dim,)
    for a given moment. The unused value of 2d-meshes is locked by the multiplier."""

    axes = _rotation_axes(len(dof))
    unused = ~np.any(axes, axis=1)

    # work-conjugate to the rotation-vector
    residuals = axes @ (rotation.tangent.T @ moment) + multiplier * unused * values

    return coo_matrix(
        (residuals, (dof, np.zeros_like(dof))), shape=(size, 1), dtype=dtype
    ).tocsr()


def _assemble_matrix_rotation(
    dof, dof_center, dof_rotation, dx, forces, blocks, rotation, multiplier, size, dtype
):
    r"""Assemble the stiffness of the rotation-point and its coupling to the points and
    to the center-point.

    Parameters
    ----------
    dof : (m, dim) ndarray of int
        The degrees of freedom of the points in contact.
    dof_center : (dim,) ndarray of int
        The degrees of freedom of the center-point.
    dof_rotation : (dim,) ndarray of int
        The degrees of freedom of the rotation-point.
    dx : (m, dim) ndarray
        The gap vectors of the points in contact.
    forces : (m, dim) ndarray
        The forces of the points in contact.
    blocks : (m, dim, dim) ndarray
        The consistent derivatives of the forces w.r.t. the gap vectors.
    rotation : ContactRotation
        The rotation of the rigid body.
    multiplier : float
        The stiffness of the unused value of the rotation-point of 2d-meshes.
    size : int
        The number of degrees of freedom.
    dtype : dtype
        The data type of the matrix.

    Notes
    -----
    A contact force :math:`f(r, R)` depends on the gap vector :math:`r` and on the
    rotation matrix :math:`R` of the rigid body. It is rotated by a rotation of the
    points and the rigid body. Hence, a spin :math:`\delta\theta` of the rigid body
    only is a spin of both and the inverse spin of the gap vector, i.e. the derivatives
    w.r.t. the rotation are given by the consistent stiffness block :math:`K`.

    ..  math::

        \delta f = \delta\theta \times f - K (\delta\theta \times r)
    """

    m, dim = dx.shape
    axes = _rotation_axes(dim)
    f, r = _pad(forces), _pad(dx)

    # skew-symmetric matrices [f]× and [r]×
    F = np.einsum("aij,na->nij", _SKEW_BASE, f)
    X = np.einsum("aij,na->nij", _SKEW_BASE, r)
    K = np.zeros((m, 3, 3))
    K[:, :dim, :dim] = blocks

    # derivatives of the forces and of the moment w.r.t. the spin, along with the
    # derivatives of the moment w.r.t. the gap vectors
    dforces = K @ X - F
    dmoment = -(X @ dforces).sum(axis=0)
    dmoment_dx = F - X @ K

    # derivatives w.r.t. the values of the rotation-point
    J = rotation.tangent @ axes.T
    K_points = (dforces @ J)[:, :dim]
    K_moment = (J.T @ dmoment_dx)[:, :, :dim]
    K_rotation = (
        J.T @ dmoment @ J
        + axes @ np.einsum("iab,i->ab", rotation.dtangent, _moment(dx, forces)) @ axes.T
        + multiplier * np.diag(~np.any(axes, axis=1))
    )

    rows, cols, data = [], [], []
    for row, col, values in [
        (dof, dof_rotation, K_points),
        (dof_center, dof_rotation, -K_points.sum(axis=0)),
        (dof_rotation, dof, K_moment),
        (dof_rotation, dof_center, -K_moment.sum(axis=0)),
        (dof_rotation, dof_rotation, K_rotation),
    ]:
        rows.append(np.broadcast_to(row[..., :, None], values.shape).ravel())
        cols.append(np.broadcast_to(col[..., None, :], values.shape).ravel())
        data.append(values.ravel())

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    data = np.concatenate(data)

    return coo_matrix((data, (rows, cols)), shape=(size, size), dtype=dtype).tocsr()
