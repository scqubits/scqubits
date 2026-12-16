# discretized_charge_operators.py
#
# This file is part of scqubits: a Python package for superconducting qubits,
# Quantum 5, 583 (2021). https://quantum-journal.org/papers/q-2021-11-17-583/
#
#    Copyright (c) 2019 and later, Jens Koch and Peter Groszkowski
#    All rights reserved.
#
#    This source code is licensed under the BSD-style license found in the
#    LICENSE file in the root directory of this source tree.
############################################################################
"""Operators on a uniformly discretized continuous-charge grid.

The charge operator is diagonal on this grid. The conjugate phase operator is
represented by ``i * d/dQ`` using the nonperiodic finite-difference stencil
provided by :class:`~scqubits.core.discretization.Grid1d`.
"""

from __future__ import annotations

from typing import cast

import numpy as np

from scipy import sparse
from scipy.sparse import csc_matrix

from scqubits.core import discretization
from scqubits.core.circuit_internals.grid_operators import grid_translation_operator


def _charge_operator(grid: discretization.Grid1d) -> csc_matrix:
    """Return the diagonal charge operator on a discretized-charge grid."""
    return cast(csc_matrix, sparse.diags(grid.make_linspace(), format="csc"))


def _i_d_dq_operator(grid: discretization.Grid1d) -> csc_matrix:
    r"""Return the phase operator :math:`\phi = i\,d/dQ`."""
    return cast(csc_matrix, grid.first_derivative_matrix(prefactor=1j))


def _i_d2_dq2_operator(grid: discretization.Grid1d) -> csc_matrix:
    r"""Return the squared phase operator :math:`\phi^2 = -d^2/dQ^2`.

    Parameters
    ----------
    grid:
        Grid used to generate the operator

    Returns
    -------
    Squared phase operator on the discretized-charge grid.
    """
    return cast(csc_matrix, grid.second_derivative_matrix(prefactor=-1.0))


def _exp_i_phi_operator(
    grid: discretization.Grid1d, prefactor: float = 1.0
) -> csc_matrix:
    r"""Return :math:`\exp(i\,\mathrm{prefactor}\,\phi)` on the charge grid."""
    translation = grid_translation_operator(grid, -prefactor)
    if translation is not None:
        return translation
    return cast(
        csc_matrix, sparse.linalg.expm(_i_d_dq_operator(grid) * prefactor * 1j)
    )


def _cos_phi(grid: discretization.Grid1d) -> csc_matrix:
    """Return the cosine of phase on a discretized-charge grid."""
    exp_i_phi = _exp_i_phi_operator(grid)
    return 0.5 * (exp_i_phi + exp_i_phi.getH())


def _sin_phi(grid: discretization.Grid1d) -> csc_matrix:
    """Return the sine of phase on a discretized-charge grid."""
    exp_i_phi = _exp_i_phi_operator(grid)
    return -0.5j * (exp_i_phi - exp_i_phi.getH())


def _sin_2pi_q_operator(grid: discretization.Grid1d) -> csc_matrix:
    """Return ``sin(2*pi*Q)`` on a discretized-charge grid."""
    return cast(
        csc_matrix, sparse.diags(np.sin(2 * np.pi * grid.make_linspace()), format="csc")
    )


def _cos_2pi_q_operator(grid: discretization.Grid1d) -> csc_matrix:
    """Return ``cos(2*pi*Q)`` on a discretized-charge grid."""
    return cast(
        csc_matrix, sparse.diags(np.cos(2 * np.pi * grid.make_linspace()), format="csc")
    )
