"""Operators shared by discretized coordinate grids."""

from __future__ import annotations

from typing import cast

import numpy as np

from scipy import sparse
from scipy.sparse import csc_matrix

from scqubits.core import discretization


def grid_translation_operator(
    grid: discretization.Grid1d, displacement: float
) -> csc_matrix | None:
    """Return an exact grid translation when ``displacement`` spans whole cells.

    The returned matrix has elements ``T[j, k] = delta(k, j + steps)``,
    where ``steps`` is the displacement measured in grid cells. ``None`` is
    returned when the displacement does not align with the grid.
    """
    steps_float = displacement / grid.grid_spacing()
    steps = int(round(steps_float))
    if not np.isclose(steps_float, steps, rtol=0.0, atol=1e-10):
        return None

    pt_count = grid.pt_count
    if abs(steps) >= pt_count:
        return sparse.csc_matrix((pt_count, pt_count))

    return cast(
        csc_matrix,
        sparse.diags(
            np.ones(pt_count - abs(steps)),
            offsets=steps,
            shape=(pt_count, pt_count),
            format="csc",
        ),
    )
