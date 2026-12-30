# test_hamiltonian_derivatives.py
# meant to be run with 'pytest'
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

import numpy as np
import pytest

from scqubits import FullZeroPi, Grid1d, Transmon, TunableTransmon, ZeroPi

GRID = Grid1d(-6 * np.pi, 6 * np.pi, 60)
ZEROPI_PARAMS = dict(
    grid=GRID,
    EJ=10.0,
    EL=0.04,
    ECJ=20.0,
    EC=0.04,
    dEJ=0.15,
    dCJ=0.05,
    ng=0.1,
    flux=0.23,
)
QUBITS = {
    "Transmon": lambda: Transmon(EJ=1.0, EC=0.3, ng=0.23, ncut=15),
    "TunableTransmon": lambda: TunableTransmon(
        EJmax=20.0, EC=0.3, d=0.2, flux=0.17, ng=0.23, ncut=15
    ),
    "ZeroPi": lambda: ZeroPi(ncut=8, **ZEROPI_PARAMS),
    "FullZeroPi": lambda: FullZeroPi(
        ncut=6, zeropi_cutoff=8, zeta_cutoff=6, dC=0.08, dEL=0.05, **ZEROPI_PARAMS
    ),
}


@pytest.mark.parametrize(
    "name, param",
    [
        ("Transmon", "ng"),
        ("TunableTransmon", "ng"),
        ("TunableTransmon", "flux"),
        ("ZeroPi", "ng"),
        ("FullZeroPi", "ng"),
    ],
)
def test_derivative_matches_energy_slopes(name, param):
    """The diagonal of dH/dx in the eigenbasis is the slope dE/dx of the energies."""
    qubit = QUBITS[name]()
    count, step = 5, 1e-5
    derivative = getattr(qubit, f"d_hamiltonian_d_{param}")(
        energy_esys=qubit.eigensys(evals_count=count)
    )
    value = getattr(qubit, param)
    setattr(qubit, param, value + step)
    upper = qubit.eigenvals(evals_count=count)
    setattr(qubit, param, value - step)
    lower = qubit.eigenvals(evals_count=count)
    slopes = (upper - lower) / (2 * step)
    assert derivative.shape == (count, count)
    np.testing.assert_allclose(np.diag(derivative).real, slopes, rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("name", ["Transmon", "ZeroPi"])
def test_d_hamiltonian_d_ng_native_basis(name):
    """The Hamiltonian is quadratic in ng, so a centered difference is exact."""
    qubit = QUBITS[name]()
    derivative = qubit.d_hamiltonian_d_ng()
    ng = qubit.ng
    qubit.ng = ng + 0.5
    upper = qubit.hamiltonian()
    qubit.ng = ng - 0.5
    lower = qubit.hamiltonian()
    assert abs(derivative - (upper - lower)).max() < 1e-10
