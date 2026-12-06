# test_transmon.py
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

from scqubits import Transmon
from scqubits.tests.conftest import StandardTests


@pytest.mark.parametrize("ncut", [0, 2])
def test_inherited_eigensys_phase_option(ncut):
    qbt = Transmon(EJ=1.0, EC=1.0, ng=0.0, ncut=ncut)
    dim = qbt.hilbertdim()
    evals = np.array([1.0])
    vector = np.ones((dim, 1)) / np.sqrt(dim)
    raw = 1j * vector
    calls = []

    def solver(hamiltonian, count):
        calls.append(count)
        return evals, raw

    qbt.esys_method = solver
    assert qbt.eigensys(1)[1] is raw
    assert qbt.eigensys(1, standardize_phase=False)[1] is raw
    energies, states = qbt.eigensys(1, standardize_phase=True)
    assert energies is evals
    np.testing.assert_allclose(states, vector, atol=1e-15)
    np.testing.assert_array_equal(raw, 1j * vector)
    assert calls == [1, 1, 1]


@pytest.mark.usefixtures("num_cpus", "io_type")
class TestTransmon(StandardTests):
    @classmethod
    def setup_class(cls):
        cls.qbt = None
        cls.qbt_type = Transmon
        cls.file_str = "transmon"
        cls.op1_str = "n_operator"
        cls.op2_str = "n_operator"
        cls.param_name = "ng"
        cls.param_list = np.linspace(-1, 1, 100)

    def test_plot_n_wavefunction(self):
        self.qbt = Transmon(EJ=1.0, EC=1.0, ng=0.0, ncut=10)
        self.qbt.plot_n_wavefunction(esys=None, which=1, mode="real")
