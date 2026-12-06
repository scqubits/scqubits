# test_zeropi.py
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

from unittest.mock import patch

import numpy as np
import pytest

import scqubits as scq

from scqubits import ZeroPi
from scqubits.tests.conftest import StandardTests
from scqubits.core.storage import SpectrumData


@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize("as_data", [False, True])
def test_eigensys_phase_option(tmp_path, save, as_data):
    params = ZeroPi.default_params()
    z = ZeroPi(**params, grid=scq.Grid1d(-25, 25, 20))
    evals, u = z.eigensys(2)
    original = u.copy()
    z.esys_method = lambda *args, **kwargs: (evals, u)
    np.testing.assert_array_equal(z.eigensys(2)[1], original)
    ref = z.eigensys(2, standardize_phase=True)[1]
    rotated = u * np.array([1j, -1j])
    # Patch the default solve for IO cases: don't serialize a local lambda.
    z.esys_method = None
    filename = str(tmp_path / "spectrum.hdf5") if save else None
    with patch.object(z, "_esys_calc", return_value=(evals, rotated)) as solve:
        result = z.eigensys(2, filename, as_data, standardize_phase=True)
        solve.assert_called_once_with(2)
    assert isinstance(result, SpectrumData) == as_data
    actual = result.state_table if as_data else result[1]
    np.testing.assert_allclose(actual, ref, atol=1e-12)
    if save:
        np.testing.assert_array_equal(
            SpectrumData.create_from_file(filename).state_table, actual
        )
    np.testing.assert_array_equal(u, original)


class TestZeroPi(StandardTests):
    @classmethod
    def setup_class(cls):
        cls.qbt = None
        cls.qbt_type = ZeroPi
        cls.file_str = "zeropi"
        cls.grid = scq.Grid1d(1, 2, 3)
        cls.op1_str = "n_theta_operator"
        cls.op2_str = "i_d_dphi_operator"
        cls.param_name = "flux"
        cls.param_list = np.linspace(0, 0.5, 15)
