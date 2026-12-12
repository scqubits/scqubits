# test_noise.py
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

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy as sp

from scipy.sparse import csc_matrix

import scqubits.settings

from scqubits import (
    Cos2PhiQubit,
    Fluxonium,
    FluxQubit,
    Grid1d,
    Transmon,
    TunableTransmon,
    ZeroPi,
)
from scqubits.core.noise import calc_therm_ratio, convert_eV_to_Hz

# WE do not need a warning during testing
scqubits.settings.T1_DEFAULT_WARNING = False

data = {
    "Transmon": np.array(
        [
            1.33428506e07,
            3.77005675e00,
            2.16683864e06,
            5.02320540e02,
            2.16683864e06,
            3.77005240e00,
        ]
    ),
    "TunableTransmon": np.array(
        [
            2.03732888e04,
            1.60438006e06,
            9.42324266e05,
            1.50547341e04,
            np.inf,
            1.86529682e-01,
            1.50547341e04,
            1.19075232e04,
        ]
    ),
    "Fluxonium": np.array(
        [
            4.32535846e06,
            np.inf,
            5.48954061e06,
            8.71690601e02,
            1.09436102e08,
            5.18435915e06,
            np.inf,
            2.60287723e06,
            2.36244752e06,
        ]
    ),
    "FluxQubit": np.array(
        [
            44697811.55376147,
            44697796.19976752,
            1822725.05439264,
            1685277.68169804,
            66760.19238822,
            np.inf,
            61859.237880050845,
        ]
    ),
    "ZeroPi": np.array(
        [3806664.01882053, 41202847.68864658, np.inf, np.inf, np.inf, 3484716.71474053]
    ),
    "Cos2PhiQubit": np.array(
        [
            138385704.8120299,
            np.inf,
            np.inf,
            1252199267.3149421,
            1273137.1296252932,
            422898419.10840535,
            1268030.4864707834,
            2490421.4209534894,
        ]
    ),
}


def calc_coherence(qubit, noise_methods=None):
    if noise_methods is None:
        noise_methods = qubit.supported_noise_channels() + [
            "t1_effective",
            "t2_effective",
        ]

    def cap_coherence(time):
        return np.inf if time > 1e14 else time

    return np.array([cap_coherence(getattr(qubit, m)()) for m in noise_methods])


def compare_coherence_to_reference(qubit, qubit_name):
    noise = calc_coherence(qubit)
    print(
        "comparison:\n", [(noise[i], data[qubit_name][i]) for i, _ in enumerate(noise)]
    )
    return np.allclose(noise, data[qubit_name], equal_nan=True)


class TestNoise:
    def test_Transmon(self):
        qubit = Transmon(EJ=0.5, EC=12.0, ng=0.3, ncut=150)
        assert compare_coherence_to_reference(qubit, "Transmon")

    def test_TunableTransmon(self):
        qubit = TunableTransmon(EJmax=20.0, EC=0.5, d=0.00, flux=0.04, ng=0.3, ncut=150)
        assert compare_coherence_to_reference(qubit, "TunableTransmon")

    def test_Fluxonium(self):
        qubit = Fluxonium(EJ=8.9, EC=2.5, EL=0.5, cutoff=150, flux=0.5)
        assert compare_coherence_to_reference(qubit, "Fluxonium")

    def test_FluxQubit(self):
        RATIO = 60.0
        ALPHA = 0.8
        qubit = FluxQubit(
            EJ1=1.0,
            EJ2=1.0,
            EJ3=ALPHA * 1.0,
            ECJ1=1.0 / RATIO,
            ECJ2=1.0 / RATIO,
            ECJ3=1.0 / ALPHA / RATIO,
            ECg1=50.0 / RATIO,
            ECg2=50.0 / RATIO,
            ng1=0.0,
            ng2=0.0,
            flux=0.4,
            ncut=10,
        )
        assert compare_coherence_to_reference(qubit, "FluxQubit")

    def test_ZeroPi(self):
        phi_grid = Grid1d(-6 * np.pi, 6 * np.pi, 200)
        EJ_CONST = 1 / 3.95  # note that EJ and ECJ are interrelated
        qubit = ZeroPi(
            grid=phi_grid,
            EJ=EJ_CONST,
            EL=10.0 ** (-2),
            ECJ=1 / (8.0 * EJ_CONST),
            EC=None,
            ECS=10.0 ** (-3),
            ng=0.1,
            flux=0.23,
            ncut=30,
        )
        assert compare_coherence_to_reference(qubit, "ZeroPi")

    def test_Cos2PhiQubit(self):
        qubit = Cos2PhiQubit(
            EJ=15.0,
            ECJ=2.0,
            EL=1.0,
            EC=0.04,
            dCJ=0.0,
            dL=0.6,
            dEJ=0.0,
            flux=0.5,
            ng=0.0,
            ncut=7,
            zeta_cut=30,
            phi_cut=7,
        )
        assert compare_coherence_to_reference(qubit, "Cos2PhiQubit")


@pytest.fixture
def transmon():
    return Transmon(EJ=0.5, EC=12.0, ng=0.3, ncut=150)


@pytest.fixture
def tunable_transmon():
    return TunableTransmon(EJmax=20.0, EC=0.5, d=0.00, flux=0.04, ng=0.3, ncut=150)


@pytest.fixture
def flux_sweep(tunable_transmon):
    flux = np.array([0.02, 0.06])
    spectrum = tunable_transmon.get_spectrum_vs_paramvals(
        "flux", flux, evals_count=2, get_eigenstates=True, num_cpus=1
    )
    rates = np.array(
        [
            tunable_transmon.t1_capacitive(esys=(energies, states), get_rate=True)
            for energies, states in zip(spectrum.energy_table, spectrum.state_table)
        ]
    )
    return flux, spectrum, rates


@pytest.fixture
def cos2phi_qubit():
    return Cos2PhiQubit(
        EJ=15.0,
        ECJ=2.0,
        EC=0.04,
        EL=1.0,
        dCJ=0.05,
        dL=0.08,
        dEJ=0.02,
        flux=0.2,
        ng=0.1,
        ncut=4,
        zeta_cut=15,
        phi_cut=4,
    )


class TestNoiseHelpers:
    """Unit tests for module-level helper functions in noise.py."""

    def test_calc_therm_ratio_standard_units(self):
        omega = 2 * np.pi * 5e9
        T = 0.020
        expected = sp.constants.hbar * omega / (sp.constants.k * T)
        assert np.isclose(
            calc_therm_ratio(omega, T, omega_in_standard_units=True), expected
        )

    def test_calc_therm_ratio_system_units(self):
        omega_sys = 2 * np.pi * 5.0
        T = 0.020
        direct = calc_therm_ratio(2 * np.pi * 5e9, T, omega_in_standard_units=True)
        assert np.isclose(calc_therm_ratio(omega_sys, T), direct)

    def test_convert_eV_to_Hz(self):
        expected = sp.constants.e / sp.constants.h
        assert np.isclose(convert_eV_to_Hz(1.0), expected)
        assert np.isclose(convert_eV_to_Hz(0.0), 0.0)


class TestNoiseBranches:
    @pytest.mark.parametrize(
        "channel",
        [
            "tphi_1_over_f_cc",
            "tphi_1_over_f_ng",
            "t1_capacitive",
            "t1_charge_impedance",
        ],
    )
    def test_get_rate_is_reciprocal(self, transmon, channel):
        time = getattr(transmon, channel)(get_rate=False)
        rate = getattr(transmon, channel)(get_rate=True)
        assert np.isclose(rate * time, 1.0)

    @pytest.mark.parametrize(
        "channel",
        [
            "tphi_1_over_f_cc",
            "tphi_1_over_f_ng",
            "t1_capacitive",
            "t1_charge_impedance",
        ],
    )
    def test_explicit_esys_matches_default_esys(self, transmon, channel):
        esys = transmon.eigensys(evals_count=4)
        default = getattr(transmon, channel)()
        explicit = getattr(transmon, channel)(esys=esys)
        assert np.isclose(default, explicit)

    def test_unsupported_channel_raises(self, transmon):
        with pytest.raises(RuntimeError, match="not supported"):
            transmon.tphi_1_over_f_flux()

    def test_tphi_1_over_f_rejects_equal_or_negative_indices(self, transmon):
        esys = transmon.eigensys(evals_count=2)
        noise_op = np.eye(transmon.hilbertdim())
        with pytest.raises(ValueError, match="must be different"):
            transmon.tphi_1_over_f(A_noise=1e-6, i=0, j=0, noise_op=noise_op, esys=esys)
        with pytest.raises(ValueError, match="must be different"):
            transmon.tphi_1_over_f(
                A_noise=1e-6, i=-1, j=1, noise_op=noise_op, esys=esys
            )

    @pytest.mark.parametrize("source", ["flux", "ng", "cc"])
    def test_tphi_warns_on_ignored_amplitude(self, tunable_transmon, source):
        channel = getattr(tunable_transmon, f"tphi_1_over_f_{source}")
        esys = tunable_transmon.eigensys(evals_count=2)
        key = f"A_{source}"
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            default = channel(esys=esys, get_rate=True)
            assert channel(A_noise=0, esys=esys) == np.inf
        assert default > 0
        with pytest.warns(UserWarning, match=rf"{key}.*A_noise") as caught:
            rate = channel(esys=esys, get_rate=True, **{key: 0})
        assert len(caught) == 1
        assert rate == default

    def test_t2_warns_once_for_multiple_ignored_amplitudes(self, tunable_transmon):
        esys = tunable_transmon.eigensys(evals_count=2)
        expected = tunable_transmon.tphi_1_over_f_flux(
            A_noise=2e-6, esys=esys, get_rate=True
        )
        options = dict(A_noise=2e-6, A_flux=3e-6, A_cc=0)
        with pytest.warns(UserWarning, match="A_cc.*A_flux.*A_noise") as caught:
            rate = tunable_transmon.t2_effective(
                noise_channels=[("tphi_1_over_f_flux", options)],
                esys=esys,
                get_rate=True,
            )
        assert len(caught) == 1
        assert rate == expected
        assert options == dict(A_noise=2e-6, A_flux=3e-6, A_cc=0)

    def test_t1_effective_equals_sum_of_rates(self, transmon):
        t1_channels = [
            c for c in transmon.effective_noise_channels() if c.startswith("t1")
        ]
        esys = transmon.eigensys(evals_count=3)
        individual_rates = [
            getattr(transmon, c)(esys=esys, get_rate=True) for c in t1_channels
        ]
        expected_rate = sum(individual_rates)
        actual_rate = transmon.t1_effective(esys=esys, get_rate=True)
        assert np.isclose(actual_rate, expected_rate)

    def test_t2_effective_sums_tphi_rates_and_halved_t1_rates(self, transmon):
        channels = transmon.effective_noise_channels()
        esys = transmon.eigensys(evals_count=3)
        expected_rate = 0.0
        for channel in channels:
            rate_k = getattr(transmon, channel)(esys=esys, get_rate=True)
            expected_rate += 0.5 * rate_k if channel.startswith("t1") else rate_k
        actual_rate = transmon.t2_effective(esys=esys, get_rate=True)
        assert np.isclose(actual_rate, expected_rate)

    def test_t1_effective_rejects_tphi_channel(self, transmon):
        with pytest.raises(ValueError, match="Only t1 channels"):
            transmon.t1_effective(noise_channels=["tphi_1_over_f_cc"])

    def test_t1_effective_string_channel_equals_one_element_list(self, transmon):
        esys = transmon.eigensys(evals_count=3)
        from_str = transmon.t1_effective(
            noise_channels="t1_capacitive", esys=esys, get_rate=True
        )
        from_list = transmon.t1_effective(
            noise_channels=["t1_capacitive"], esys=esys, get_rate=True
        )
        assert np.isclose(from_str, from_list)

    def test_effective_rate_rejects_invalid_channel_type(self, transmon):
        esys = transmon.eigensys(evals_count=3)
        with pytest.raises(ValueError, match="noise_channels"):
            transmon._effective_rate(
                noise_channels=[123],
                common_noise_options={},
                esys=esys,
                noise_type="t1",
            )

    def test_tphi_1_over_f_dense_vs_sparse_noise_op(self, transmon):
        esys = transmon.eigensys(evals_count=3)
        dense_op = np.eye(transmon.hilbertdim()) * 0.3
        sparse_op = csc_matrix(dense_op)
        rate_dense = transmon.tphi_1_over_f(
            A_noise=1e-6, i=0, j=1, noise_op=dense_op, esys=esys, get_rate=True
        )
        rate_sparse = transmon.tphi_1_over_f(
            A_noise=1e-6, i=0, j=1, noise_op=sparse_op, esys=esys, get_rate=True
        )
        assert np.isclose(rate_dense, rate_sparse)

    def test_t1_bidirectional_rate_is_at_least_unidirectional_rate(self, transmon):
        # total=True sums the i->j and j->i spectral-density contributions;
        # total=False keeps only one. The total rate must therefore be >= .
        esys = transmon.eigensys(evals_count=3)
        rate_bidirectional = transmon.t1_capacitive(
            i=1, j=0, esys=esys, total=True, get_rate=True
        )
        rate_unidirectional = transmon.t1_capacitive(
            i=1, j=0, esys=esys, total=False, get_rate=True
        )
        assert rate_bidirectional >= rate_unidirectional
        assert rate_bidirectional > 0 and rate_unidirectional > 0

    def test_t1_effective_rejects_unrecognized_keyword(self, transmon):
        # A bare i/j is accepted by every per-channel method, so a caller reaches
        # for it here too. It must not be swallowed: the transition indices belong
        # in common_noise_options, and anything else is a mistake worth raising on.
        with pytest.raises(TypeError):
            transmon.t1_effective(i=2, j=1)

    def test_t1_effective_higher_levels_directionality_and_autosizing(
        self, tunable_transmon
    ):
        # On 3 <-> 1, both effective t1 channels (t1_capacitive and
        # t1_flux_bias_line) contribute visibly; T=1.0 K gives an ~0.49
        # Boltzmann ratio so upward/downward and total=False/True separate cleanly.
        T = 1.0
        esys = tunable_transmon.eigensys(evals_count=5)
        evals = esys[0]
        t1_channels = [
            c for c in tunable_transmon.effective_noise_channels() if c.startswith("t1")
        ]
        assert len(t1_channels) >= 2

        expected_down = sum(
            getattr(tunable_transmon, c)(
                i=3, j=1, T=T, total=False, esys=esys, get_rate=True
            )
            for c in t1_channels
        )
        expected_up = sum(
            getattr(tunable_transmon, c)(
                i=1, j=3, T=T, total=False, esys=esys, get_rate=True
            )
            for c in t1_channels
        )

        # Call with esys=None to verify auto-sizing for both i > j and j > i.
        rate_default = tunable_transmon.t1_effective(esys=esys, get_rate=True)
        rate_down_explicit = tunable_transmon.t1_effective(
            common_noise_options={"i": 3, "j": 1, "T": T, "total": False},
            esys=esys,
            get_rate=True,
        )
        rate_down = tunable_transmon.t1_effective(
            common_noise_options={"i": 3, "j": 1, "T": T, "total": False},
            get_rate=True,
        )
        rate_up = tunable_transmon.t1_effective(
            common_noise_options={"i": 1, "j": 3, "T": T, "total": False},
            get_rate=True,
        )
        rate_total_31 = tunable_transmon.t1_effective(
            common_noise_options={"i": 3, "j": 1, "T": T, "total": True},
            get_rate=True,
        )
        rate_total_13 = tunable_transmon.t1_effective(
            common_noise_options={"i": 1, "j": 3, "T": T, "total": True},
            get_rate=True,
        )
        time_down = tunable_transmon.t1_effective(
            common_noise_options={"i": 3, "j": 1, "T": T, "total": False},
            get_rate=False,
        )

        boltzmann = np.exp(-calc_therm_ratio(2 * np.pi * (evals[3] - evals[1]), T))
        assert expected_down > 0 and expected_up > 0
        assert not np.isclose(rate_default, rate_down, rtol=1e-3, atol=0)
        assert np.isclose(rate_down_explicit, expected_down, rtol=1e-10, atol=0)
        assert np.isclose(rate_down, expected_down, rtol=1e-10, atol=0)
        assert np.isclose(rate_up, expected_up, rtol=1e-10, atol=0)
        assert np.isclose(rate_up / rate_down, boltzmann, rtol=1e-10, atol=0)
        assert np.isclose(rate_down + rate_up, rate_total_31, rtol=1e-10, atol=0)
        assert np.isclose(rate_total_31, rate_total_13, rtol=1e-10, atol=0)
        assert np.isclose(rate_down * time_down, 1.0, rtol=1e-10, atol=0)

    def test_t1_effective_tuple_overrides_common_options_and_autosizes_esys(
        self, tunable_transmon
    ):
        # common_opts only needs evals_count=3 (max_level=2), while the tuple
        # channel needs evals_count=4 (j=3), overrides i/j/total, and inherits T.
        common_opts = {"i": 2, "j": 0, "T": 1.0, "total": False}
        common_opts_snapshot = common_opts.copy()
        tuple_opts = {"i": 0, "j": 3, "total": True}
        tuple_opts_snapshot = tuple_opts.copy()

        actual = tunable_transmon.t1_effective(
            noise_channels=["t1_flux_bias_line", ("t1_capacitive", tuple_opts)],
            common_noise_options=common_opts,
            get_rate=True,
        )
        esys = tunable_transmon.eigensys(evals_count=5)
        rate_flx = tunable_transmon.t1_flux_bias_line(
            i=2, j=0, T=1.0, total=False, esys=esys, get_rate=True
        )
        rate_cap = tunable_transmon.t1_capacitive(
            i=0, j=3, T=1.0, total=True, esys=esys, get_rate=True
        )
        rate_cap_without_override = tunable_transmon.t1_capacitive(
            i=2, j=0, T=1.0, total=False, esys=esys, get_rate=True
        )

        assert rate_flx > 0 and rate_cap > 0
        assert not np.isclose(rate_cap, rate_cap_without_override, rtol=1e-2, atol=0)
        assert np.isclose(actual, rate_flx + rate_cap, rtol=1e-10, atol=0)
        assert common_opts == common_opts_snapshot
        assert tuple_opts == tuple_opts_snapshot

    def test_t2_effective_higher_levels_and_rejects_unrecognized_keyword(
        self, tunable_transmon
    ):
        with pytest.raises(TypeError):
            tunable_transmon.t2_effective(i=2, j=1)

        opts = {"i": 2, "j": 1, "T": 1.0, "total": False}
        esys = tunable_transmon.eigensys(evals_count=5)
        expected = 0.0
        for channel in tunable_transmon.effective_noise_channels():
            if channel.startswith("t1"):
                expected += 0.5 * getattr(tunable_transmon, channel)(
                    esys=esys, get_rate=True, **opts
                )
            else:
                expected += getattr(tunable_transmon, channel)(
                    i=opts["i"], j=opts["j"], esys=esys, get_rate=True
                )

        # Call with esys=None to verify auto-sizing from common_noise_options
        # (evals_count >= 3) and from per-channel tuple options (evals_count >= 4).
        actual = tunable_transmon.t2_effective(common_noise_options=opts, get_rate=True)
        actual_total = tunable_transmon.t2_effective(
            common_noise_options={**opts, "total": True}, get_rate=True
        )
        actual_time = tunable_transmon.t2_effective(
            common_noise_options=opts, get_rate=False
        )
        actual_mixed = tunable_transmon.t2_effective(
            noise_channels=[("tphi_1_over_f_flux", {"i": 3, "j": 1}), "t1_capacitive"],
            common_noise_options=opts,
            get_rate=True,
        )
        expected_mixed = tunable_transmon.tphi_1_over_f_flux(
            i=3, j=1, esys=esys, get_rate=True
        ) + 0.5 * tunable_transmon.t1_capacitive(esys=esys, get_rate=True, **opts)

        assert expected > 0
        assert not np.isclose(actual, actual_total, rtol=1e-2, atol=0)
        assert np.isclose(actual, expected, rtol=1e-10, atol=0)
        assert np.isclose(actual * actual_time, 1.0, rtol=1e-10, atol=0)
        assert np.isclose(actual_mixed, expected_mixed, rtol=1e-10, atol=0)

    @pytest.mark.parametrize(
        "plot_method",
        [
            "plot_coherence_vs_paramvals",
            "plot_t1_effective_vs_paramvals",
            "plot_t2_effective_vs_paramvals",
        ],
    )
    @pytest.mark.parametrize("precomputed", [False, True])
    def test_noise_plot_restores_flux_on_error(
        self, tunable_transmon, plot_method, precomputed
    ):
        original_flux = tunable_transmon.flux
        flux = np.array([0.0, 0.1, 0.2])
        spectrum = None
        if precomputed:
            spectrum = tunable_transmon.get_spectrum_vs_paramvals(
                "flux", flux, evals_count=2, get_eigenstates=True, num_cpus=1
            )

        def quality_factor(omega, T):
            if tunable_transmon.flux == 0.1:
                raise RuntimeError("Quality factor unavailable")
            return 1e6

        fig, ax = plt.subplots()
        try:
            with pytest.raises(RuntimeError, match="Quality factor unavailable"):
                getattr(tunable_transmon, plot_method)(
                    "flux",
                    flux,
                    noise_channels=[("t1_capacitive", {"Q_cap": quality_factor})],
                    spectrum_data=spectrum,
                    num_cpus=1,
                    fig_ax=(fig, ax),
                )
            assert tunable_transmon.flux == original_flux
        finally:
            plt.close(fig)

    @pytest.mark.parametrize(
        "direct, common, expected_rate, conflict",
        [
            (None, None, False, False),
            (None, True, True, False),
            (True, None, True, False),
            (True, True, True, False),
            (True, False, True, True),
            (False, True, False, True),
        ],
    )
    def test_plot_coherence_get_rate_precedence(
        self, tunable_transmon, flux_sweep, direct, common, expected_rate, conflict
    ):
        flux, spectrum, rates = flux_sweep
        options = {} if common is None else {"get_rate": common}
        original = options.copy()
        kwargs = {} if direct is None else {"get_rate": direct}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, ax = tunable_transmon.plot_coherence_vs_paramvals(
                "flux", flux, "t1_capacitive", options, spectrum, **kwargs
            )
        try:
            messages = [w for w in caught if "get_rate" in str(w.message)]
            assert len(messages) == int(conflict)
            if conflict:
                assert messages[0].category is UserWarning
                assert messages[0].filename == __file__
            assert options == original
            np.testing.assert_allclose(
                ax.lines[0].get_ydata(),
                rates if expected_rate else 1 / rates,
                rtol=1e-10,
            )
            assert ax.get_ylabel() == (
                "" if expected_rate else scqubits.get_units_time_label()
            )
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("direct", [True, False])
    def test_plot_coherence_channel_get_rate(
        self, tunable_transmon, flux_sweep, direct
    ):
        flux, spectrum, rates = flux_sweep
        override = {"get_rate": not direct}
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*get_rate.*")
            fig, axes = tunable_transmon.plot_coherence_vs_paramvals(
                "flux",
                flux,
                [("t1_capacitive", override), "t1_capacitive"],
                spectrum_data=spectrum,
                get_rate=direct,
            )
        try:
            assert override == {"get_rate": not direct}
            time_ax, rate_ax = axes if direct else axes[::-1]
            np.testing.assert_allclose(
                time_ax.lines[0].get_ydata(), 1 / rates, rtol=1e-10
            )
            np.testing.assert_allclose(rate_ax.lines[0].get_ydata(), rates, rtol=1e-10)
            assert time_ax.get_ylabel() == scqubits.get_units_time_label()
            assert rate_ax.get_ylabel() == ""
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("get_rate", [True, False])
    def test_plot_coherence_subdominant_channel(
        self, tunable_transmon, flux_sweep, get_rate, monkeypatch
    ):
        flux, spectrum, _ = flux_sweep

        def channel(*, esys, get_rate, rate):
            rate *= 1 + tunable_transmon.flux
            return rate if get_rate else 1 / rate

        monkeypatch.setattr(tunable_transmon, "t1_capacitive", channel)
        fig, axes = tunable_transmon.plot_coherence_vs_paramvals(
            "flux",
            flux,
            [("t1_capacitive", {"rate": r}) for r in (1e-13, 1e13)],
            common_noise_options={"get_rate": get_rate},
            spectrum_data=spectrum,
            scale=100,
            ylabel="custom",
        )
        try:
            for ax, rate in zip(axes, (1e-13, 1e13)):
                assert ax.get_ylabel() == "custom"
                rates = rate * (1 + flux)
                np.testing.assert_allclose(
                    ax.lines[0].get_ydata(), 100 * (rates if get_rate else 1 / rates)
                )
            assert len(axes[0].artists) == 1
            assert not axes[1].artists
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("method", ["t1_effective", "t2_effective"])
    @pytest.mark.parametrize("nested", ["common", "channel", "both"])
    def test_effective_ignores_nested_get_rate_once(
        self, tunable_transmon, flux_sweep, method, nested
    ):
        flux, spectrum, rates = flux_sweep
        if method == "t2_effective":
            rates = rates / 2
        common = {} if nested == "channel" else {"get_rate": True}
        channel = {} if nested == "common" else {"get_rate": False}
        original = common.copy(), channel.copy()
        options = dict(
            common_noise_options=common, noise_channels=[("t1_capacitive", channel)]
        )
        esys = spectrum.energy_table[0], spectrum.state_table[0]
        with pytest.warns(UserWarning, match="get_rate.*directly") as caught:
            time = getattr(tunable_transmon, method)(esys=esys, **options)
        assert len(caught) == 1 and caught[0].filename == __file__
        assert np.isclose(time, 1 / rates[0], rtol=1e-10, atol=0)

        plot = getattr(tunable_transmon, f"plot_{method}_vs_paramvals")
        with pytest.warns(UserWarning, match="get_rate.*directly") as caught:
            fig, ax = plot(
                "flux", flux, spectrum_data=spectrum, get_rate=True, **options
            )
        try:
            assert len(caught) == 1 and caught[0].filename == __file__
            np.testing.assert_allclose(ax.lines[0].get_ydata(), rates, rtol=1e-10)
            assert (common, channel) == original
        finally:
            plt.close(fig)

    @pytest.mark.parametrize(
        "plot_method, calc_method",
        [
            ("plot_t1_effective_vs_paramvals", "t1_effective"),
            ("plot_t2_effective_vs_paramvals", "t2_effective"),
        ],
    )
    def test_plot_effective_vs_paramvals_respects_get_rate(
        self, tunable_transmon, plot_method, calc_method
    ):
        orig_flux = tunable_transmon.flux
        param_vals = np.array([0.02, 0.04, 0.06])
        spectrum_data = tunable_transmon.get_spectrum_vs_paramvals(
            "flux",
            param_vals,
            evals_count=3,
            subtract_ground=True,
            get_eigenstates=True,
            num_cpus=1,
        )
        expected_times = np.array(
            [
                getattr(tunable_transmon.set_and_return("flux", val), calc_method)(
                    esys=(
                        spectrum_data.energy_table[idx, :],
                        spectrum_data.state_table[idx],
                    ),
                    get_rate=False,
                )
                for idx, val in enumerate(param_vals)
            ]
        )
        expected_rates = np.array(
            [
                getattr(tunable_transmon.set_and_return("flux", val), calc_method)(
                    esys=(
                        spectrum_data.energy_table[idx, :],
                        spectrum_data.state_table[idx],
                    ),
                    get_rate=True,
                )
                for idx, val in enumerate(param_vals)
            ]
        )
        tunable_transmon.flux = orig_flux

        fig_time, ax_time = getattr(tunable_transmon, plot_method)(
            "flux",
            param_vals,
            spectrum_data=spectrum_data,
            get_rate=False,
            num_cpus=1,
        )
        fig_rate, ax_rate = getattr(tunable_transmon, plot_method)(
            "flux",
            param_vals,
            spectrum_data=spectrum_data,
            get_rate=True,
            num_cpus=1,
        )
        try:
            y_time = ax_time.get_lines()[0].get_ydata()
            y_rate = ax_rate.get_lines()[0].get_ydata()
            assert np.allclose(y_time, expected_times, rtol=1e-10, atol=0)
            assert np.allclose(y_rate, expected_rates, rtol=1e-10, atol=0)
            assert np.allclose(y_time * y_rate, 1.0, rtol=1e-10, atol=0)
            assert ax_time.get_ylabel() == scqubits.get_units_time_label()
            assert ax_rate.get_ylabel() == ""
            assert tunable_transmon.flux == orig_flux
        finally:
            plt.close(fig_time)
            plt.close(fig_rate)

    @pytest.mark.parametrize(
        "channel",
        ["t1_inductive", "t1_capacitive", "t1_purcell"],
    )
    def test_cos2phi_t1_channels_respect_temperature(self, cos2phi_qubit, channel):
        T = 0.5
        esys = cos2phi_qubit.eigensys(evals_count=3)
        evals = esys[0]
        method = getattr(cos2phi_qubit, channel)

        rate_default_T = method(i=1, j=0, total=False, esys=esys, get_rate=True)
        rate_down = method(i=1, j=0, T=T, total=False, esys=esys, get_rate=True)
        rate_up = method(i=0, j=1, T=T, total=False, esys=esys, get_rate=True)
        rate_total = method(i=1, j=0, T=T, total=True, esys=esys, get_rate=True)

        boltzmann = np.exp(-calc_therm_ratio(2 * np.pi * (evals[1] - evals[0]), T))
        assert rate_down > 0 and rate_up > 0
        assert not np.isclose(rate_down, rate_default_T, rtol=1e-2, atol=0)
        assert np.isclose(rate_up / rate_down, boltzmann, rtol=1e-10, atol=0)
        assert np.isclose(rate_down + rate_up, rate_total, rtol=1e-10, atol=0)

    @pytest.mark.parametrize(
        "channel, q_param",
        [
            ("t1_inductive", "Q_ind"),
            ("t1_capacitive", "Q_cap"),
            ("t1_purcell", "Q_cap"),
        ],
    )
    def test_cos2phi_t1_zero_rate_returns_inf_without_warning(
        self, cos2phi_qubit, channel, q_param
    ):
        esys = cos2phi_qubit.eigensys(evals_count=3)
        method = getattr(cos2phi_qubit, channel)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            rate = method(**{q_param: np.inf}, esys=esys, get_rate=True)
            time = method(**{q_param: np.inf}, esys=esys, get_rate=False)
        assert rate == 0.0
        assert time == np.inf
