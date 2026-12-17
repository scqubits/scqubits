# test_circuit.py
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

import os

import numpy as np
import pytest
import qutip as qt

import scqubits as scq

from scqubits.io_utils.fileio import read

TESTDIR, _ = os.path.split(scq.__file__)
TESTDIR = os.path.join(TESTDIR, "tests", "")
DATADIR = os.path.join(TESTDIR, "data", "")

# Tests below exercise the legacy ``from_file`` flag and ``Circuit.from_yaml``.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.mark.usefixtures("num_cpus")
class TestCircuit:
    @staticmethod
    def test_discretized_phi_basis_choice():
        import sympy as sm

        hamiltonian = sm.parse_expr("0.5*n1**2 + 0.5*θ1**2 + cos(θ1)")
        circ = scq.Circuit(
            input_string=None,
            symbolic_hamiltonian=hamiltonian,
            var_categories={"extended": [1]},
            ext_basis="discretized-phi",
        )
        circ.cutoff_ext_1 = 9
        circ.set_discretized_phi_range((1,), 2)

        grid = circ.discretized_grids_dict_for_vars()[1]
        assert grid.pt_count == 2 * 2 * 9 + 1
        assert np.isclose(grid.grid_spacing(), 2 * np.pi / 9)
        assert circ.hilbertdim() == grid.pt_count
        assert np.all(np.isfinite(circ.eigenvals(evals_count=3)))

    @staticmethod
    def test_discretized_charge_basis_and_range_setter():
        import sympy as sm

        hamiltonian = sm.parse_expr("0.5*n1**2 + 0.5*θ1**2 + cos(θ1)")
        circ = scq.Circuit(
            input_string=None,
            symbolic_hamiltonian=hamiltonian,
            var_categories={"extended": [1]},
            ext_basis="discretized-charge",
        )
        assert circ.discretized_charge_range[1] == 5
        circ.cutoff_ext_1 = 9
        circ.set_discretized_charge_range((1,), 4)

        grid = circ.discretized_grids_dict_for_vars()[1]
        assert grid.pt_count == 2 * 4 * 9 + 1
        assert np.allclose(grid.make_linspace(), np.linspace(-4.0, 4.0, 73))
        assert np.isclose(grid.grid_spacing(), 1 / 9)
        assert np.allclose(
            circ.n1_operator().diagonal(), np.linspace(-4.0, 4.0, 73)
        )
        assert np.allclose(
            circ.cos2pin1_operator().diagonal(),
            np.cos(2 * np.pi * grid.make_linspace()),
        )
        phase_operator = circ.θ1_operator()
        assert np.allclose(phase_operator, phase_operator.conj().T)
        assert circ.hilbertdim() == grid.pt_count
        assert np.all(np.isfinite(circ.eigenvals(evals_count=3)))

        with pytest.raises(ValueError, match="positive integer"):
            circ.set_discretized_charge_range((1,), (-4, 4))

    @staticmethod
    def test_exp_i_operator_uses_exact_grid_translations():
        import sympy as sm

        hamiltonian = sm.parse_expr("n1**2 + cos(θ1)")
        var_charge = sm.symbols("n1")
        var_phase = sm.symbols("θ1")
        divisions_per_period = 8

        phi_circ = scq.Circuit(
            input_string=None,
            symbolic_hamiltonian=hamiltonian,
            var_categories={"extended": [1]},
            ext_basis="discretized-phi",
        )
        phi_circ.cutoff_ext_1 = divisions_per_period
        phi_circ.set_discretized_phi_range((1,), 2)
        phi_grid = phi_circ.discretized_grids_dict_for_vars()[1]
        exp_i_2pi_q = phi_circ.exp_i_operator(var_charge, 2 * np.pi)
        if hasattr(exp_i_2pi_q, "toarray"):
            exp_i_2pi_q = exp_i_2pi_q.toarray()
        expected_phi_shift = np.zeros((phi_grid.pt_count, phi_grid.pt_count))
        phi_indices = np.arange(phi_grid.pt_count - divisions_per_period)
        expected_phi_shift[
            phi_indices, phi_indices + divisions_per_period
        ] = 1.0
        assert np.array_equal(exp_i_2pi_q, expected_phi_shift)

        phi_cos_circ = scq.Circuit(
            input_string=None,
            symbolic_hamiltonian=sm.cos(2 * sm.pi * var_charge),
            var_categories={"extended": [1]},
            ext_basis="discretized-phi",
        )
        phi_cos_circ.cutoff_ext_1 = divisions_per_period
        phi_cos_circ.set_discretized_phi_range((1,), 2)
        expected_phi_cos = 0.5 * (
            expected_phi_shift + expected_phi_shift.conj().T
        )
        assert np.allclose(phi_cos_circ.hamiltonian(), expected_phi_cos)

        charge_circ = scq.Circuit(
            input_string=None,
            symbolic_hamiltonian=hamiltonian,
            var_categories={"extended": [1]},
            ext_basis="discretized-charge",
        )
        charge_circ.cutoff_ext_1 = divisions_per_period
        charge_circ.set_discretized_charge_range((1,), 3)
        charge_grid = charge_circ.discretized_grids_dict_for_vars()[1]
        exp_i_phase = charge_circ.exp_i_operator(var_phase, 1.0)
        if hasattr(exp_i_phase, "toarray"):
            exp_i_phase = exp_i_phase.toarray()
        expected_charge_shift = np.zeros(
            (charge_grid.pt_count, charge_grid.pt_count)
        )
        charge_indices = np.arange(divisions_per_period, charge_grid.pt_count)
        expected_charge_shift[
            charge_indices, charge_indices - divisions_per_period
        ] = 1.0
        assert np.array_equal(exp_i_phase, expected_charge_shift)
        expected_charge_hamiltonian = np.diag(charge_grid.make_linspace() ** 2) + 0.5 * (
            expected_charge_shift + expected_charge_shift.conj().T
        )
        assert np.allclose(charge_circ.hamiltonian(), expected_charge_hamiltonian)

    @staticmethod
    def test_symbolic_hamiltonian_requires_mode_categories():
        import sympy as sm

        with pytest.raises(ValueError, match="var_categories must be provided"):
            scq.Circuit(
                input_string=None,
                symbolic_hamiltonian=sm.Symbol("n1") ** 2,
            )

        with pytest.raises(ValueError, match="Unsupported var_categories keys"):
            scq.Circuit(
                input_string=None,
                symbolic_hamiltonian=sm.Symbol("n1") ** 2,
                var_categories={"periodic": [1]},
            )

    @staticmethod
    def test_legacy_extended_charge_symbol_is_normalized():
        import sympy as sm

        circ = scq.Circuit(
            input_string=None,
            symbolic_hamiltonian=sm.Symbol("Q1") ** 2 + sm.Symbol("θ1") ** 2,
            var_categories={"extended": [1]},
            ext_basis="harmonic",
        )
        assert sm.Symbol("Q1") not in circ.hamiltonian_symbolic.free_symbols
        assert sm.Symbol("n1") in circ.hamiltonian_symbolic.free_symbols

    @staticmethod
    def test_symbolic_circuit_uses_n_for_extended_charge():
        import sympy as sm

        circ = scq.Circuit.from_yaml_string(
            "branches:\n- [L, 0, 1, 1]\n- [C, 0, 1, 1]\n",
            ext_basis="harmonic",
        )
        assert circ.var_categories["extended"] == [1]
        assert sm.Symbol("n1") in circ.hamiltonian_symbolic.free_symbols
        assert sm.Symbol("Q1") not in circ.hamiltonian_symbolic.free_symbols

    @pytest.mark.parametrize(
        "EJ, EC, EL, flux",
        [
            pytest.param(8.9, 2.5, 0.5, 0.5, id="standard-half-flux"),
            pytest.param(5.7, 10.0, 0.39, 0.3, id="large-charging-energy"),
            pytest.param(12.0, 1.5, 0.7, 0.25, id="large-josephson-energy"),
        ],
    )
    def test_fluxonium_spectra_converge_across_extended_bases(
        self, EJ, EC, EL, flux
    ):
        fluxonium_yaml = """
        branches:
        - [JJ, 1, 2, EJ=5.7, ECJ=20]
        - [L, 1, 2, EL=0.39]
        - [C, 1, 2, EC=10]
        """
        cutoffs = (16, 24, 32, 48)
        spectra = {}

        for basis in (
            "harmonic",
            "discretized-phi",
            "discretized-charge",
        ):
            circ = scq.Circuit.from_yaml_string(fluxonium_yaml, ext_basis=basis)
            circ.EJ = EJ
            circ.EC = EC
            circ.EL = EL
            circ.Φ1 = flux
            if basis == "discretized-phi":
                circ.set_discretized_phi_range((1,), 3)
            elif basis == "discretized-charge":
                circ.set_discretized_charge_range((1,), 5)

            basis_spectra = []
            for cutoff in cutoffs:
                circ.cutoff_ext_1 = cutoff
                basis_spectra.append(circ.eigenvals(evals_count=4))
            spectra[basis] = np.asarray(basis_spectra)

        for basis_spectra in spectra.values():
            earlier_step = np.max(np.abs(basis_spectra[-2] - basis_spectra[-3]))
            final_step = np.max(np.abs(basis_spectra[-1] - basis_spectra[-2]))
            assert final_step < earlier_step
            assert final_step < 3e-3

        for basis in ("discretized-phi", "discretized-charge"):
            assert np.allclose(
                spectra[basis][-1], spectra["harmonic"][-1], atol=5e-4, rtol=0
            )
    @staticmethod
    def test_sym_lagrangian():
        zp_yaml = """
        # zero-pi circuit
        branches:
        - ["JJ", 1, 2, EJ=10, 20] 
        - ["JJ", 3, 4, EJ, 20]
        - ["L", 2, 3, 0.01]
        - ["L", 4, 1, 0.008]
        - ["C", 1, 3, 0.02]
        - ["C", 2, 4, 0.02]
        """
        REFERENCE = "<bound method Printable.__str__ of EJ*cos(θ1 + θ3) + EJ*cos(1.0*(2πΦ_{1}) + θ1 - 1.0*θ3) + 6.25625*\\dot{θ_1}**2 + 25.0*\\dot{θ_2}**2 + 0.00625*\\dot{θ_3}**2 - 0.036*θ2**2 - 0.004*θ2*θ3 - 0.009*θ3**2>"

        zero_pi = scq.Circuit(zp_yaml, from_file=False, ext_basis="discretized")
        expression_str = str(
            zero_pi.sym_lagrangian(vars_type="new", return_expr=True).doit().__repr__
        )
        assert expression_str == REFERENCE

    @staticmethod
    def test_zero_pi_discretized():
        """Test for symmetric zero-pi in discretized phi basis."""
        zp_yaml = """# zero-pi circuit
        branches:
        - ["JJ", 1, 2, 10, 20]
        - ["JJ", 3, 4, 10, 20]
        - ["L", 2, 3, 0.008]
        - ["L", 4, 1, 0.008]
        - ["C", 1, 3, 0.02]
        - ["C", 2, 4, 0.02]
        """

        circ_d = scq.Circuit(zp_yaml, from_file=False, ext_basis="discretized")
        circ_d.cutoff_n_1 = 30
        circ_d.cutoff_ext_2 = 10
        circ_d.cutoff_ext_3 = 20
        circ_d.configure(system_hierarchy=[[1, 3], [2]], subsystem_trunc_dims=[30, 7])

        sym_zp = circ_d.subsystems[0]
        eigensys = sym_zp.eigensys()
        eigs = eigensys[0]
        eigs_ref = np.array(
            [-3.69141739, -3.69064206, -2.89759655, -2.89676904, -2.77614596, -2.76916193]
        )

        assert np.allclose(eigs, eigs_ref)

    @staticmethod
    def test_discrete_flux_mode_operators():
        """Discrete-flux modes use a 2*pi-spaced phase lattice."""
        import sympy as sm

        n1 = sm.symbols("n1")
        theta1 = sm.symbols("θ1")
        circ = scq.Circuit(
            input_string=None,
            symbolic_hamiltonian=theta1**2 + sm.cos(2 * sm.pi * n1),
            symbolic_param_dict={},
            var_categories={"discrete-flux": [1]},
            initiate_sym_calc=True,
        )
        circ.cutoff_n_1 = 2

        theta = circ.get_operator_by_name("θ1").full()
        assert np.allclose(np.diag(theta), 2 * np.pi * np.arange(-2, 3))
        assert np.allclose(circ.get_operator_by_name("sinθ1").full(), 0)
        assert np.allclose(circ.get_operator_by_name("cosθ1").full(), np.eye(5))
        assert "n1_operator" not in circ.operators_by_name

        translation = np.asarray(circ.exp_i_operator(n1, 2 * np.pi))
        assert np.count_nonzero(translation) == 4
        assert np.allclose(np.diag(translation, k=1), np.ones(4))
        assert np.allclose(
            circ.hamiltonian(),
            np.diag(np.diag(theta) ** 2)
            + 0.5 * (translation + translation.conj().T),
        )
        with pytest.raises(ValueError, match="integer multiple of 2\\*pi"):
            circ.exp_i_operator(n1, np.pi)

        circ.configure(system_hierarchy=[[1]], subsystem_trunc_dims=[3])
        for operator_name in ("θ1", "sinθ1", "cosθ1"):
            assert circ.get_operator_by_name(operator_name).shape == (3, 3)

    @staticmethod
    def test_discrete_flux_rejects_bare_charge():
        """The discrete-flux charge generator is only defined exponentially."""
        import sympy as sm

        with pytest.raises(ValueError, match="Bare charge operators"):
            scq.Circuit(
                input_string=None,
                symbolic_hamiltonian=sm.symbols("n1") ** 2,
                symbolic_param_dict={},
                var_categories={"discrete-flux": [1]},
            )

    @staticmethod
    def test_discrete_charge_charge_exponential_is_diagonal():
        """Charge exponentials remain diagonal in the discrete-charge basis."""
        import sympy as sm

        n1, theta1 = sm.symbols("n1 θ1")
        circ = scq.Circuit(
            input_string=None,
            symbolic_hamiltonian=sm.cos(theta1),
            symbolic_param_dict={},
            var_categories={"discrete-charge": [1]},
        )
        circ.cutoff_n_1 = 2
        exponential = np.asarray(circ.exp_i_operator(n1, np.pi))
        charges = np.arange(-2, 3)
        assert np.allclose(exponential, np.diag(np.exp(1j * np.pi * charges)))

    @staticmethod
    def test_circuit_with_symbolic_hamiltonian():
        """Test for initiating Circuit module with symbolic Hamiltonian."""
        import sympy as sm

        sym_hamiltonian = sm.parse_expr(
            "0.25*θ3**2 + 2.0*n3**2 + 0.790697674419*n2**2 + 0.45*θ2**2 + 7.674418604651*n1**2 + 7.674418604651*ng1**2 - 1.0*cos(θ1) + 0.5*θ2*θ3 + 1.395348837209*n2*n1 + 1.395348837209*n2*ng1 + 15.348837209302*n1*ng1"
        )
        circ = scq.Circuit(
            input_string=None,
            symbolic_hamiltonian=sym_hamiltonian,
            symbolic_param_dict={"ng1": 0},
            var_categories={"discrete-charge": [1], "extended": [2, 3]},
            ext_basis="harmonic",
        )
        circ.cutoff_n_1 = 20
        circ.cutoff_ext_2 = 20
        circ.cutoff_ext_3 = 20
        circ.configure(
            system_hierarchy=[[1], [[2], [3]]],
            subsystem_trunc_dims=[20, [50, [10, 10]]],
        )
        # new_circ.configure(system_hierarchy=[[1], [2, 3]], subsystem_trunc_dims=[20, 30])
        circ.ng1 = 0.5
        eigs = circ.eigenvals()
        eigs_ref = np.array(
            [2.51547879, 3.00329327, 3.5556228, 3.57568727, 4.13233136, 4.29671029]
        )
        assert np.allclose(eigs, eigs_ref)

    @staticmethod
    def test_symbolic_hamiltonian_rejects_transformation_matrix():
        """``transformation_matrix=`` is unsupported on the symbolic-Hamiltonian
        path: ``Circuit.configure`` raises ``ValueError`` rather than
        silently ignoring the kwarg."""
        import sympy as sm

        sym_hamiltonian = sm.parse_expr(
            "0.25*θ3**2 + 2.0*n3**2 + 0.790697674419*n2**2 + 0.45*θ2**2 + 7.674418604651*n1**2 + 7.674418604651*ng1**2 - 1.0*cos(θ1) + 0.5*θ2*θ3 + 1.395348837209*n2*n1 + 1.395348837209*n2*ng1 + 15.348837209302*n1*ng1"
        )
        circ = scq.Circuit(
            input_string=None,
            symbolic_hamiltonian=sym_hamiltonian,
            symbolic_param_dict={"ng1": 0},
            var_categories={"discrete-charge": [1], "extended": [2, 3]},
            ext_basis="harmonic",
        )
        with pytest.raises(ValueError, match="transformation_matrix"):
            circ.configure(
                transformation_matrix=np.array([[1, 0, 0], [0, 1, 0], [0, 1, 1]])
            )

    @staticmethod
    def test_eigenvals_harmonic():
        ref_eigs = np.array(
            [0.0, 0.03559404, 0.05819727, 0.09378676, 4.39927874, 4.43488613]
        )
        inp_yaml = """
        branches:
        - [JJ, 0, 1, 1, 15]
        - [C, 1, 2, 2]
        - [L, 2, 0, 0.4]
        - [C, 2, 0, 0.2]
        - [C, 2, 3, 0.5]
        - [L, 3, 0, 0.5]
        # - [JJ, 3, 0, EJ=0, 1e5]
        """
        circ = scq.Circuit(inp_yaml, from_file=False, ext_basis="discretized")
        circ.configure(
            transformation_matrix=np.array([[1, 0, 0], [0, 1, 0], [0, 1, 1]])
        )
        circ.cutoff_n_1 = 20
        circ.cutoff_ext_2 = 10
        circ.cutoff_ext_3 = 10
        circ.configure(system_hierarchy=[[1], [2, 3]], subsystem_trunc_dims=[20, 30])
        circ.ng1 = 0.5
        eigs = circ.eigenvals()
        generated_eigs = eigs - eigs[0]
        ref_eigs = np.array(
            [0.0, 0.48790869, 1.04058606, 1.06037218, 1.61763356, 1.78158506]
        )
        assert np.allclose(generated_eigs, ref_eigs)

    @staticmethod
    def test_eigenvals_discretized():
        ref_eigs = np.array(
            [0.        , 0.03559394, 0.05819716, 0.09378656, 4.39927561, 4.4348829 ]
        )
        DFC = scq.Circuit(
            DATADIR + "circuit_DFC.yaml",
            ext_basis="discretized",
            initiate_sym_calc=False,
            basis_completion="canonical",
        )

        closure_branches = [DFC.branches[0], DFC.branches[4], DFC.branches[-1]]
        system_hierarchy = [[[1], [3]], [2], [4]]
        subsystem_trunc_dims = [[34, [6, 6]], 6, 6]

        DFC.configure(
            closure_branches=closure_branches,
            system_hierarchy=system_hierarchy,
            subsystem_trunc_dims=subsystem_trunc_dims,
        )

        DFC.Φ1 = 0.5 + 0.01768
        DFC.Φ2 = -0.2662
        DFC.Φ3 = -0.5 + 0.01768

        DFC.cutoff_ext_1 = 110
        DFC.cutoff_ext_2 = 110
        DFC.cutoff_ext_3 = 110
        DFC.cutoff_ext_4 = 110

        eigs = DFC.eigenvals()
        generated_eigs = eigs - eigs[0]
        assert np.allclose(generated_eigs, ref_eigs)

    @staticmethod
    def test_harmonic_oscillator():
        lc_yaml = """# LC circuit
    branches:
    - [L, 0, 1, 1]
    - [C, 0, 2, 2]
    - [L, 0, 3, 4.56]
    - [C, 2, 3, 40]
    - [C, 2, 1, EJ=40]
    - [C, 4, 1, 10]
    - [L, 4, 2, 10]
    """
        circ = scq.Circuit(
            lc_yaml, from_file=False, initiate_sym_calc=True, ext_basis="harmonic"
        )
        circ.EJ = 0.01
        eigs_ref = np.array(
            [
                35.681948467838,
                39.5947893122758,
                43.5076301567135,
                47.4204710011512,
                51.3333118455889,
                55.2461526900266,
            ]
        )
        eigs_test = circ.eigenvals()
        assert np.allclose(eigs_test, eigs_ref)

    @staticmethod
    def test_noisy_circuit(num_cpus):
        yaml_inp = f"""branches:
        - [JJ, 1, 2, EJ=6.8, 1]
        - [L, 1, 2, 0.2]
        """
        circ = scq.Circuit(
            yaml_inp,
            from_file=False,
            ext_basis="harmonic",
            use_dynamic_flux_grouping=True,
        )
        circ.cutoff_ext_1 = 300
        circ.Φ1 = 0.5
        circ.configure(generate_noise_methods=True)
        coherence_times = np.array([circ.t1_effective(), circ.t2_effective()])
        ref = np.array([3319890.8160632304, 5385675.324726781])
        assert np.allclose(coherence_times, ref)

    @staticmethod
    def test_circuit_parametersweep(num_cpus):
        DFC = scq.Circuit(
            DATADIR + "circuit_DFC.yaml",
            ext_basis="discretized",
            initiate_sym_calc=False,
            basis_completion="canonical",
        )

        closure_branches = [DFC.branches[0], DFC.branches[4], DFC.branches[-1]]
        system_hierarchy = [[[1], [3]], [2], [4]]
        subsystem_trunc_dims = [[6, [6, 6]], 6, 6]

        DFC.configure(
            closure_branches=closure_branches,
            system_hierarchy=system_hierarchy,
            subsystem_trunc_dims=subsystem_trunc_dims,
        )

        DFC.Φ1 = 0.5 + 0.01768
        DFC.Φ2 = -0.2662
        DFC.Φ3 = -0.5 + 0.01768

        DFC.cutoff_ext_1 = 40
        DFC.cutoff_ext_2 = 40
        DFC.cutoff_ext_3 = 40
        DFC.cutoff_ext_4 = 40
        DFC.get_spectrum_vs_paramvals("Φ1", np.linspace(0, 1, 3), num_cpus=num_cpus)

        paramvals_by_name = {
            "Φ1": np.linspace(0.4, 0.5, 6),
            "Φ2": np.linspace(0.4, 0.5, 3),
        }

        # update Hilbert space function
        def update_hilbertspace(Φ1, Φ2):
            DFC.Φ1 = Φ1
            DFC.Φ2 = Φ2

        ps = scq.ParameterSweep(
            hilbertspace=DFC.hilbert_space,
            paramvals_by_name=paramvals_by_name,
            update_hilbertspace=update_hilbertspace,
            evals_count=6,
            num_cpus=num_cpus,
        )
        ps.run()

    @staticmethod
    def test_qutip_dynamics(num_cpus):
        # Let's start by defining a fluxonium
        inp_yaml = """
        branches:
        - [JJ, 1, 2, 4, 0.5]
        - [L, 1, 2, 1.3]
        - [C, 1, 2, 2]
        """
        circ = scq.Circuit(
            inp_yaml,
            from_file=False,
            use_dynamic_flux_grouping=True,
            ext_basis="discretized",
        )
        circ.cutoff_ext_1 = 30
        circ.Φ1 = 0.5

        # defining Hierarchical diagonalization to limit to the lowest two states
        circ.configure(system_hierarchy=[[1]], subsystem_trunc_dims=[10])

        # Define time dependent functions for the parameters
        def flux(t, args):
            freq = args["freq"]
            return 0.001 * np.sin(2 * np.pi * freq * t) + 0.5

        # to charge drive the fluxonium, we need an extra parameter ng1. This can be added using extra_terms
        def charge(t, args):
            freq = args["freq"]
            return 0.02 * np.sin(2 * np.pi * freq * t + np.pi / 2)

        # Generating necessary operators and time dependent coefficients
        H_mesolve, *H_sym_ref = circ.hamiltonian_for_qutip_dynamics(
            free_var_func_dict={"Φ1": flux, "ng1": charge},
            extra_terms="n1*ng1",
            prefactor=np.pi * 2,
        )
        # H_mesolve can be used to evolve the system using qutip functions like mesolve

        # ground state as initial state
        eigs, evecs = circ.eigensys(evals_count=5)
        wf0 = qt.Qobj(evecs[:, 0])

        initial_state_proj = wf0 * wf0.dag()  # to see the overlap
        tf = 100  # final time in nanoseconds
        freq = eigs[1] - eigs[0]  # transition frequency between the first two states

        # time evolve the system
        result = qt.mesolve(
            H_mesolve,
            wf0,
            np.linspace(0, tf, 500),
            args={"freq": freq},
            e_ops=[initial_state_proj],
            options=dict(atol=1e-12),
        )
        expectation_vals = result.expect[0]
        ref_expectation_vals = np.empty_like(expectation_vals)
        ref_expectation_vals[:] = read(DATADIR + "/circuit_qutip_evolution_data.hdf5")[
            :
        ]
        assert np.allclose(
            expectation_vals,
            ref_expectation_vals,
        )


class TestConfigureError:
    """Pin behavior of ``Circuit.configure`` on invalid input.

    On failure, the prior configuration is restored and a
    :class:`~scqubits.core.circuit.ConfigureError` is raised with the
    triggering exception preserved as ``__cause__``.
    """

    @staticmethod
    def _make_zero_pi():
        zp_yaml = """branches:
        - ["JJ", 1, 2, 10, 20]
        - ["JJ", 3, 4, 10, 20]
        - ["L", 2, 3, 0.008]
        - ["L", 4, 1, 0.008]
        - ["C", 1, 3, 0.02]
        - ["C", 2, 4, 0.02]
        """
        return scq.Circuit(zp_yaml, from_file=False, ext_basis="discretized")

    def test_invalid_hierarchy_raises_configure_error(self):
        from scqubits.core.circuit import ConfigureError

        circ = self._make_zero_pi()
        # system_hierarchy without subsystem_trunc_dims triggers the
        # internal Exception in _configure.
        with pytest.raises(ConfigureError) as excinfo:
            circ.configure(system_hierarchy=[[1, 3], [2]])
        assert excinfo.value.__cause__ is not None

    def test_prior_configuration_is_restored_on_failure(self):
        from scqubits.core.circuit import ConfigureError

        circ = self._make_zero_pi()
        prior_hierarchy = circ.system_hierarchy
        prior_trunc_dims = circ.subsystem_trunc_dims
        prior_transformation_matrix = circ.transformation_matrix.copy()
        prior_closure_branches = list(circ.closure_branches)
        prior_ext_basis = circ.ext_basis
        with pytest.raises(ConfigureError):
            circ.configure(system_hierarchy=[[1, 3], [2]])
        assert circ.system_hierarchy == prior_hierarchy
        assert circ.subsystem_trunc_dims == prior_trunc_dims
        assert np.array_equal(circ.transformation_matrix, prior_transformation_matrix)
        assert list(circ.closure_branches) == prior_closure_branches
        assert circ.ext_basis == prior_ext_basis


class TestClearUnnecessaryAttribs:
    """``_clear_unnecessary_attribs`` consults a registry, not name patterns.

    The contract: every per-variable attribute name installed by
    ``_install_var_properties`` is recorded in ``self._dynamic_var_attribs``
    and is dropped by ``_clear_unnecessary_attribs`` if the current
    configuration no longer needs it. Substring-based name matching
    would silently leak any new property kind whose name didn't match
    the pattern; the registry has no such blind spot.
    """

    @staticmethod
    def _make_zero_pi():
        zp_yaml = """branches:
        - ["JJ", 1, 2, 10, 20]
        - ["JJ", 3, 4, 10, 20]
        - ["L", 2, 3, 0.008]
        - ["L", 4, 1, 0.008]
        - ["C", 1, 3, 0.02]
        - ["C", 2, 4, 0.02]
        """
        return scq.Circuit(zp_yaml, from_file=False, ext_basis="discretized")

    def test_registry_clears_arbitrary_dynamic_attribute(self):
        """A name in ``_dynamic_var_attribs`` but not in the necessary set is cleared."""
        circ = self._make_zero_pi()
        # Naming convention enforced by ``_clear_unnecessary_attribs``:
        # the registry holds the public name (``"custom_kind_99"``) and
        # the backing-store attribute is the same name with a leading
        # underscore (``"_custom_kind_99"``).
        object.__setattr__(circ, "_custom_kind_99", 42)
        circ._dynamic_var_attribs.add("custom_kind_99")

        circ._clear_unnecessary_attribs()

        assert not hasattr(circ, "_custom_kind_99")
        assert "custom_kind_99" not in circ._dynamic_var_attribs

    def test_registry_preserves_currently_active_names(self):
        """Names listed in ``cutoff_names`` survive a clearing pass."""
        circ = self._make_zero_pi()
        active_cutoffs = list(circ.cutoff_names)
        # Sanity check the precondition: the registry contains every
        # active cutoff name.
        for name in active_cutoffs:
            assert name in circ._dynamic_var_attribs

        circ._clear_unnecessary_attribs()

        for name in active_cutoffs:
            assert hasattr(
                circ, f"_{name}"
            ), f"active cutoff {name!r} was wrongly cleared"
            assert name in circ._dynamic_var_attribs


class TestRecomputationContract:
    """``SymbolicCircuit._STAGE2_ATTRIBUTES`` is the single source of truth
    for which attributes flow from stage 1 (symbolic) to stage 2 (numerical).
    A fresh ``Circuit`` constructed from YAML must end up with every name
    in that tuple set on the instance. The test fails loudly on any name
    in the tuple that doesn't make it onto a fresh instance — a contributor
    adding a new attribute to ``SymbolicCircuit`` but forgetting to register
    it in ``_STAGE2_ATTRIBUTES`` would otherwise leave ``Circuit`` blind to
    it, or rely on it via the wrong helper.
    """

    TRANSMON_YAML = "branches:\n" "- [JJ, 1, 2, EJ=10, ECJ=20]\n" "- [C, 1, 2, EC=2]\n"
    FLUXONIUM_YAML = (
        "branches:\n"
        "- [JJ, 1, 2, EJ=5.7, ECJ=20]\n"
        "- [L, 1, 2, EL=0.39]\n"
        "- [C, 1, 2, EC=10]\n"
    )
    ZERO_PI_YAML = (
        "branches:\n"
        '- ["JJ", 1, 2, 10, 20]\n'
        '- ["JJ", 3, 4, 10, 20]\n'
        '- ["L", 2, 3, 0.008]\n'
        '- ["L", 4, 1, 0.008]\n'
        '- ["C", 1, 3, 0.02]\n'
        '- ["C", 2, 4, 0.02]\n'
    )

    @pytest.mark.parametrize(
        "yaml,name",
        [
            (TRANSMON_YAML, "transmon"),
            (FLUXONIUM_YAML, "fluxonium"),
            (ZERO_PI_YAML, "zero_pi"),
        ],
    )
    def test_every_stage2_attr_is_set_on_fresh_circuit(self, yaml, name):
        circ = scq.Circuit.from_yaml_string(yaml, ext_basis="discretized")
        for attr in circ.symbolic_circuit._STAGE2_ATTRIBUTES:
            assert hasattr(circ, attr), (
                f"{name}: _STAGE2_ATTRIBUTES name {attr!r} was not propagated "
                f"to the numerical Circuit instance"
            )

    @pytest.mark.parametrize(
        "yaml,name",
        [
            (TRANSMON_YAML, "transmon"),
            (FLUXONIUM_YAML, "fluxonium"),
            (ZERO_PI_YAML, "zero_pi"),
        ],
    )
    def test_topology_stage2_attrs_match_after_configure(self, yaml, name):
        """For attributes that ``_configure`` does not further process, the
        value on a fresh ``Circuit`` should remain reference-identical to the
        value on ``self.symbolic_circuit``. (Symbolic expressions like
        ``hamiltonian_symbolic`` / ``potential_symbolic`` / ``lagrangian_*``
        are excluded because ``_configure`` legitimately rewrites them.)"""
        topology_attrs = (
            "branches",
            "closure_branches",
            "ground_node",
            "input_string",
            "is_grounded",
            "is_purely_harmonic",
            "nodes",
            "external_fluxes",
            "offset_charges",
            "free_charges",
            "var_categories",
        )
        circ = scq.Circuit.from_yaml_string(yaml, ext_basis="discretized")
        for attr in topology_attrs:
            assert (
                attr in circ.symbolic_circuit._STAGE2_ATTRIBUTES
            ), f"{attr!r} should be in _STAGE2_ATTRIBUTES"
            circ_val = getattr(circ, attr)
            sym_val = getattr(circ.symbolic_circuit, attr)
            assert (
                circ_val is sym_val or circ_val == sym_val
            ), f"{name}: {attr} value differs between Circuit and symbolic_circuit"


class TestTypedOperatorAccessor:
    """``Circuit.operator(name, *, energy_esys=...)`` is the typed dispatcher
    for the dynamic ``<name>_operator`` methods that ``_set_operators`` binds
    at ``_configure`` time. The dynamic methods are invisible to ``mypy`` /
    IDE / sphinx-autodoc; the typed accessor restores tooling visibility.
    """

    YAML = "branches:\n" "- [JJ, 0, 1, EJ=10, ECJ=20]\n" "- [C, 0, 1, EC=2]\n"

    def _make_transmon(self):
        circ = scq.Circuit.from_yaml_string(self.YAML, ext_basis="discretized")
        circ.cutoff_n_1 = 10
        return circ

    def test_operator_routes_to_dynamic_method(self):
        circ = self._make_transmon()
        # Both call paths must produce an identical native operator.
        via_typed = circ.operator("n1")
        via_dynamic = circ.n1_operator()
        # Sparse / Qobj equality: compare the dense forms.
        if hasattr(via_typed, "todense"):
            np.testing.assert_array_equal(
                np.asarray(via_typed.todense()),
                np.asarray(via_dynamic.todense()),
            )
        else:
            np.testing.assert_array_equal(
                np.asarray(via_typed), np.asarray(via_dynamic)
            )

    def test_operator_unknown_name_lists_available(self):
        circ = self._make_transmon()
        with pytest.raises(AttributeError) as excinfo:
            circ.operator("does_not_exist")
        message = str(excinfo.value)
        assert "available operators" in message
        # The available list must list names in the form the caller would
        # pass to operator() — i.e. WITHOUT the ``_operator`` suffix —
        # so a user copy-pasting from the message can use it directly.
        assert (
            "_operator" not in message.split("available operators:")[1]
        ), f"error message leaks _operator suffix: {message!r}"
        # And at least one expected name (n1) should appear.
        assert "'n1'" in message

    def test_operator_energy_esys_kwarg_is_passed_through(self):
        """Passing energy_esys=True must rotate the returned operator into
        the energy eigenbasis. Compare to the dynamic method called with the
        same argument to verify the kwarg flows correctly."""
        circ = self._make_transmon()
        via_typed = circ.operator("n1", energy_esys=True)
        via_dynamic = circ.n1_operator(energy_esys=True)
        np.testing.assert_allclose(
            np.asarray(via_typed), np.asarray(via_dynamic), rtol=1e-12, atol=1e-14
        )


class TestNoiseChannelsRegistry:
    """``NoisyCircuit.channels()`` returns the explicit registry built by
    ``generate_noise_methods`` rather than the ``self.__dict__``-walk that
    ``supported_noise_channels`` previously relied on. This pins the
    registry so future generators that fail to register a method will be
    caught.
    """

    YAML = (
        "branches:\n"
        "- [JJ, 0, 1, EJ=10, ECJ=20]\n"
        "- [L, 0, 1, EL=0.04]\n"
        "- [C, 0, 1, EC=2]\n"
    )

    def _make_fluxonium_with_noise(self):
        circ = scq.Circuit.from_yaml_string(self.YAML, ext_basis="discretized")
        circ.cutoff_ext_1 = 30
        circ.configure(generate_noise_methods=True)
        return circ

    def test_channels_returns_dict_keyed_by_method_name(self):
        circ = self._make_fluxonium_with_noise()
        channels = circ.channels()
        assert isinstance(channels, dict)
        # The fluxonium fixture has 1 closure branch (the L branch becomes
        # the spanning tree's closure for the JJ loop), so at minimum one
        # ``tphi_1_over_f_flux1`` per-flux + the overall ``tphi_1_over_f_flux``
        # aggregate must be present, plus some ``t1_*`` entries.
        assert any(name.startswith("t1_") for name in channels)
        assert any(name.startswith("tphi_1_over_f") for name in channels)

    def test_supported_noise_channels_matches_legacy_dict_walk(self):
        """The registry-driven ``supported_noise_channels()`` must return
        the same set as a ``__dict__``-walk that substring-matches ``"t1_"``
        / ``"tphi_1_over_f"`` against bound method names.

        Without this parity check, a generator that bypasses
        ``_register_noise_method`` and calls ``setattr`` directly is
        silently dropped from ``supported_noise_channels()`` while still
        appearing in ``__dict__``: a divergence detectable only by an
        external observer.
        """
        circ = self._make_fluxonium_with_noise()
        registry_names = sorted(circ.supported_noise_channels())
        legacy_names = sorted(
            method_name
            for method_name in circ.__dict__
            if "tphi_1_over_f" in method_name or "t1_" in method_name
        )
        assert registry_names == legacy_names, (
            f"registry ({registry_names}) and legacy dict-walk "
            f"({legacy_names}) disagree — a generator likely bypassed "
            f"_register_noise_method"
        )

    def test_channels_returns_a_copy(self):
        """Mutating the returned dict must not affect the underlying registry."""
        circ = self._make_fluxonium_with_noise()
        channels = circ.channels()
        original_count = len(channels)
        channels["bogus_channel"] = lambda: None
        assert len(circ.channels()) == original_count


class TestNamedConstructors:
    """`Circuit.from_yaml_file` / `Circuit.from_yaml_string` are named
    alternatives to the legacy ``Circuit(input_string, from_file=...)`` form.
    """

    YAML = """branches:
    - ["JJ", 1, 2, 10, 20]
    - ["JJ", 3, 4, 10, 20]
    - ["L", 2, 3, 0.008]
    - ["L", 4, 1, 0.008]
    - ["C", 1, 3, 0.02]
    - ["C", 2, 4, 0.02]
    """

    def test_from_yaml_string_matches_legacy_form(self):
        legacy = scq.Circuit(self.YAML, from_file=False, ext_basis="discretized")
        new = scq.Circuit.from_yaml_string(self.YAML, ext_basis="discretized")
        assert isinstance(new, scq.Circuit)
        assert new.ext_basis == legacy.ext_basis
        assert new.is_purely_harmonic == legacy.is_purely_harmonic
        assert new.var_categories == legacy.var_categories

    def test_from_yaml_file_matches_legacy_form(self, tmp_path):
        path = tmp_path / "zp.yaml"
        path.write_text(self.YAML)
        legacy = scq.Circuit(str(path), from_file=True, ext_basis="discretized")
        new = scq.Circuit.from_yaml_file(str(path), ext_basis="discretized")
        assert isinstance(new, scq.Circuit)
        assert new.ext_basis == legacy.ext_basis
        assert new.var_categories == legacy.var_categories


class TestMakeBranchNodeIndexOffset:
    """``make_branch`` accepts an explicit ``node_index_offset`` kwarg.

    The legacy code inferred 0-vs-1-based indexing from ``any(n.is_ground()
    for n in nodes_list)``.  Explicit passing decouples ``make_branch`` from
    that whole-list inference; the inference path is preserved as the
    ``None`` default for backward compatibility.
    """

    YAML_GROUNDED = (
        "branches:\n"
        "- [JJ, 0, 1, 10, 20]\n"
        "- [L, 0, 1, 0.01]\n"
        "- [C, 0, 1, 0.02]\n"
    )
    YAML_UNGROUNDED = (
        "branches:\n"
        "- [JJ, 1, 2, 10, 20]\n"
        "- [L, 1, 2, 0.01]\n"
        "- [C, 1, 2, 0.02]\n"
    )

    def test_yaml_grounded_round_trip(self):
        """Branches in a 0-indexed circuit connect the declared node IDs."""
        from scqubits.core.symbolic_circuit import SymbolicCircuit

        circ = SymbolicCircuit.from_yaml(self.YAML_GROUNDED, from_file=False)
        assert {n.index for n in circ.nodes} == {0, 1}
        for branch in circ.branches:
            assert {n.index for n in branch.nodes} == {0, 1}

    def test_yaml_ungrounded_round_trip(self):
        """Branches in a 1-indexed circuit connect the declared node IDs."""
        from scqubits.core.symbolic_circuit import SymbolicCircuit

        circ = SymbolicCircuit.from_yaml(self.YAML_UNGROUNDED, from_file=False)
        assert {n.index for n in circ.nodes} == {1, 2}
        for branch in circ.branches:
            assert {n.index for n in branch.nodes} == {1, 2}


class TestVariableTransformationMatrixClassification:
    """``variable_transformation_matrix`` partitions basis rows into
    sigma / free / periodic / frozen / rest with precedence
    ``sigma > free > periodic > frozen > rest``.  The single-pass
    dict-lookup must produce the same partition as the legacy
    chain-of-exclusions for any basis layout."""

    @staticmethod
    def _legacy_partition(
        new_basis, Σ, free_modes, periodic_modes, frozen_modes, is_grounded
    ):
        """Reference 5-comprehension cascade implementation; used to
        cross-check that the optimized single-pass partition produces
        identical output."""
        if not is_grounded:
            pos_Σ = [i for i in range(len(new_basis)) if new_basis[i].tolist() == Σ]
        else:
            pos_Σ = []
        pos_free = [
            i
            for i in range(len(new_basis))
            if i not in pos_Σ
            if new_basis[i].tolist() in free_modes
        ]
        pos_periodic = [
            i
            for i in range(len(new_basis))
            if i not in pos_Σ
            if i not in pos_free
            if new_basis[i].tolist() in periodic_modes
        ]
        pos_frozen = [
            i
            for i in range(len(new_basis))
            if i not in pos_Σ
            if i not in pos_free
            if i not in pos_periodic
            if new_basis[i].tolist() in frozen_modes
        ]
        pos_rest = [
            i
            for i in range(len(new_basis))
            if i not in pos_Σ
            if i not in pos_free
            if i not in pos_periodic
            if i not in pos_frozen
        ]
        return pos_Σ, pos_free, pos_periodic, pos_frozen, pos_rest

    @staticmethod
    def _new_partition(
        new_basis, Σ, free_modes, periodic_modes, frozen_modes, is_grounded
    ):
        """The new single-pass implementation, isolated for testing."""
        mode_to_label: dict[tuple, str] = {}
        for m in frozen_modes:
            mode_to_label[tuple(m)] = "frozen"
        for m in periodic_modes:
            mode_to_label[tuple(m)] = "periodic"
        for m in free_modes:
            mode_to_label[tuple(m)] = "free"
        if not is_grounded:
            mode_to_label[tuple(Σ)] = "sigma"
        buckets = {"sigma": [], "free": [], "periodic": [], "frozen": [], "rest": []}
        for i, row in enumerate(new_basis):
            buckets[mode_to_label.get(tuple(row.tolist()), "rest")].append(i)
        return (
            buckets["sigma"],
            buckets["free"],
            buckets["periodic"],
            buckets["frozen"],
            buckets["rest"],
        )

    @pytest.mark.parametrize("is_grounded", [True, False])
    def test_overlapping_modes_use_correct_precedence(self, is_grounded):
        """A row in both free and frozen lists must classify as free, not frozen.
        A row equal to Σ (when not grounded) must classify as sigma even if it
        also appears in free / periodic / frozen."""
        new_basis = np.array(
            [
                [1, 0, 0, 0],  # only in frozen — frozen
                [0, 1, 0, 0],  # in free AND frozen — should be free (free > frozen)
                [0, 0, 1, 0],  # only in periodic — periodic
                [1, 1, 1, 1],  # equals Σ when not grounded; also in free
                [0, 0, 0, 1],  # not in any — rest
            ]
        )
        Σ = [1, 1, 1, 1]
        free_modes = [[0, 1, 0, 0], [1, 1, 1, 1]]
        periodic_modes = [[0, 0, 1, 0]]
        frozen_modes = [[1, 0, 0, 0], [0, 1, 0, 0]]
        legacy = self._legacy_partition(
            new_basis, Σ, free_modes, periodic_modes, frozen_modes, is_grounded
        )
        new = self._new_partition(
            new_basis, Σ, free_modes, periodic_modes, frozen_modes, is_grounded
        )
        assert legacy == new

    def test_matches_legacy_on_random_layouts(self):
        """Across many random row layouts, the new partition must equal the legacy one."""
        import random

        rng = random.Random(42)
        for _ in range(50):
            n_cols = rng.choice([3, 4, 5, 6])
            n_rows = n_cols  # square basis
            rows = []
            for _ in range(n_rows):
                rows.append([rng.choice([-1, 0, 1]) for _ in range(n_cols)])
            new_basis = np.array(rows)
            Σ = [1] * n_cols
            # Build random mode lists by sampling rows
            free_modes = [
                rows[i] for i in rng.sample(range(n_rows), k=rng.randint(0, 2))
            ]
            periodic_modes = [
                rows[i] for i in rng.sample(range(n_rows), k=rng.randint(0, 2))
            ]
            frozen_modes = [
                rows[i] for i in rng.sample(range(n_rows), k=rng.randint(0, 2))
            ]
            for is_grounded in (True, False):
                legacy = self._legacy_partition(
                    new_basis, Σ, free_modes, periodic_modes, frozen_modes, is_grounded
                )
                new = self._new_partition(
                    new_basis, Σ, free_modes, periodic_modes, frozen_modes, is_grounded
                )
                assert legacy == new, (
                    f"mismatch: rows={rows}, free={free_modes}, "
                    f"periodic={periodic_modes}, frozen={frozen_modes}, "
                    f"is_grounded={is_grounded}"
                )


class TestFindPathToRootDFSRewrite:
    """``_find_path_to_root`` returns the unique path from a node to the
    spanning-tree root in O(depth) time, computed by DFS against an
    ``_AdjacencyIndex`` view of the tree. The path is unique because a
    spanning tree has no cycles."""

    YAML = (
        "branches:\n"
        "- [JJ, 1, 2, 10, 20]\n"
        "- [JJ, 3, 4, 10, 20]\n"
        "- [L, 2, 3, 0.008]\n"
        "- [L, 4, 1, 0.008]\n"
        "- [C, 1, 3, 0.02]\n"
        "- [C, 2, 4, 0.02]\n"
    )

    def test_path_to_root_for_root_returns_empty(self):
        """The root node is generation 0 with empty ancestor / branch lists."""
        from scqubits.core.symbolic_circuit import SymbolicCircuit

        circ = SymbolicCircuit.from_yaml(self.YAML, from_file=False)
        node_sets = circ.spanning_tree_dict["node_sets_for_trees"]
        root = node_sets[0][0][0]
        gen, ancestors, branches, tree_idx = circ._find_path_to_root(
            root, circ.spanning_tree_dict
        )
        assert gen == 0
        assert ancestors == []
        assert branches == []
        assert tree_idx == 0

    def test_path_to_root_for_leaf_includes_all_intermediate(self):
        """For a leaf node, the path includes every ancestor up to the root,
        in root-to-leaf order."""
        from scqubits.core.symbolic_circuit import SymbolicCircuit

        circ = SymbolicCircuit.from_yaml(self.YAML, from_file=False)
        # zero-pi has 4 nodes; pick the one in the deepest layer
        node_sets = circ.spanning_tree_dict["node_sets_for_trees"][0]
        deepest = node_sets[-1][0]
        gen, ancestors, branches, _ = circ._find_path_to_root(
            deepest, circ.spanning_tree_dict
        )
        assert gen == len(node_sets) - 1
        # ancestor list ends just before the leaf, length = generation
        assert len(ancestors) == gen
        assert len(branches) == gen

    def test_path_to_root_raises_for_unknown_node(self):
        """A node not in any spanning tree raises ValueError (the legacy
        permutation code silently returned stale data)."""
        from scqubits.core.symbolic_circuit import SymbolicCircuit
        from scqubits.core.symbolic_circuit_graph import Node

        circ = SymbolicCircuit.from_yaml(self.YAML, from_file=False)
        bogus = Node(99)
        with pytest.raises(ValueError, match="not present in any spanning tree"):
            circ._find_path_to_root(bogus, circ.spanning_tree_dict)


class TestAdjacencyIndexCaching:
    """``_adjacency_for_spanning_tree_dict`` reuses a built ``_AdjacencyIndex``
    across repeated calls with the same spanning-tree dict — important when
    ``_find_loop`` is invoked many times (e.g. once per closure branch in
    ``_time_dependent_flux_distribution``)."""

    YAML = (
        "branches:\n"
        "- [JJ, 1, 2, 10, 20]\n"
        "- [JJ, 3, 4, 10, 20]\n"
        "- [L, 2, 3, 0.008]\n"
        "- [L, 4, 1, 0.008]\n"
        "- [C, 1, 3, 0.02]\n"
        "- [C, 2, 4, 0.02]\n"
    )

    def test_cache_reused_for_same_dict(self):
        from scqubits.core.symbolic_circuit import SymbolicCircuit

        circ = SymbolicCircuit.from_yaml(self.YAML, from_file=False)
        idx_1 = circ._adjacency_for_spanning_tree_dict(circ.spanning_tree_dict)
        idx_2 = circ._adjacency_for_spanning_tree_dict(circ.spanning_tree_dict)
        assert idx_1 is idx_2, "cache returned a freshly-built index"

    def test_cache_rebuilds_for_different_dict(self):
        from scqubits.core.symbolic_circuit import SymbolicCircuit

        circ = SymbolicCircuit.from_yaml(self.YAML, from_file=False)
        idx_1 = circ._adjacency_for_spanning_tree_dict(circ.spanning_tree_dict)
        # build a fresh dict (same content, different object identity)
        fresh = circ._spanning_tree()
        idx_2 = circ._adjacency_for_spanning_tree_dict(fresh)
        assert idx_1 is not idx_2, "cache failed to rebuild for new dict"


class TestHeuristicBasisCompletionPerformance:
    """``_complete_basis_with_standard_vectors`` enumerates at most one
    rank-test per distinct candidate vector (``C(n, zeros_count)`` total
    for an ``n``-node circuit), so heuristic basis completion remains
    polynomial in the node count rather than scaling with the number of
    duplicate permutations a naive enumeration would produce."""

    @staticmethod
    def _ten_node_chain_yaml() -> str:
        """Linear chain of 10 nodes connected by capacitors and a JJ at one end.

        Constructed to be small enough to parse instantly but to land in
        the ``basis_completion="heuristic"`` path with a non-trivial
        ``vector_ref`` (8 ones, 2 zeros).
        """
        lines = ["branches:", "- [JJ, 0, 1, 10, 20]"]
        for i in range(1, 10):
            lines.append(f"- [C, {i}, {i + 1}, 0.02]")
        return "\n".join(lines) + "\n"

    def test_construction_completes_quickly(self):
        """A 10-node circuit must build in well under 5 s.

        Pre-fix: > 20 s on the user's machine (~564k SVDs).
        Post-fix: well under 1 s (~45 SVDs in the heuristic loop)."""
        import time

        from scqubits.core.symbolic_circuit import SymbolicCircuit

        yaml = self._ten_node_chain_yaml()
        start = time.perf_counter()
        SymbolicCircuit.from_yaml(yaml, from_file=False)
        elapsed = time.perf_counter() - start
        # Generous 5 s budget — the post-fix code on a slow CI runner
        # should still come in well under 1 s.
        assert elapsed < 5.0, (
            f"SymbolicCircuit construction for the 10-node chain took "
            f"{elapsed:.2f} s; expected < 1 s post-fix.  Pre-fix this "
            f"was ~26 s due to O(n!) permutation rank-tests."
        )

    def test_dedupe_does_not_change_basis_for_simple_circuit(self):
        """Belt-and-braces: two SymbolicCircuit instances built from the
        same YAML must agree element-wise on
        ``transformation_matrix``.  Different runs of the deduped loop
        on the same input must be deterministic."""
        from scqubits.core.symbolic_circuit import SymbolicCircuit

        yaml = self._ten_node_chain_yaml()
        circ_a = SymbolicCircuit.from_yaml(yaml, from_file=False)
        circ_b = SymbolicCircuit.from_yaml(yaml, from_file=False)
        np.testing.assert_array_equal(
            circ_a.transformation_matrix, circ_b.transformation_matrix
        )


class TestSymbolicCircuitFromYamlResourceHandling:
    """``SymbolicCircuit.from_yaml(file_path, from_file=True)`` must release
    the file handle even if a parse error fires below the read."""

    BAD_YAML = (
        "branches:\n" "- [JJ, 1, 2, 10, 20]\n" "- [BAD_BRANCH_TYPE, 1, 2, 0.01]\n"
    )

    def test_file_handle_released_on_parse_error(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text(self.BAD_YAML)
        from scqubits.core.symbolic_circuit import SymbolicCircuit

        # The ``match`` keyword pins the failure to "this YAML didn't parse".
        # Without it the test would silently pass if the parser stopped
        # raising on ``BAD_BRANCH_TYPE`` for some other reason in the future.
        with pytest.raises(Exception, match="BAD"):
            SymbolicCircuit.from_yaml(str(path), from_file=True)
        # If the handle leaks (Windows-specific), unlink will fail with
        # PermissionError. The ``with`` block in from_yaml prevents that.
        path.unlink()
        assert not path.exists()
