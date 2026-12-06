"""Regression tests for callable interaction operators with and without bare esys."""

import numpy as np
import pytest

import scqubits as scq


@pytest.mark.parametrize("kind", ["required", "optional", "kwargs", "no_args"])
def test_callback_convention_and_basis(kind):
    qubit = scq.GenericQubit(E=5)
    osc = scq.Oscillator(E_osc=5, truncated_dim=2)
    hs = scq.HilbertSpace([qubit, osc])
    op = qubit.sp_operator()
    a = osc.annihilation_operator()
    seen = []
    omitted = object()

    def from_esys(esys):
        seen.append(esys)
        if esys is None or esys is omitted:
            return op
        v = esys[1]
        return v.conj().T @ op @ v

    def required(*, energy_esys):
        return from_esys(energy_esys)

    def optional(*, energy_esys=omitted):
        return from_esys(energy_esys)

    def kwargs(**options):
        return from_esys(options.get("energy_esys", omitted))

    def no_args():
        seen.append(omitted)
        return op

    callback = dict(
        required=required, optional=optional, kwargs=kwargs, no_args=no_args
    )
    hs.add_interaction(g=1, op1=(callback[kind], qubit), op2=(a, osc))
    expected_uncached = omitted if kind == "no_args" else None
    assert seen == [expected_uncached]  # registration evaluates the interaction

    bare = hs.generate_bare_esys()
    v = bare[0][1]
    expected = np.kron(v.conj().T @ op @ v, a)
    assert not np.allclose(expected, np.kron(op, a))
    for cache in (None, {}, {1: bare[1]}, {0: bare[0]}, bare):
        seen.clear()
        result = hs.interaction_hamiltonian(bare_esys=cache)
        np.testing.assert_allclose(result.full(), expected)
        expected_arg = omitted if kind == "no_args" else (cache or {}).get(0)
        assert len(seen) == 1 and seen[0] is expected_arg


@pytest.mark.parametrize(
    "name",
    ["sx", "sy", "sz", "sp", "sm", "creation", "annihilation", "phi", "n"],
)
def test_builtin_operator_basis(name):
    system = (
        scq.GenericQubit(E=5)
        if name in {"sx", "sy", "sz", "sp", "sm"}
        else scq.Oscillator(E_osc=5, l_osc=1.0, truncated_dim=2)
    )
    operator = getattr(system, name + "_operator")
    native = operator()
    np.testing.assert_array_equal(operator(energy_esys=False), native)
    v = system.eigensys(evals_count=2)[1]
    np.testing.assert_allclose(operator(energy_esys=True), v.conj().T @ native @ v)
    rotated = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    np.testing.assert_allclose(
        operator(energy_esys=(np.zeros(2), rotated)),
        rotated.conj().T @ native @ rotated,
        atol=1e-14,
    )
    np.testing.assert_array_equal(operator(energy_esys=None), native)


def test_callback_error_handling():
    qubit = scq.GenericQubit(E=5)
    hs = scq.HilbertSpace([qubit])
    seen = []
    omitted = object()

    def callback(*, energy_esys=omitted):
        seen.append(energy_esys)
        if energy_esys is not omitted:
            raise TypeError("legacy callback requests no-argument fallback")
        raise RuntimeError("operator failed")

    hs.add_interaction(g=1, op1=(callback, qubit), check_validity=False)
    bare = hs.generate_bare_esys()
    for cache in (None, bare):
        seen.clear()
        with pytest.raises(RuntimeError, match="operator failed"):
            hs.interaction_hamiltonian(bare_esys=cache)
        assert len(seen) == 2
        assert seen[0] is (cache or {}).get(0) and seen[1] is omitted
