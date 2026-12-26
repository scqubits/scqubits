# diag.py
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

from __future__ import annotations

import copy
import warnings

from collections.abc import Callable
from typing import Any

import numpy as np
import qutip as qt
import scipy as sp

from numpy import ndarray
from qutip import Qobj
from scipy.sparse import csc_matrix

import scqubits.settings as settings

from scqubits.io_utils.fileio_qutip import QutipEigenstates
from scqubits.utils.cuquantum_utils import get_cuquantum_workstream, max_eigvals
from scqubits.utils.spectrum_utils import has_degeneracy, order_eigensystem


def _dict_merge(
    d: dict[str, Any],
    d_other: dict[str, Any],
    exclude: list[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Selectively merge two dictionaries.

    Returns a copy of ``d`` updated with entries from ``d_other``, skipping any
    keys listed in ``exclude``. Whether existing entries in ``d`` are
    overwritten by those in ``d_other`` is controlled by ``overwrite``.

    Parameters
    ----------
    d:
        first dictionary.
    d_other:
        second dictionary to be merged with the first.
    exclude:
        keys in ``d_other`` to be excluded from the merge.
    overwrite:
        whether keys already in ``d`` should be overwritten by those in
        ``d_other``.

    Returns
    -------
    merged dictionary.
    """
    exclude = [] if exclude is None else exclude

    d_new = copy.deepcopy(d)
    for key in d_other:
        if key not in exclude and (overwrite or key not in d):
            d_new[key] = d_other[key]

    return d_new


def _cast_matrix(
    matrix: ndarray | csc_matrix | Qobj, cast_to: str, force_cast: bool = True
) -> ndarray | csc_matrix | Qobj:
    """Cast a given operator into the form specified by ``cast_to``.

    Operators of type :class:`qutip.Qobj` are first converted to an
    ``ndarray`` or a scipy sparse matrix (depending on the object's underlying
    ``dtype``), then optionally converted to a dense or sparse form according
    to ``force_cast``.

    NOTE: Currently we only ever cast to the csc format for sparse matrices,
    although internally ``Qobj`` uses the csr or dia formats. It could be
    worthwhile to use those representations directly when appropriate to
    avoid unnecessary conversions.

    Parameters
    ----------
    matrix:
        matrix given as an ndarray, Qobj, or scipy sparse matrix.
    cast_to:
        target format, either ``'sparse'`` or ``'dense'``.
    force_cast:
        whether explicit casting to dense or sparse form should always be
        performed.

    Returns
    -------
    matrix in the sparse or dense form.
    """
    if cast_to not in ["sparse", "dense"]:
        raise ValueError("Can only cast matrix to 'sparse' or 'dense' forms.")

    converted_mat = matrix

    # First, if we are dealing with a Qobj, we convert it to either
    # an ndarray or a scipy sparse matrix.
    if isinstance(matrix, Qobj):
        if matrix.dtype == qt.core.data.dense.Dense:
            converted_mat = matrix.full()
        else:
            # This could be costly if the data is in a "Dia"
            # form. In the future we may want to support other
            # formats as well.
            converted_mat = matrix.data_as("csr_matrix")

    # Next, we do casting dense or sparse (CSC) representation
    # if force_cast is True
    if force_cast:
        if cast_to == "dense" and not isinstance(converted_mat, ndarray):
            converted_mat = converted_mat.toarray()
        if cast_to == "sparse":
            converted_mat = csc_matrix(converted_mat)

    return converted_mat


def _convert_evecs_to_qobjs(
    evecs: ndarray, hamiltonian_qobj: Qobj, wrap: bool = False
) -> ndarray:
    """Convert an ``ndarray`` of eigenvectors to a numpy array of qutip Qobjs.

    Eigenvectors are typically returned (as columns) from a diagonalization
    routine such as ``eigh`` or ``eigsh``. Optionally wraps the result in
    :class:`scqubits.io_utils.fileio_qutip.QutipEigenstates`.

    Parameters
    ----------
    evecs:
        ndarray of eigenvectors (as columns).
    hamiltonian_qobj:
        Hamiltonian in qutip Qobj form, used to extract the tensor product
        structure.
    wrap:
        whether to wrap results in :class:`QutipEigenstates`.

    Returns
    -------
    eigenvectors represented as Qobjs.
    """
    evecs_count = evecs.shape[1]
    evec_dims = [hamiltonian_qobj.dims[0], [1] * len(hamiltonian_qobj.dims[0])]
    evecs_qobj = np.empty((evecs_count,), dtype=object)

    for i in range(evecs_count):
        v = Qobj(evecs[:, i], dims=evec_dims)
        evecs_qobj[i] = v / v.norm()

    # Optionally, we wrap the resulting array in QutipEigenstates as is done in HilbertSpace.
    if wrap:
        evecs_qobj = evecs_qobj.view(QutipEigenstates)

    return evecs_qobj


### scipy based routines ####


def evals_scipy_dense(
    hamiltonian: ndarray | csc_matrix | Qobj, evals_count: int, **kwargs: Any
) -> ndarray:
    """Diagonalize via scipy's dense ``eigh``; return only eigenvalues.

    Assumes a Hermitian matrix; returns real eigenvalues in ascending order.

    Parameters
    ----------
    hamiltonian:
        ndarray or qutip.Qobj to be diagonalized.
    evals_count:
        number of eigenvalues to return.
    **kwargs:
        optional settings passed to the diagonalization routine.

    Returns
    -------
    eigenvalues of the Hamiltonian.
    """
    dense_matrix = _cast_matrix(hamiltonian, "dense")

    # scipy's `eigh` stubs only accept numeric ndarrays / nested sequences. Our
    # `dense_matrix` is ndarray | csc_matrix | Any after `_cast_matrix`, which is valid at
    # runtime but not covered by those stubs — hence `arg-type`.
    # The stubs also declare a dtype-precision union return (float32|float64)
    # that doesn't match our bare `ndarray[Any, Any]` — hence `return-value`.
    evals = sp.linalg.eigh(
        dense_matrix,  # type: ignore[arg-type]
        subset_by_index=(0, evals_count - 1),
        eigvals_only=True,
        **kwargs,
    )
    return evals  # type: ignore[return-value]


def esys_scipy_dense(
    hamiltonian: ndarray | csc_matrix | Qobj, evals_count: int, **kwargs: Any
) -> tuple[ndarray, ndarray] | tuple[ndarray, QutipEigenstates]:
    """Diagonalize via scipy's dense ``eigh``; return eigenvalues and eigenvectors.

    Assumes a Hermitian matrix; returns real eigenvalues in ascending order.

    Parameters
    ----------
    hamiltonian:
        ndarray or qutip.Qobj to be diagonalized.
    evals_count:
        number of eigenvalues/vectors to return.
    **kwargs:
        optional settings passed to the diagonalization routine.

    Returns
    -------
    tuple of eigenvalues and eigenvectors. Eigenvectors are Qobjs if
    ``hamiltonian`` is a Qobj instance.
    """
    dense_matrix = _cast_matrix(hamiltonian, "dense")

    # See `evals_scipy_dense` above — same scipy-stubs input-type narrowness.
    evals, evecs = sp.linalg.eigh(dense_matrix, subset_by_index=(0, evals_count - 1), **kwargs)  # type: ignore[arg-type]

    evecs = (
        _convert_evecs_to_qobjs(evecs, hamiltonian)
        if isinstance(hamiltonian, Qobj)
        else evecs
    )

    return evals, evecs


def evals_scipy_sparse(
    hamiltonian: ndarray | csc_matrix | Qobj, evals_count: int, **kwargs: Any
) -> ndarray:
    """Diagonalize via scipy's sparse ``eigsh``; return only eigenvalues.

    Assumes a Hermitian sparse matrix; returns real eigenvalues in ascending
    order.

    Note the subtle ordering convention and its dependence on the
    ``return_eigenvectors`` parameter; see
    https://github.com/scipy/scipy/issues/9082 for details.

    Parameters
    ----------
    hamiltonian:
        ndarray or qutip.Qobj to be diagonalized.
    evals_count:
        number of eigenvalues to return.
    **kwargs:
        optional settings passed to the diagonalization routine.

    Returns
    -------
    eigenvalues of the Hamiltonian.
    """
    csc_matrix = _cast_matrix(hamiltonian, "sparse")

    options = _dict_merge(
        dict(
            which="SA",
            v0=settings.arpack_v0(hamiltonian.shape[0]),
            return_eigenvectors=False,
        ),
        kwargs,
        overwrite=True,
    )
    evals = sp.sparse.linalg.eigsh(csc_matrix, k=evals_count, **options)

    # eigsh's eigenvalue order depends on return_eigenvectors (scipy/scipy#9082) and
    # is not reliably ascending; sort explicitly to honor the documented convention.
    return np.sort(evals)


def esys_scipy_sparse(
    hamiltonian: ndarray | csc_matrix | Qobj, evals_count: int, **kwargs: Any
) -> tuple[ndarray, ndarray] | tuple[ndarray, QutipEigenstates]:
    """Diagonalize via scipy's sparse ``eigsh``; return eigenvalues and eigenvectors.

    Assumes a Hermitian sparse matrix; returns real eigenvalues in ascending
    order.

    Note the subtle ordering convention and its dependence on the
    ``return_eigenvectors`` parameter; see
    https://github.com/scipy/scipy/issues/9082 for details.

    This function ensures that:

    1. The same "random" starting vector ``v0`` is always used. Otherwise
       results show small run-to-run deviations, which is problematic for
       pytests.
    2. Degenerate eigenvalues are detected; when present, the corresponding
       eigenvectors are properly orthogonalized.

    TODO:
        Currently this is essentially a copy of ``spectrum_utils.eigsh_safe()``;
        the two should eventually be combined.

    Parameters
    ----------
    hamiltonian:
        ndarray or qutip.Qobj to be diagonalized.
    evals_count:
        number of eigenvalues/vectors to return.
    **kwargs:
        optional settings passed to the diagonalization routine.

    Returns
    -------
    tuple of eigenvalues and eigenvectors. Eigenvectors are Qobjs if
    ``hamiltonian`` is a Qobj instance.
    """
    csc_matrix = _cast_matrix(hamiltonian, "sparse")

    options = _dict_merge(
        dict(
            which="SA",
            v0=settings.arpack_v0(hamiltonian.shape[0]),
            return_eigenvectors=True,
        ),
        kwargs,
        overwrite=True,
    )
    evals, evecs = sp.sparse.linalg.eigsh(csc_matrix, k=evals_count, **options)

    # eigsh's eigenvalue order depends on return_eigenvectors (scipy/scipy#9082) and
    # is not reliably ascending; sort explicitly (keeping evecs aligned) so that, like
    # the dense path, the i-th returned state is the i-th lowest in energy.
    order = np.argsort(evals)
    evals, evecs = evals[order], evecs[:, order]

    if has_degeneracy(evals):
        evecs, _ = sp.linalg.qr(evecs, mode="economic")

    evecs = (
        _convert_evecs_to_qobjs(evecs, hamiltonian)
        if isinstance(hamiltonian, Qobj)
        else evecs
    )

    return evals, evecs


### primme based routines ####


def evals_primme_sparse(
    hamiltonian: ndarray | csc_matrix | Qobj, evals_count: int, **kwargs: Any
) -> ndarray:
    """Diagonalize via primme's sparse ``eigsh``; return only eigenvalues.

    Assumes a Hermitian sparse matrix; returns real eigenvalues in ascending
    order. Requires that the primme library is installed.

    Parameters
    ----------
    hamiltonian:
        ndarray or qutip.Qobj to be diagonalized.
    evals_count:
        number of eigenvalues to return.
    **kwargs:
        optional settings passed to the diagonalization routine.

    Returns
    -------
    eigenvalues of the Hamiltonian.
    """
    try:
        import primme
    except:
        raise ImportError("Package primme is not installed.")

    csc_matrix = _cast_matrix(hamiltonian, "sparse")

    options = _dict_merge(
        dict(
            which="SA",
            return_eigenvectors=False,
        ),
        kwargs,
        overwrite=True,
    )

    evals = primme.eigsh(csc_matrix, k=evals_count, **options)

    return evals


def esys_primme_sparse(
    hamiltonian: ndarray | csc_matrix | Qobj, evals_count: int, **kwargs: Any
) -> tuple[ndarray, ndarray] | tuple[ndarray, QutipEigenstates]:
    """Diagonalize via primme's sparse ``eigsh``; return eigenvalues and eigenvectors.

    Assumes a Hermitian sparse matrix; returns real eigenvalues in ascending
    order. Requires that the primme library is installed.

    Parameters
    ----------
    hamiltonian:
        ndarray or qutip.Qobj to be diagonalized.
    evals_count:
        number of eigenvalues/vectors to return.
    **kwargs:
        optional settings passed to the diagonalization routine.

    Returns
    -------
    tuple of eigenvalues and eigenvectors. Eigenvectors are Qobjs if
    ``hamiltonian`` is a Qobj instance.
    """
    try:
        import primme
    except:
        raise ImportError("Package primme is not installed.")

    csc_matrix = _cast_matrix(hamiltonian, "sparse")

    options = _dict_merge(
        dict(
            which="SA",
            return_eigenvectors=True,
        ),
        kwargs,
        overwrite=True,
    )

    evals, evecs = primme.eigsh(csc_matrix, k=evals_count, **options)

    evecs = (
        _convert_evecs_to_qobjs(evecs, hamiltonian)
        if isinstance(hamiltonian, Qobj)
        else evecs
    )

    return evals, evecs


### cupy based routines ####


def evals_cupy_dense(
    hamiltonian: ndarray | csc_matrix | Qobj, evals_count: int, **kwargs: Any
) -> ndarray:
    """Diagonalize via cupy's dense ``eigvalsh``; return only eigenvalues.

    Assumes a Hermitian matrix; returns real eigenvalues in ascending order.
    Requires that the cupy library is installed.

    Parameters
    ----------
    hamiltonian:
        ndarray or qutip.Qobj to be diagonalized.
    evals_count:
        number of eigenvalues to return.
    **kwargs:
        optional settings passed to the diagonalization routine.

    Returns
    -------
    eigenvalues of the Hamiltonian.
    """
    try:
        import cupy as cp
    except:
        raise ImportError("Package cupy is not installed.")

    dense_matrix = _cast_matrix(hamiltonian, "dense")

    evals_gpu = cp.linalg.eigvalsh(cp.asarray(dense_matrix), **kwargs)
    cp.cuda.Stream.null.synchronize()  # wait for GPU to finish

    return evals_gpu[:evals_count].get()


def esys_cupy_dense(
    hamiltonian: ndarray | csc_matrix | Qobj, evals_count: int, **kwargs: Any
) -> tuple[ndarray, ndarray] | tuple[ndarray, QutipEigenstates]:
    """Diagonalize via cupy's dense ``eigh``; return eigenvalues and eigenvectors.

    Assumes a Hermitian matrix; returns real eigenvalues in ascending order.
    Requires that the cupy library is installed.

    Parameters
    ----------
    hamiltonian:
        ndarray or qutip.Qobj to be diagonalized.
    evals_count:
        number of eigenvalues/vectors to return.
    **kwargs:
        optional settings passed to the diagonalization routine.

    Returns
    -------
    tuple of eigenvalues and eigenvectors. Eigenvectors are Qobjs if
    ``hamiltonian`` is a Qobj instance.
    """
    try:
        import cupy as cp
    except:
        raise ImportError("Package cupy is not installed.")

    dense_matrix = _cast_matrix(hamiltonian, "dense")

    evals_gpu, evecs_gpu = cp.linalg.eigh(cp.asarray(dense_matrix), **kwargs)
    cp.cuda.Stream.null.synchronize()  # wait for GPU to finish

    evals, evecs = evals_gpu[:evals_count].get(), evecs_gpu[:, :evals_count].get()

    evecs = (
        _convert_evecs_to_qobjs(evecs, hamiltonian)
        if isinstance(hamiltonian, Qobj)
        else evecs
    )

    return evals, evecs


def evals_cupy_sparse(
    hamiltonian: ndarray | csc_matrix | Qobj, evals_count: int, **kwargs: Any
) -> ndarray:
    """Diagonalize via cupy's sparse ``eigsh``; return only eigenvalues.

    Assumes a Hermitian sparse matrix; returns real eigenvalues in ascending
    order. Requires that the cupy library (including cupyx) is installed.

    Parameters
    ----------
    hamiltonian:
        ndarray or qutip.Qobj to be diagonalized.
    evals_count:
        number of eigenvalues to return.
    **kwargs:
        optional settings passed to the diagonalization routine.

    Returns
    -------
    eigenvalues of the Hamiltonian.
    """
    try:
        import cupy as cp

        from cupyx.scipy.sparse import csc_matrix as cp_csc_matrix
        from cupyx.scipy.sparse.linalg import eigsh
    except:
        raise ImportError("Package cupyx (part of cupy) is not installed.")

    csc_matrix = cp_csc_matrix(_cast_matrix(hamiltonian, "sparse"))

    options = _dict_merge(
        dict(
            which="SA",
            return_eigenvectors=False,
        ),
        kwargs,
        overwrite=True,
    )
    evals_gpu = eigsh(csc_matrix, k=evals_count, **options)

    # return evals_gpu.get()[::-1]
    return evals_gpu.get()


def esys_cupy_sparse(
    hamiltonian: ndarray | csc_matrix | Qobj, evals_count: int, **kwargs: Any
) -> tuple[ndarray, ndarray] | tuple[ndarray, QutipEigenstates]:
    """Diagonalize via cupy's sparse ``eigsh``; return eigenvalues and eigenvectors.

    Assumes a Hermitian sparse matrix; returns real eigenvalues in ascending
    order. Requires that the cupy library (including cupyx) is installed.

    Parameters
    ----------
    hamiltonian:
        ndarray or qutip.Qobj to be diagonalized.
    evals_count:
        number of eigenvalues/vectors to return.
    **kwargs:
        optional settings passed to the diagonalization routine.

    Returns
    -------
    tuple of eigenvalues and eigenvectors. Eigenvectors are Qobjs if
    ``hamiltonian`` is a Qobj instance.
    """
    try:
        import cupy as cp

        from cupyx.scipy.sparse import csc_matrix as cp_csc_matrix
        from cupyx.scipy.sparse.linalg import eigsh
    except:
        raise ImportError("Package cupyx (part of cupy) is not installed.")

    csc_matrix = cp_csc_matrix(_cast_matrix(hamiltonian, "sparse"))

    options = _dict_merge(
        dict(
            which="SA",
            return_eigenvectors=True,
        ),
        kwargs,
        overwrite=True,
    )
    evals_gpu, evecs_gpu = eigsh(csc_matrix, k=evals_count, **options)

    evals, evecs = evals_gpu.get(), evecs_gpu.get()

    evecs = (
        _convert_evecs_to_qobjs(evecs, hamiltonian)
        if isinstance(hamiltonian, Qobj)
        else evecs
    )

    return evals, evecs


### jax based routines ####


def evals_jax_dense(
    hamiltonian: ndarray | csc_matrix | Qobj, evals_count: int, **kwargs: Any
) -> ndarray:
    """Diagonalize via jax's dense ``jax.scipy.linalg.eigh``; return only eigenvalues.

    Assumes a Hermitian matrix; returns real eigenvalues in ascending order.

    If available, different backends/devices (e.g., particular GPUs) can be
    selected through jax's interface; see
    https://jax.readthedocs.io/en/latest/user_guides.html.

    Note that jax's documentation is inconsistent: ``eigvals`` and/or
    ``subset_by_index`` appear not to be implemented. As a workaround, we
    compute all eigenvalues and then return only the requested subset.

    Parameters
    ----------
    hamiltonian:
        ndarray or qutip.Qobj to be diagonalized.
    evals_count:
        number of eigenvalues to return.
    **kwargs:
        optional settings passed to the diagonalization routine.

    Returns
    -------
    eigenvalues of the Hamiltonian.
    """
    try:
        import jax

        # jax defaults to single precision, but we need to default to double precision
        jax.config.update("jax_enable_x64", True)
    except:
        raise ImportError("Package jax is not installed.")

    dense_matrix = _cast_matrix(hamiltonian, "dense")

    # We explicitly cast to a numpy array
    evals = np.asarray(jax.scipy.linalg.eigh(dense_matrix, eigvals_only=True, **kwargs))

    # In eigh, the eigvals options is not currently implemented, although listed
    # in the jax docs, hence we have to "manually" only return the number of
    # evals that the user requested. We also "cast" to a numpy array via np.asarray.
    return np.asarray(evals[:evals_count])


def esys_jax_dense(
    hamiltonian: ndarray | csc_matrix | Qobj, evals_count: int, **kwargs: Any
) -> tuple[ndarray, ndarray] | tuple[ndarray, QutipEigenstates]:
    """Diagonalize via jax's dense ``jax.scipy.linalg.eigh``; return evals and evecs.

    Assumes a Hermitian matrix; returns real eigenvalues in ascending order.

    If available, different backends/devices (e.g., particular GPUs) can be
    selected through jax's interface; see
    https://jax.readthedocs.io/en/latest/user_guides.html.

    Note that jax's documentation is inconsistent: ``eigvals`` and/or
    ``subset_by_index`` appear not to be implemented. As a workaround, we
    compute all eigenvalues and eigenvectors and then return only the
    requested subset.

    Parameters
    ----------
    hamiltonian:
        ndarray or qutip.Qobj to be diagonalized.
    evals_count:
        number of eigenvalues/vectors to return.
    **kwargs:
        optional settings passed to the diagonalization routine.

    Returns
    -------
    tuple of eigenvalues and eigenvectors. Eigenvectors are Qobjs if
    ``hamiltonian`` is a Qobj instance.
    """
    try:
        import jax

        # jax defaults to single precision, but we need to default to double precision
        jax.config.update("jax_enable_x64", True)
    except:
        raise ImportError("Package jax is not installed.")

    dense_matrix = _cast_matrix(hamiltonian, "dense")

    evals, evecs = jax.scipy.linalg.eigh(dense_matrix, eigvals_only=False, **kwargs)

    # In eigh, the eigvals options is not currently implemented, although listed
    # in the jax docs, hence we only "manually" select the number of evals/evecs
    # that the user requested. We also "cast" to a numpy array via np.asarray.
    evals, evecs = np.asarray(evals[:evals_count]), np.asarray(evecs[:, :evals_count])

    evecs = (
        _convert_evecs_to_qobjs(evecs, hamiltonian)
        if isinstance(hamiltonian, Qobj)
        else evecs
    )
    return evals, evecs


def _cuquantum_eigensolver(hamiltonian: Qobj, evals_count: int, **kwargs: Any) -> Any:
    """Run cuDensityMat's Krylov eigensolver and return its native result.

    The solver uses scqubits' shared cuQuantum workstream and the ``CUQUANTUM_*``
    Krylov parameters in :mod:`scqubits.settings`. Normalized states drawn from a
    fixed seed are generated as the initial Krylov vectors, so repeated solves start
    from the same vectors.

    Parameters
    ----------
    hamiltonian:
        qutip.Qobj Hamiltonian to be diagonalized.
    evals_count:
        number of eigenpairs to calculate
    kwargs:
        not accepted. Unexpected keywords raise ``TypeError``.

    Returns
    -------
    OperatorSpectrumResult
        native cuDensityMat result containing eigenvalues, eigenstates, and residuals

    Raises
    ------
    TypeError
        If any keyword arguments are passed.
    RuntimeError
        If the solver runs out of restarts before it has converged.
    """
    if kwargs:
        names = ", ".join(repr(name) for name in kwargs)
        raise TypeError(
            "The cuQuantum eigensolver received unexpected keyword arguments: "
            f"{names}. Remove them."
        )
    try:
        import cupy
        import cuquantum.densitymat as cudm
        from qutip_cuquantum import CuQobjEvo
    except ImportError as exc:
        raise ImportError(
            "cuQuantum eigensolvers require cupy, qutip-cuquantum, and cuquantum "
            "with CUDA support."
        ) from exc

    workstream = get_cuquantum_workstream()

    subsys_dims = hamiltonian.dims[0]
    hspace_dim = hamiltonian.shape[0]

    allowed_num_eigvals = max_eigvals(hspace_dim)
    if evals_count > allowed_num_eigvals:
        raise ValueError(
            f"Too many eigenvalues requested. Maximum number of eigenvalues "
            f"allowed is {allowed_num_eigvals}. Reduce the number of "
            f"eigenvalues requested, or reduce "
            f"scqubits.settings.CUQUANTUM_MIN_KRYLOV_BLOCK_SIZE and "
            f"scqubits.settings.CUQUANTUM_MAX_BUFFER_RATIO."
        )

    config = cudm.OperatorSpectrumConfig(
        min_krylov_block_size=settings.CUQUANTUM_MIN_KRYLOV_BLOCK_SIZE,
        max_buffer_ratio=settings.CUQUANTUM_MAX_BUFFER_RATIO,
        max_restarts=settings.CUQUANTUM_MAX_RESTARTS,
    )

    batch_size = 1  # OperatorSpectrumSolver currently supports only non-batched states.

    # Fixed seed, so every solve starts from the same Krylov vectors. The generator is
    # local, and cupy's global random state is left untouched. The draws are
    # real-valued.
    rng = cupy.random.default_rng(settings._SEED)
    seed_states = []
    for _ in range(evals_count):
        seed_state = cudm.DensePureState(
            workstream, subsys_dims, batch_size, "complex128"
        )
        seed_state.allocate_storage()
        seed_state.storage[:] = rng.standard_normal(hspace_dim * batch_size)
        norm = seed_state.norm()
        seed_state.inplace_scale(1.0 / cupy.sqrt(norm))
        seed_states.append(seed_state)

    # Convert through CuQobjEvo until a dedicated conversion function is available.
    cudm_operator = CuQobjEvo(qt.QobjEvo(hamiltonian)).operator
    spectrum = cudm.OperatorSpectrumSolver(
        cudm_operator, which="SA", hermitian=True, config=config
    )
    spectrum.prepare(workstream, seed_states[0], max_num_eigvals=evals_count)
    tol = 1e-8
    result = spectrum.compute(t=0.0, params=None, states=seed_states, tol=tol)
    # The solver returns normally when it runs out of restarts, converged or not.
    residual = result.residual_norms.max()
    if not residual <= tol:
        raise RuntimeError(
            f"The cuQuantum eigensolver ran out of restarts before it converged: "
            f"the largest residual is {residual:.1e}, above the tolerance {tol:.0e}. "
            f"Increase scqubits.settings.CUQUANTUM_MAX_RESTARTS or "
            f"scqubits.settings.CUQUANTUM_MAX_BUFFER_RATIO."
        )
    return result


def evals_cuquantum(hamiltonian: Qobj, evals_count: int, **kwargs: Any) -> ndarray:
    """Diagonalization based on cuDensityMat's Krylov eigensolver.

    Only eigenvalues are returned. Requires that cupy, qutip-cuquantum, and
    cuQuantum are installed.

    Parameters
    ----------
    hamiltonian:
        qutip.Qobj Hamiltonian to be diagonalized
    evals_count:
        number of eigenvalues to return
    kwargs:
        not accepted. Unexpected keywords raise ``TypeError``.

    Returns
    -------
        lowest requested eigenvalues of the Hamiltonian

    Raises
    ------
    TypeError
        If any keyword arguments are passed.
    RuntimeError
        If the solver runs out of restarts before it has converged.
    """
    result = _cuquantum_eigensolver(hamiltonian, evals_count, **kwargs)
    return result.evals[:, 0].get()


def esys_cuquantum(
    hamiltonian: Qobj, evals_count: int, **kwargs: Any
) -> tuple[ndarray, QutipEigenstates]:
    """Diagonalization based on cuDensityMat's Krylov eigensolver.

    Both eigenvalues and eigenvectors are returned. Requires that cupy,
    qutip-cuquantum, and cuQuantum are installed.

    Parameters
    ----------
    hamiltonian:
        qutip.Qobj Hamiltonian to be diagonalized
    evals_count:
        number of eigenvalues and eigenvectors to return
    kwargs:
        not accepted. Unexpected keywords raise ``TypeError``.

    Returns
    -------
        lowest requested eigenvalues and corresponding eigenvectors as Qobj instances

    Raises
    ------
    TypeError
        If any keyword arguments are passed.
    RuntimeError
        If the solver runs out of restarts before it has converged.
    """
    result = _cuquantum_eigensolver(hamiltonian, evals_count, **kwargs)
    from qutip_cuquantum import CuState

    subsys_dims = hamiltonian.dims[0]

    evals = result.evals[:, 0].get()
    evecs = np.empty((evals_count,), dtype=object)

    for i, evec in enumerate(result.evecs):
        evecs[i] = Qobj(
            CuState(evec).to_array(),
            dims=[subsys_dims, [1]],
        )

    return evals, evecs.view(QutipEigenstates)


# Default values of various noise constants and parameters.
DIAG_METHODS: dict[str, Callable[..., Any]] = {
    # scipy dense
    "evals_scipy_dense": evals_scipy_dense,
    "esys_scipy_dense": esys_scipy_dense,
    # scipy sparse
    "evals_scipy_sparse": evals_scipy_sparse,
    "esys_scipy_sparse": esys_scipy_sparse,
    "evals_scipy_sparse_SM": lambda hamiltonian, evals_count, **kwargs: evals_scipy_sparse(
        hamiltonian,
        evals_count,
        **_dict_merge(dict(which="SM"), kwargs, overwrite=True),
    ),
    "esys_scipy_sparse_SM": lambda hamiltonian, evals_count, **kwargs: esys_scipy_sparse(
        hamiltonian,
        evals_count,
        **_dict_merge(dict(which="SM"), kwargs, overwrite=True),
    ),
    "evals_scipy_sparse_LA_shift-inverse": lambda hamiltonian, evals_count, **kwargs: evals_scipy_sparse(
        hamiltonian,
        evals_count,
        **_dict_merge(dict(which="LA", sigma=0), kwargs, overwrite=True),
    ),
    "esys_scipy_sparse_LA_shift-inverse": lambda hamiltonian, evals_count, **kwargs: esys_scipy_sparse(
        hamiltonian,
        evals_count,
        **_dict_merge(dict(which="LA", sigma=0), kwargs, overwrite=True),
    ),
    "evals_scipy_sparse_LM_shift-inverse": lambda hamiltonian, evals_count, **kwargs: evals_scipy_sparse(
        hamiltonian,
        evals_count,
        **_dict_merge(dict(which="LM", sigma=0), kwargs, overwrite=True),
    ),
    "esys_scipy_sparse_LM_shift-inverse": lambda hamiltonian, evals_count, **kwargs: esys_scipy_sparse(
        hamiltonian,
        evals_count,
        **_dict_merge(dict(which="LM", sigma=0), kwargs, overwrite=True),
    ),
    # primme sparse
    "evals_primme_sparse": evals_primme_sparse,
    "esys_primme_sparse": esys_primme_sparse,
    "evals_primme_sparse_SM": lambda hamiltonian, evals_count, **kwargs: evals_primme_sparse(
        hamiltonian=hamiltonian,
        evals_count=evals_count,
        **_dict_merge(dict(which="SM"), kwargs, overwrite=True),
    ),
    "esys_primme_sparse_SM": lambda hamiltonian, evals_count, **kwargs: esys_primme_sparse(
        hamiltonian,
        evals_count,
        **_dict_merge(dict(which="SM"), kwargs, overwrite=True),
    ),
    "evals_primme_sparse_LA_shift-inverse": lambda hamiltonian, evals_count, **kwargs: evals_primme_sparse(
        hamiltonian=hamiltonian,
        evals_count=evals_count,
        **_dict_merge(dict(which="LA", sigma=0), kwargs, overwrite=True),
    ),
    "esys_primme_sparse_LA_shift-inverse": lambda hamiltonian, evals_count, **kwargs: esys_primme_sparse(
        hamiltonian=hamiltonian,
        evals_count=evals_count,
        **_dict_merge(dict(which="LA", sigma=0), kwargs, overwrite=True),
    ),
    "evals_primme_sparse_LM_shift-inverse": lambda hamiltonian, evals_count, **kwargs: evals_primme_sparse(
        hamiltonian=hamiltonian,
        evals_count=evals_count,
        **_dict_merge(dict(which="LM", sigma=0), kwargs, overwrite=True),
    ),
    "esys_primme_sparse_LM_shift-inverse": lambda hamiltonian, evals_count, **kwargs: esys_primme_sparse(
        hamiltonian=hamiltonian,
        evals_count=evals_count,
        **_dict_merge(dict(which="LM", sigma=0), kwargs, overwrite=True),
    ),
    # cupy dense
    "evals_cupy_dense": evals_cupy_dense,
    "esys_cupy_dense": esys_cupy_dense,
    # cupy sparse
    "evals_cupy_sparse": evals_cupy_sparse,
    "esys_cupy_sparse": esys_cupy_sparse,
    # jax dense
    "evals_jax_dense": evals_jax_dense,
    "esys_jax_dense": esys_jax_dense,
    # cuquantum
    "evals_cuquantum": evals_cuquantum,
    "esys_cuquantum": esys_cuquantum,
}
