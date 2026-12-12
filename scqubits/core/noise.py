# noise.py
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

import math
import warnings

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import qutip as qt
import scipy as sp

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnchoredText
from numpy import ndarray
from scipy.sparse import csc_matrix

import scqubits.core.units as units
import scqubits.settings as settings
import scqubits.utils.plotting as plotting

from scqubits.core.storage import SpectrumData
from scqubits.settings import matplotlib_settings
from scqubits.utils.misc import Qobj_to_scipy_csc_matrix, is_matrix_data

# flag that lets us show a warning about the default t1 behavior
# (i.e., total=True setting) only once. Using the standard warnings
# filtering does not seem to work in jupyter.
_t1_default_warning_given_flag = False


def calc_therm_ratio(
    omega: float, T: float, omega_in_standard_units: bool = False
) -> float:
    r"""Return the thermal ratio :math:`\beta \omega = \hbar \omega / (k_B T)`.

    Converts ``omega`` from system units to standard units before evaluating.

    Parameters
    ----------
    omega:
        angular frequency in system units.
    T:
        temperature in Kelvin.
    omega_in_standard_units:
        whether ``omega`` is already given in standard units (i.e. Hz).

    Returns
    -------
    Dimensionless thermal ratio :math:`\\hbar \\omega / (k_B T)`.
    """
    omega = units.to_standard_units(omega) if not omega_in_standard_units else omega
    return (sp.constants.hbar * omega) / (sp.constants.k * T)


def convert_eV_to_Hz(val: float) -> float:
    r"""Convert a value in electron volts to Hz.

    Parameters
    ----------
    val:
        number in electron volts.

    Returns
    -------
    number in Hz.
    """
    return val * sp.constants.e / sp.constants.h


# Default values of various noise constants and parameters.
NOISE_PARAMS = {
    "A_flux": 1e-6,  # Flux noise strength. Units: Phi_0
    "A_ng": 1e-4,  # Charge noise strength. Units of charge e
    "A_cc": 1e-7,  # Critical current noise strength. Units of critical current I_c
    "omega_low": 1e-9 * 2 * np.pi,  # Low frequency cutoff. Units: 2pi GHz
    "omega_high": 3 * 2 * np.pi,  # High frequency cutoff. Units: 2pi GHz
    "Delta": 3.4e-4,  # Superconducting gap for aluminum (at T=0). Units: eV
    "x_qp": 3e-6,  # Quasiparticles density (see for example Pol et al 2014)
    "t_exp": 1e4,  # Measurement time. Units: ns
    "R_0": 50,  # Characteristic impedance of a transmission line. Units: Ohms
    "T": 0.015,  # Typical temperature for a superconducting circuit experiment. Units: K
    "M": 400,  # Mutual inductance between qubit and a flux line. Units: \Phi_0 / Ampere
    # Note, in some papers a superconducting quantum
    # resistance is used, and defined as: h/(2e)^2
}
CONSTANTS = {
    "R_k": sp.constants.h
    / sp.constants.e**2.0,  # Normal quantum resistance, aka Klitzing constant.
}


def _effective_noise_options(
    channels: list, common: dict, method: str, *, stacklevel: int = 3
) -> tuple[list, dict]:
    """Warn once per effective calculation or sweep, without changing caller inputs."""
    if "get_rate" not in common and not any(
        isinstance(channel, tuple) and "get_rate" in channel[1] for channel in channels
    ):
        return channels, common

    warnings.warn(
        f"{method}() ignores 'get_rate' in common_noise_options and channel-specific "
        f"options. Pass get_rate directly to {method}() to select rates (True) "
        "or times (False).",
        UserWarning,
        stacklevel=stacklevel,
    )
    # Effective plots call the calculation at every point. Strip ignored keys
    # before the sweep so those calls do not repeat the warning.
    common = common.copy()
    common.pop("get_rate", None)
    channels = list(channels)
    for idx, channel in enumerate(channels):
        if isinstance(channel, tuple) and "get_rate" in channel[1]:
            options = channel[1].copy()
            del options["get_rate"]
            channels[idx] = (channel[0], options)
    return channels, common


class NoisySystem(ABC):
    """Mixin base class providing noise-channel and coherence-time methods.

    Subclasses must implement :meth:`supported_noise_channels` and
    :meth:`set_and_return`. Concrete qubit classes inherit this mixin to gain
    :math:`T_1`, :math:`T_\\phi`, and effective coherence-time methods, along
    with associated plotting utilities.
    """

    @classmethod
    @abstractmethod
    def supported_noise_channels(cls) -> list[str]:
        """Return the list of noise-channel method names supported by this system."""

    @abstractmethod
    def set_and_return(self, attr_name: str, value: Any) -> object:
        """Set attribute ``attr_name`` to ``value`` and return ``self``.

        Parameters
        ----------
        attr_name:
            name of the attribute to update.
        value:
            new value to assign to the attribute.
        """

    @classmethod
    def effective_noise_channels(cls) -> list[str]:
        """Return list of noise channels used in effective-noise calculations.

        These channels are used when computing the effective coherence times
        via :meth:`t1_effective` and :meth:`t2_effective`.
        """
        return cls.supported_noise_channels()

    @mpl.rc_context(matplotlib_settings)
    def plot_coherence_vs_paramvals(
        self,
        param_name: str,
        param_vals: ndarray,
        noise_channels: str | list[str] | list[tuple[str, dict]] | None = None,
        common_noise_options: dict | None = None,
        spectrum_data: SpectrumData | None = None,
        scale: float = 1,
        num_cpus: int | None = None,
        *,
        get_rate: bool | None = None,
        **kwargs,
    ) -> tuple[Figure, Axes | ndarray]:
        r"""Show coherence-vs-parameter plots for the qubit's noise channels.

        For example, assuming `qubit` is a qubit object with :attr:`flux` being one of its
        parameters, one can see how coherence due to various noise channels vary as
        the :attr:`flux` changes::

            qubit.plot_coherence_vs_paramvals(param_name='flux',
                                              param_vals=np.linspace(-0.5, 0.5, 100),
                                              scale=1e-3,
                                              ylabel=r"$\mu s$");

        Parameters
        ----------
        param_name:
            name of the parameter to be varied.
        param_vals:
            parameter values to be plugged in.
        noise_channels:
            channels to be plotted; if ``None``, the noise channels returned
            by :meth:`supported_noise_channels` are used.
        common_noise_options:
            common options used when calculating coherence times.
        spectrum_data:
            spectral data used during noise calculations.
        scale:
            a number that all data is multiplied by before being plotted.
        num_cpus:
            number of cores to be used for computation.
        get_rate:
            plot rates (``True``) or coherence times (``False``). If omitted
            or ``None``, use ``common_noise_options['get_rate']`` if present,
            otherwise plot times. An explicit value overrides a conflicting
            common setting with a warning. Channel-specific settings take
            precedence over both.

        Returns
        -------
        Matplotlib ``Figure`` and ``Axes`` (or array of axes) for the
        rendered plot, suitable for further customisation.
        """
        num_cpus = num_cpus or settings.NUM_CPUS
        common_noise_options = (
            {} if common_noise_options is None else common_noise_options
        )
        if get_rate is not None:
            if (
                "get_rate" in common_noise_options
                and common_noise_options["get_rate"] != get_rate
            ):
                warnings.warn(
                    "Conflicting 'get_rate' values in plot_coherence_vs_paramvals() "
                    "and common_noise_options. Using the directly supplied "
                    f"get_rate={get_rate}.",
                    UserWarning,
                    stacklevel=3,  # account for the rc_context wrapper
                )
            common_noise_options = {**common_noise_options, "get_rate": get_rate}

        # if we're not told what channels to consider, just use the supported list
        noise_channels = (
            self.supported_noise_channels()
            if noise_channels is None
            else noise_channels
        )

        # if we only have a single noise channel to consider (and hence are given a
        # str), put it into a one element list
        noise_channels = cast(
            list,
            ([noise_channels] if isinstance(noise_channels, str) else noise_channels),
        )

        if spectrum_data is None:
            # We have to figure out the largest energy level involved in the
            # calculations, to know how many levels we need from the diagonalization.
            # This may be hidden in noise-channel-specific options, so have to search
            # through those, if any were given.
            max_level = max(
                common_noise_options.get("i", 1), common_noise_options.get("j", 1)
            )
            for noise_channel in noise_channels:
                if isinstance(noise_channel, tuple):
                    opts = noise_channel[1]
                    max_level = max(max_level, opts.get("i", 1), opts.get("j", 1))

            spectrum_data = self.get_spectrum_vs_paramvals(  # type: ignore[attr-defined]
                param_name,
                param_vals,
                evals_count=max_level + 1,
                subtract_ground=True,
                get_eigenstates=True,
                filename=None,
                num_cpus=num_cpus,
            )

        # figure out how many plots we need to produce
        plot_grid = (
            (1, 1)
            if len(noise_channels) == 1
            else (math.ceil(len(noise_channels) / 2), 2)
        )

        # figure out how large the figure should be, based on how many plots we have.
        # We currently assume 2 plots per row
        figsize = kwargs.get(
            "figsize", (4, 3) if plot_grid == (1, 1) else (8, 3 * plot_grid[0])
        )

        # If axes was given in fig_ax, it should support the plot structure
        # consistent with plot_grid, otherwise the plotting routine below, will fail
        fig, axes = kwargs.get("fig_ax") or plt.subplots(*plot_grid, figsize=figsize)

        plotting_options = {
            "xlabel": param_name,
            "yscale": "log",
            "grid": True,
        }
        plotting_options.update(
            {
                key: value
                for (key, value) in kwargs.items()
                if key not in ["fig_ax", "figsize"]
            }
        )

        # remember current value of param_name
        current_val = getattr(self, param_name)

        try:
            for channel_idx, noise_channel in enumerate(cast(list, noise_channels)):
                if isinstance(noise_channel, str):
                    noise_channel_method = noise_channel
                    options = common_noise_options
                elif isinstance(noise_channel, tuple):
                    noise_channel_method = noise_channel[0]
                    options = {**common_noise_options, **noise_channel[1]}
                else:
                    raise ValueError(
                        "The `noise_channels` argument should be one of {str, list of str,"
                        " or list of tuples}."
                    )

                noise_vals = np.asarray(
                    [
                        getattr(
                            self.set_and_return(param_name, param_val),
                            noise_channel_method,
                        )(
                            esys=(
                                spectrum_data.energy_table[param_idx, :],
                                spectrum_data.state_table[param_idx],  # type: ignore[index]
                            ),
                            **options,
                        )
                        for param_idx, param_val in enumerate(param_vals)
                    ]
                )
                ax = axes.ravel()[channel_idx] if len(noise_channels) > 1 else axes
                channel_plot = plotting_options.copy()
                channel_plot["fig_ax"] = fig, ax
                channel_plot["title"] = noise_channel_method
                plot_rate = options.get("get_rate", False)
                if not plot_rate and scale == 1:
                    channel_plot.setdefault("ylabel", units.get_units_time_label())
                plotting.data_vs_paramvals(
                    param_vals, scale * noise_vals, label_list=None, **channel_plot
                )
                # Check for negligible rates before applying the user's plot scale.
                if np.all(noise_vals < 1e-12 if plot_rate else noise_vals > 1e12):
                    ax.get_lines()[0].set_color("0.8")
                    at = AnchoredText(
                        "subdominant noise channel",
                        frameon=False,
                        loc="center",
                    )
                    ax.add_artist(at)
        finally:
            setattr(self, param_name, current_val)

        if len(noise_channels) > 1 and len(noise_channels) % 2:
            axes.ravel()[-1].set_axis_off()

        fig.tight_layout()
        return fig, axes

    @mpl.rc_context(matplotlib_settings)
    def plot_t1_effective_vs_paramvals(
        self,
        param_name: str,
        param_vals: ndarray,
        noise_channels: str | list[str] | list[tuple[str, dict]] | None = None,
        common_noise_options: dict | None = None,
        spectrum_data: SpectrumData | None = None,
        get_rate: bool = False,
        scale: float = 1,
        num_cpus: int | None = None,
        **kwargs,
    ) -> tuple[Figure, Axes]:
        r"""Plot effective :math:`T_1` coherence time (rate) vs. changing parameter.

        The effective :math:`T_1` is calculated by considering a variety of
        depolarizing noise channels, according to the formula:

        .. math::
            \frac{1}{T_{1}^{\rm eff}} = \sum_k \frac{1}{T_{1}^{k}}

        where :math:`k` runs over the channels that can contribute to the effective
        noise. By default, all depolarizing noise channels returned by
        :meth:`effective_noise_channels` are included.

        For example, assuming `qubit` is a qubit object with :attr:`flux` being one of its
        parameters, one can see how the effective :math:`T_1` varies as the :attr:`flux`
        changes::

            qubit.plot_t1_effective_vs_paramvals(param_name='flux',
                                                 param_vals=np.linspace(-0.5, 0.5, 100),
                                                );

        Parameters
        ----------
        param_name:
            name of the parameter to be varied.
        param_vals:
            parameter values to be plugged in.
        noise_channels:
            channels to include; if ``None``, the depolarizing (``t1``)
            channels returned by :meth:`effective_noise_channels` are used.
        common_noise_options:
            common options used when calculating coherence times.
        spectrum_data:
            spectral data used during noise calculations.
        get_rate:
            whether to plot the rate (``True``) or the time (``False``).
            Pass this argument directly. A ``get_rate`` entry in
            ``common_noise_options`` or channel-specific options is ignored
            with a warning.
        scale:
            a number that all data is multiplied by before being plotted.
        num_cpus:
            number of cores to be used for computation.

        Returns
        -------
        Matplotlib ``Figure`` and ``Axes`` (or array of axes) for the
        rendered plot, suitable for further customisation.
        """
        num_cpus = num_cpus or settings.NUM_CPUS
        common_noise_options = (
            {} if common_noise_options is None else common_noise_options
        )

        # If we're not given channels to consider, just use the effective noise
        # channel list that correspond to t1 processes
        noise_channels = (
            [
                channel
                for channel in self.effective_noise_channels()
                if channel.startswith("t1")
            ]
            if noise_channels is None
            else noise_channels
        )

        # if we only have a single noise channel to consider (and hence are given a
        # str), put it into a one element list
        noise_channels = (
            [noise_channels] if isinstance(noise_channels, str) else noise_channels
        )
        noise_channels, common_noise_options = _effective_noise_options(
            noise_channels,
            common_noise_options,
            "plot_t1_effective_vs_paramvals",
            stacklevel=4,
        )

        if spectrum_data is None:
            # We have to figure out the largest energy level involved in the
            # calculations, to know how many levels we need from the diagonalization.
            # This may be hidden in noise-channel-specific options, so have to search
            # through those, if any were given.
            max_level = max(
                common_noise_options.get("i", 1), common_noise_options.get("j", 1)
            )
            for noise_channel in noise_channels:
                if isinstance(noise_channel, tuple):
                    opts = noise_channel[1]
                    max_level = max(max_level, opts.get("i", 1), opts.get("j", 1))

            spectrum_data = self.get_spectrum_vs_paramvals(  # type: ignore[attr-defined]
                param_name,
                param_vals,
                evals_count=max_level + 1,
                subtract_ground=True,
                get_eigenstates=True,
                filename=None,
                num_cpus=num_cpus,
            )

        # remember current value of param_name
        current_val = getattr(self, param_name)

        # calculate the noise over the full param span in param_vals
        try:
            noise_vals = np.asarray(
                [
                    scale
                    * self.set_and_return(
                        param_name, param_val
                    ).t1_effective(  # type: ignore[attr-defined]
                        noise_channels=noise_channels,
                        common_noise_options=common_noise_options,
                        esys=(
                            spectrum_data.energy_table[param_idx, :],
                            spectrum_data.state_table[param_idx],  # type: ignore[index]
                        ),
                        get_rate=get_rate,
                    )
                    for param_idx, param_val in enumerate(param_vals)
                ]
            )
        finally:
            setattr(self, param_name, current_val)

        plotting_options = {
            "title": "t1_effective",
            "xlabel": param_name,
            "yscale": "log",
            "grid": True,
        }
        if "fig_ax" not in kwargs.keys():
            plotting_options["fig_ax"] = plt.subplots(1)

        # Add a ylabel if we are plotting coherence times
        # and if scale is exactly 1
        if not get_rate and scale == 1:
            plotting_options["ylabel"] = units.get_units_time_label()

        # Users can overwrite plotting options
        plotting_options.update(kwargs)

        fig, axes = plotting.data_vs_paramvals(
            param_vals, noise_vals, **plotting_options  # type: ignore[arg-type]
        )

        fig.tight_layout()

        return fig, axes

    @mpl.rc_context(matplotlib_settings)
    def plot_t2_effective_vs_paramvals(
        self,
        param_name: str,
        param_vals: ndarray,
        noise_channels: str | list[str] | list[tuple[str, dict]] | None = None,
        common_noise_options: dict | None = None,
        spectrum_data: SpectrumData | None = None,
        get_rate: bool = False,
        scale: float = 1,
        num_cpus: int | None = None,
        **kwargs,
    ) -> tuple[Figure, Axes]:
        r"""Plot effective :math:`T_2` coherence time (rate) vs. changing parameter.

        The effective :math:`T_2` is calculated from both pure dephasing and
        depolarization channels, according to the formula:

        .. math::
            \frac{1}{T_{2}^{\rm eff}} = \sum_k \frac{1}{T_{\phi}^{k}}
            +  \frac{1}{2} \sum_j \frac{1}{T_{1}^{j}}

        where :math:`k` (:math:`j`) runs over the relevant pure dephasing
        (depolarization) channels that can contribute to the effective noise.
        By default, all noise channels returned by
        :meth:`effective_noise_channels` are included.

        For example, assuming `qubit` is a qubit object with :attr:`flux` being one of its
        parameters, one can see how the effective :math:`T_2` varies as the :attr:`flux`
        changes::

            qubit.plot_t2_effective_vs_paramvals(param_name='flux',
                                                 param_vals=np.linspace(-0.5, 0.5, 100),
                                                );

        Parameters
        ----------
        param_name:
            name of the parameter to be varied.
        param_vals:
            parameter values to be plugged in.
        noise_channels:
            channels to include; if ``None``, the noise channels returned by
            :meth:`effective_noise_channels` are used.
        common_noise_options:
            common options used when calculating coherence times.
        spectrum_data:
            spectral data used during noise calculations.
        get_rate:
            whether to plot the rate (``True``) or the time (``False``).
            Pass this argument directly. A ``get_rate`` entry in
            ``common_noise_options`` or channel-specific options is ignored
            with a warning.
        scale:
            a number that all data is multiplied by before being plotted.
        num_cpus:
            number of cores to be used for computation.

        Returns
        -------
        Matplotlib ``Figure`` and ``Axes`` (or array of axes) for the
        rendered plot, suitable for further customisation.
        """
        num_cpus = num_cpus or settings.NUM_CPUS
        common_noise_options = (
            {} if common_noise_options is None else common_noise_options
        )

        # If we're not given channels to consider, just use ones from the effective
        # noise channel list
        noise_channels = (
            [channel for channel in self.effective_noise_channels()]
            if noise_channels is None
            else noise_channels
        )

        # if we only have a single noise channel to consider (and hence are given a
        # str), put it into a one element list
        noise_channels = (
            [noise_channels] if isinstance(noise_channels, str) else noise_channels
        )
        noise_channels, common_noise_options = _effective_noise_options(
            noise_channels,
            common_noise_options,
            "plot_t2_effective_vs_paramvals",
            stacklevel=4,
        )

        if spectrum_data is None:
            # We have to figure out the largest energy level involved in the
            # calculations, to know how many levels we need from the diagonalization.
            # This may be hidden in noise-channel-specific options, so have to search
            # through those, if any were given.
            max_level = max(
                common_noise_options.get("i", 1), common_noise_options.get("j", 1)
            )
            for noise_channel in noise_channels:
                if isinstance(noise_channel, tuple):
                    opts = noise_channel[1]
                    max_level = max(max_level, opts.get("i", 1), opts.get("j", 1))

            spectrum_data = self.get_spectrum_vs_paramvals(  # type: ignore[attr-defined]
                param_name,
                param_vals,
                evals_count=max_level + 1,
                subtract_ground=True,
                get_eigenstates=True,
                filename=None,
                num_cpus=num_cpus,
            )

        # remember current value of param_name
        current_val = getattr(self, param_name)

        # calculate the noise over the full param span in param_vals
        try:
            noise_vals = np.asarray(
                [
                    scale
                    * self.set_and_return(param_name, v).t2_effective(  # type: ignore
                        noise_channels=noise_channels,
                        common_noise_options=common_noise_options,
                        esys=(
                            spectrum_data.energy_table[v_i, :],
                            spectrum_data.state_table[v_i],  # type: ignore[index]
                        ),
                        get_rate=get_rate,
                    )
                    for v_i, v in enumerate(param_vals)
                ]
            )
        finally:
            setattr(self, param_name, current_val)

        plotting_options = {
            "title": "t2_effective",
            "xlabel": param_name,
            "yscale": "log",
            "grid": True,
        }
        # Add a ylabel if we are plotting coherence times
        # and if scale is exactly 1
        if not get_rate and scale == 1:
            plotting_options["ylabel"] = units.get_units_time_label()
        if "fig_ax" not in kwargs.keys():
            plotting_options["fig_ax"] = plt.subplots(1)
        # Users can overwrite plotting options
        plotting_options.update(kwargs)

        fig, axes = plotting.data_vs_paramvals(
            param_vals, noise_vals, **plotting_options  # type: ignore[arg-type]
        )

        fig.tight_layout()
        return fig, axes

    def _effective_rate(
        self,
        noise_channels: list[str] | list[tuple[str, dict]],
        common_noise_options: dict,
        esys: tuple[ndarray, ndarray],
        noise_type: str,
    ) -> float:
        """Compute effective coherence rate from a list of noise channels.

        Helper used by :meth:`t1_effective` and :meth:`t2_effective`.

        Parameters
        ----------
        noise_channels:
            channels to include, given as method names or ``(name, options)``
            tuples.
        common_noise_options:
            common options used when calculating coherence times.
        esys:
            spectral data used during noise calculations.
        noise_type:
            type of noise, one of ``'tphi'`` or ``'t1'``.

        Returns
        -------
        coherence rate.
        """
        rate = 0.0

        for n, noise_channel in enumerate(noise_channels):
            # noise_channel is a string representing the noise method
            if isinstance(noise_channel, str):
                noise_channel_method = noise_channel

                # If dealing with a tphi noise type, the contribution of a t1 process
                # to the dephasing rate its halved.
                scale_factor = (
                    0.5
                    if noise_type == "tphi" and noise_channel_method.startswith("t1")
                    else 1
                )

                options = common_noise_options.copy()
                # We need to make sure we calculate a rate
                options["get_rate"] = True

                # calculate the noise over the full param span in param_vals
                rate += scale_factor * getattr(self, noise_channel_method)(
                    esys=esys, **options
                )

            # noise_channel is a tuple representing the noise method and default options
            elif isinstance(noise_channel, tuple):
                noise_channel_method = noise_channel[0]

                # If dealing with a tphi noise type, the contribution of a t1 process
                # to the dephasing rate its halved.
                scale_factor = (
                    0.5
                    if noise_type == "tphi" and noise_channel_method.startswith("t1")
                    else 1
                )

                options = common_noise_options.copy()
                # Some of the channel-specific options may be in conflict with the
                # common options options. In such a case, we let the channel-specific
                # options take priority.
                options.update(noise_channel[1])
                # We need to make sure we calculate a rate
                options["get_rate"] = True

                # calculate the noise over the full param span in param_vals
                rate += scale_factor * getattr(self, noise_channel_method)(
                    esys=esys, **options
                )

            else:
                raise ValueError(
                    "The `noise_channels` argument should be one of {str, list of str,"
                    " or list of tuples}."
                )

        return rate

    def t1_effective(
        self,
        noise_channels: str | list[str] | list[tuple[str, dict]] | None = None,
        common_noise_options: dict | None = None,
        esys: tuple[ndarray, ndarray] | None = None,
        get_rate: bool = False,
    ) -> float:
        r"""Calculate the effective :math:`T_1` time (or rate).

        The effective :math:`T_1` is calculated by considering a variety of
        depolarizing noise channels, according to the formula:

        .. math::
            \frac{1}{T_{1}^{\rm eff}} = \sum_k \frac{1}{T_{1}^{k}}

        where :math:`k` runs over the channels that can contribute to the effective
        noise. By default, all depolarizing noise channels returned by
        :meth:`effective_noise_channels` are included. Users can also provide
        specific noise channels, with selected options, to be included in the
        effective :math:`T_1` calculation. For example, assuming `qubit` is a
        qubit object, one can execute::

            tune_tmon.t1_effective(noise_channels=['t1_charge_impedance',
                                    't1_flux_bias_line'],
                                    common_noise_options=dict(T=0.050))

        Parameters
        ----------
        noise_channels:
            channels to include; if ``None``, the depolarizing (``t1``)
            channels returned by :meth:`effective_noise_channels` are used.
        common_noise_options:
            common options used when calculating coherence times, such as the
            transition indices ``i`` and ``j``, temperature ``T``, or ``total``.
            Unlike the per-channel methods, this method does not accept channel
            options as direct keyword arguments; unrecognized keyword arguments
            raise ``TypeError``.
        esys:
            spectral data used during noise calculations.
        get_rate:
            whether to return the rate (``True``) or the time (``False``).
            Individual channels always contribute rates. Pass ``get_rate``
            directly to control the result; entries in ``common_noise_options``
            or channel-specific options are ignored with a warning.

        Returns
        -------
        time or rate
            decoherence time in the units reported by
            ``scqubits.get_units_time_label()`` (ns by default; the :math:`2\pi` factor
            is already applied), or rate in inverse units.
        """
        common_noise_options = (
            {} if common_noise_options is None else common_noise_options
        )

        # If we're not given channels to consider, just use the effective noise
        # channel list that correspond to t1 processes
        noise_channels = (
            [
                channel
                for channel in self.effective_noise_channels()
                if channel.startswith("t1")
            ]
            if noise_channels is None
            else noise_channels
        )

        # If we're given only a single channel as a string, make it a one entry list
        noise_channels = (
            [noise_channels] if isinstance(noise_channels, str) else noise_channels
        )
        noise_channels, common_noise_options = _effective_noise_options(
            noise_channels, common_noise_options, "t1_effective"
        )

        # Do a sanity check; if we're given a tphi channel, raise an exception
        for noise_channel in noise_channels:
            channel = (
                noise_channel[0] if isinstance(noise_channel, tuple) else noise_channel
            )
            if not channel.startswith("t1"):
                raise ValueError(
                    "Only t1 channels can contribute to effective t1 noise."
                )

        if esys is None:
            # We have to figure out the largest energy level involved in the
            # calculations, to know how many levels we need from the diagonalization.
            # This may be hidden in noise-channel-specific options, so have to search
            # through those, if any were given.
            max_level = max(
                common_noise_options.get("i", 1), common_noise_options.get("j", 1)
            )
            for noise_channel in noise_channels:
                if isinstance(noise_channel, tuple):
                    opts = noise_channel[1]
                    max_level = max(max_level, opts.get("i", 1), opts.get("j", 1))

            esys = self.eigensys(evals_count=max_level + 1)  # type: ignore

        rate = self._effective_rate(
            noise_channels=noise_channels,
            common_noise_options=common_noise_options,
            esys=esys,
            noise_type="t1",
        )
        if get_rate:
            return rate
        else:
            return 1 / rate if rate != 0 else np.inf

    def t2_effective(
        self,
        noise_channels: str | list[str] | list[tuple[str, dict]] | None = None,
        common_noise_options: dict | None = None,
        esys: tuple[ndarray, ndarray] | None = None,
        get_rate: bool = False,
    ) -> float:
        r"""Calculate the effective :math:`T_2` time (or rate).

        The effective :math:`T_2` is calculated by considering a variety of pure
        dephasing and depolarizing noise channels, according to the formula:

        .. math::
            \frac{1}{T_{2}^{\rm eff}} = \sum_k \frac{1}{T_{\phi}^{k}}
            +  \frac{1}{2} \sum_j \frac{1}{T_{1}^{j}},

        where :math:`k` (:math:`j`) runs over the relevant pure dephasing
        (depolarization) channels that can contribute to the effective noise.
        By default, all noise channels returned by
        :meth:`effective_noise_channels` are included. Users can also provide
        specific noise channels, with selected options, to be included in the
        effective :math:`T_2` calculation. For example, assuming `qubit` is a
        qubit object, one can execute::

            qubit.t2_effective(noise_channels=['t1_flux_bias_line', 't1_capacitive',
                                               ('tphi_1_over_f_flux', dict(A_noise=3e-6))],
                               common_noise_options=dict(T=0.050))

        Parameters
        ----------
        noise_channels:
            channels to include; if ``None``, the noise channels returned by
            :meth:`effective_noise_channels` are used.
        common_noise_options:
            common options used when calculating coherence times, such as the
            transition indices ``i`` and ``j``, temperature ``T``, or ``total``.
            Unlike the per-channel methods, this method does not accept channel
            options as direct keyword arguments; unrecognized keyword arguments
            raise ``TypeError``.
        esys:
            spectral data used during noise calculations.
        get_rate:
            whether to return the rate (``True``) or the time (``False``).
            Individual channels always contribute rates. Pass ``get_rate``
            directly to control the result; entries in ``common_noise_options``
            or channel-specific options are ignored with a warning.

        Returns
        -------
        time or rate
            decoherence time in the units reported by
            ``scqubits.get_units_time_label()`` (ns by default; the :math:`2\pi` factor
            is already applied), or rate in inverse units.
        """
        common_noise_options = (
            {} if common_noise_options is None else common_noise_options
        )

        # If we're not given channels to consider, just use ones from the effective
        # noise channels list
        noise_channels = (
            [channel for channel in self.effective_noise_channels()]
            if noise_channels is None
            else noise_channels
        )

        # If we're given only a single channel as a string, make it a one entry list
        noise_channels = (
            [noise_channels] if isinstance(noise_channels, str) else noise_channels
        )
        noise_channels, common_noise_options = _effective_noise_options(
            noise_channels, common_noise_options, "t2_effective"
        )

        if esys is None:
            # We have to figure out the largest energy level involved in the
            # calculations, to know how many levels we need from the diagonalization.
            # This may be hidden in noise-channel-specific options, so have to search
            # through those, if any were given.
            max_level = max(
                common_noise_options.get("i", 1), common_noise_options.get("j", 1)
            )
            for noise_channel in noise_channels:
                if isinstance(noise_channel, tuple):
                    opts = noise_channel[1]
                    max_level = max(max_level, opts.get("i", 1), opts.get("j", 1))

            esys = self.eigensys(evals_count=max_level + 1)  # type: ignore

        rate = self._effective_rate(
            noise_channels=noise_channels,
            common_noise_options=common_noise_options,
            esys=esys,
            noise_type="tphi",
        )

        if get_rate:
            return rate
        else:
            return 1 / rate if rate != 0 else np.inf

    def transition_energy_derivative(
        self,
        ni: int,
        nf: int,
        esys: tuple[ndarray, ndarray],
        hamiltonian_derivative: ndarray | csc_matrix | list[ndarray | csc_matrix],
    ) -> ndarray:
        """Return the first-order derivative of the ``ni``-to-``nf`` transition energy.

        Parameters
        ----------
        ni:
            initial state index.
        nf:
            final state index.
        esys:
            ``(eigenvalues, eigenvectors)`` tuple.
        hamiltonian_derivative:
            derivative of the Hamiltonian with respect to the noisy parameter,
            or a list of such derivatives.

        Returns
        -------
        length-1 array containing the transition-energy derivative.
        """
        eigs, evecs = esys
        hamiltonian_derivative = (
            [hamiltonian_derivative]
            if not isinstance(hamiltonian_derivative, list)
            else hamiltonian_derivative
        )
        deriv_lambda_1 = {}
        for n in [ni, nf]:
            deriv_lambda_1[n] = (
                evecs[:, n].conj().T @ hamiltonian_derivative[0] @ evecs[:, n]
            )
        return np.array([deriv_lambda_1[ni] - deriv_lambda_1[nf]])

    def tphi_1_over_f(
        self,
        A_noise: float,
        i: int,
        j: int,
        noise_op: ndarray | csc_matrix,
        esys: tuple[ndarray, ndarray] | None = None,
        get_rate: bool = False,
        **kwargs,
    ) -> float:
        r"""Calculate the 1/f dephasing time (or rate) due to an arbitrary noise source.

        Assumes that the qubit energies (or the passed-in eigenspectrum) have
        units of frequency (and *not* angular frequency).

        Parameters
        ----------
        A_noise:
            noise amplitude. The ``NOISE_PARAMS`` keys ``A_flux``, ``A_ng``,
            and ``A_cc`` are ignored with a warning when passed as keywords.
        i:
            state index that, together with ``j``, defines the qubit.
        j:
            state index that, together with ``i``, defines the qubit.
        noise_op:
            noise operator, typically the Hamiltonian derivative with respect
            to the noisy parameter.
        esys:
            ``(evals, evecs)`` tuple.
        get_rate:
            whether to return the rate (``True``) or the time (``False``).

        Returns
        -------
        time or rate
            decoherence time in the units reported by
            ``scqubits.get_units_time_label()`` (ns by default; the :math:`2\pi` factor
            is already applied), or rate in inverse units.
        """
        # Sanity check
        if i == j or i < 0 or j < 0:
            raise ValueError("Level indices 'i' and 'j' must be different, and i,j>=0")

        ignored_amplitudes = kwargs.keys() & {"A_flux", "A_ng", "A_cc"}
        if ignored_amplitudes:
            names = ", ".join(repr(name) for name in sorted(ignored_amplitudes))
            warnings.warn(
                f"Ignoring {names} in 1/f dephasing calculations. Use 'A_noise' "
                "to set the amplitude for this channel. For effective calculations, "
                "pass 'A_noise' in the channel-specific options.",
                UserWarning,
                stacklevel=2,
            )

        p = {key: NOISE_PARAMS[key] for key in ["omega_low", "omega_high", "t_exp"]}
        p.update(kwargs)

        esys = self.eigensys(evals_count=max(j, i) + 1) if esys is None else esys  # type: ignore

        if hasattr(self, "is_child"):  # find if self is a Circuit object
            energy_variations = self.transition_energy_derivative(i, j, esys, noise_op)
            rate_squared = (2 * np.abs(np.log(p["omega_low"] * p["t_exp"]))) * (
                A_noise * np.abs(energy_variations[0])
            ) ** 2
            rate = np.sqrt(rate_squared) * 2 * np.pi
            if get_rate:
                return rate
            else:
                return 1 / rate if rate != 0 else np.inf

        eigs, evecs = esys
        if isinstance(
            noise_op, np.ndarray
        ):  # Check if the operator is given in dense form
            # if so, use numpy's vdot and dot
            rate = np.abs(
                np.vdot(evecs[:, i], np.dot(noise_op, evecs[:, i]))
                - np.vdot(evecs[:, j], np.dot(noise_op, evecs[:, j]))
            )
        else:  # Else, we have a sparse operator, use it's own dot method.
            rate = np.abs(
                np.vdot(evecs[:, i], noise_op.dot(evecs[:, i]))
                - np.vdot(evecs[:, j], noise_op.dot(evecs[:, j]))
            )

        rate *= A_noise * np.sqrt(2 * np.abs(np.log(p["omega_low"] * p["t_exp"])))

        # We assume that the system energies are given in units of frequency and
        # not the angular frequency, hence we have to multiply by `2\pi`
        rate *= 2 * np.pi

        if get_rate:
            return rate
        else:
            return 1 / rate if rate != 0 else np.inf

    def tphi_1_over_f_flux(
        self,
        A_noise: float = NOISE_PARAMS["A_flux"],
        i: int = 0,
        j: int = 1,
        esys: tuple[ndarray, ndarray] | None = None,
        get_rate: bool = False,
        **kwargs,
    ) -> float:
        r"""Calculate the 1/f dephasing time (or rate) due to flux noise.

        Parameters
        ----------
        A_noise:
            flux noise amplitude. Use ``A_noise``, not ``A_flux``.
        i:
            state index that, together with ``j``, defines the qubit.
        j:
            state index that, together with ``i``, defines the qubit.
        esys:
            ``(evals, evecs)`` tuple.
        get_rate:
            whether to return the rate (``True``) or the time (``False``).

        Returns
        -------
        time or rate
            decoherence time in the units reported by
            ``scqubits.get_units_time_label()`` (ns by default; the :math:`2\pi` factor
            is already applied), or rate in inverse units.
        """

        if "tphi_1_over_f_flux" not in self.supported_noise_channels():
            raise RuntimeError(
                "Flux noise channel 'tphi_1_over_f_flux' is not supported in this"
                " system."
            )

        return self.tphi_1_over_f(
            A_noise=A_noise,
            i=i,
            j=j,
            noise_op=self.d_hamiltonian_d_flux(),  # type: ignore
            esys=esys,
            get_rate=get_rate,
            **kwargs,
        )

    def tphi_1_over_f_cc(
        self,
        A_noise: float = NOISE_PARAMS["A_cc"],
        i: int = 0,
        j: int = 1,
        esys: tuple[ndarray, ndarray] | None = None,
        get_rate: bool = False,
        **kwargs,
    ) -> float:
        r"""Calculate the 1/f dephasing time (or rate) due to critical-current noise.

        Parameters
        ----------
        A_noise:
            critical-current noise amplitude. Use ``A_noise``, not ``A_cc``.
        i:
            state index that, together with ``j``, defines the qubit.
        j:
            state index that, together with ``i``, defines the qubit.
        esys:
            ``(evals, evecs)`` tuple.
        get_rate:
            whether to return the rate (``True``) or the time (``False``).

        Returns
        -------
        time or rate
            decoherence time in the units reported by
            ``scqubits.get_units_time_label()`` (ns by default; the :math:`2\pi` factor
            is already applied), or rate in inverse units.
        """

        if "tphi_1_over_f_cc" not in self.supported_noise_channels():
            raise RuntimeError(
                "Critical current noise channel 'tphi_1_over_f_cc' is not supported in"
                " this system."
            )

        return self.tphi_1_over_f(
            A_noise=A_noise,
            i=i,
            j=j,
            noise_op=self.d_hamiltonian_d_EJ(),  # type: ignore
            esys=esys,
            get_rate=get_rate,
            **kwargs,
        )

    def tphi_1_over_f_ng(
        self,
        A_noise: float = NOISE_PARAMS["A_ng"],
        i: int = 0,
        j: int = 1,
        esys: tuple[ndarray, ndarray] | None = None,
        get_rate: bool = False,
        **kwargs,
    ) -> float:
        r"""Calculate the 1/f dephasing time (or rate) due to charge noise.

        Parameters
        ----------
        A_noise:
            charge noise amplitude. Use ``A_noise``, not ``A_ng``.
        i:
            state index that, together with ``j``, defines the qubit.
        j:
            state index that, together with ``i``, defines the qubit.
        esys:
            ``(evals, evecs)`` tuple.
        get_rate:
            whether to return the rate (``True``) or the time (``False``).

        Returns
        -------
        time or rate
            decoherence time in the units reported by
            ``scqubits.get_units_time_label()`` (ns by default; the :math:`2\pi` factor
            is already applied), or rate in inverse units.
        """
        if "tphi_1_over_f_ng" not in self.supported_noise_channels():
            raise RuntimeError(
                "Charge noise channel 'tphi_1_over_f_ng' is not supported in this"
                " system."
            )

        return self.tphi_1_over_f(
            A_noise=A_noise,
            i=i,
            j=j,
            noise_op=self.d_hamiltonian_d_ng(),  # type: ignore
            esys=esys,
            get_rate=get_rate,
            **kwargs,
        )

    def t1(
        self,
        i: int,
        j: int,
        noise_op: ndarray | csc_matrix,
        spectral_density: Callable,
        T: float = NOISE_PARAMS["T"],
        total: bool = True,
        esys: tuple[ndarray, ndarray] | None = None,
        get_rate: bool = False,
    ) -> float:
        r"""Calculate :math:`T_1` time (or rate) from Fermi's Golden Rule.

        For a noise channel with spectral density ``spectral_density`` and system
        noise operator ``noise_op``, this reads:

        .. math::

            \frac{1}{T_1} = \frac{1}{\hbar^2} |\langle i| A_{\rm noise} | j \rangle|^2 S(\omega)

        Assumes that the qubit energies (or the passed-in eigenspectrum) have
        units of frequency (and *not* angular frequency).

        Parameters
        ----------
        i:
            state index that, together with ``j``, defines a transition
            (``i->j``).
        j:
            state index that, together with ``i``, defines a transition
            (``i->j``).
        noise_op:
            noise operator.
        T:
            temperature in Kelvin.
        spectral_density:
            callable defining the spectral density. Must take two arguments
            ``omega`` and ``T``, with ``omega`` an angular frequency (in units
            of :math:`2\pi` times the system frequency units).
        total:
            if ``False``, return a time/rate associated with the ``i -> j``
            transition only; if ``True``, sum the ``i -> j`` and ``j -> i``
            contributions. The sum is the quantity that enters a :math:`T_1`
            time. A Lindblad jump operator carries a single direction, so
            ``total=False`` is the setting a directional collapse operator
            needs. For a bath in thermal equilibrium, the upward contribution
            relative to the downward one is the Boltzmann factor
            :math:`e^{-\hbar|\omega| / (k_B T)}`: negligible at transmon-scale
            splittings, but significant when the transition frequency
            :math:`|\omega| / (2\pi)` is comparable to or below
            :math:`k_B T / h \approx 0.31\,\text{GHz}` at the default
            temperature (:math:`T = 15\,\text{mK}`), as in a low-frequency
            fluxonium.
        esys:
            ``(evals, evecs)`` tuple.
        get_rate:
            whether to return the rate (``True``) or the time (``False``).

        Returns
        -------
        time or rate
            decoherence time in the units reported by
            ``scqubits.get_units_time_label()`` (ns by default; the :math:`2\pi` factor
            is already applied), or rate in inverse units.
        """

        if settings.T1_DEFAULT_WARNING:
            global _t1_default_warning_given_flag
            if not _t1_default_warning_given_flag:
                warnings.warn(
                    "By default all methods that involve calculations of the "
                    "t1 coherence times/rates return a sum of upward (i.e., excitation) "
                    "and downward (i.e., relaxation) rates. To change this behavior, "
                    "pass total=False to individual t1 channel methods, or "
                    "common_noise_options={'total': False} to t1_effective, "
                    "t2_effective, and coherence plotting methods. With total=False, "
                    "only a one-directional transition from level i to level j is "
                    "used to calculate the required t1 time or rate.\n"
                    "See documentation for details.\n"
                    "This warning can be disabled by executing:\n"
                    "scqubits.settings.T1_DEFAULT_WARNING=False\n",
                    UserWarning,
                )
                _t1_default_warning_given_flag = True

        # Sanity check
        if i == j or i < 0 or j < 0:
            raise ValueError("Level indices 'i' and 'j' must be different, and i,j>=0")

        evals, evecs = self.eigensys(evals_count=max(i, j) + 1) if esys is None else esys  # type: ignore

        # We assume that the energies in `evals` are given in the units of frequency
        # and *not* angular frequency. The function `spectral_density` is assumed to
        # take as a parameter an angular frequency, hence we have to convert.
        omega = 2 * np.pi * (evals[i] - evals[j])

        s = (
            spectral_density(omega, T) + spectral_density(-omega, T)
            if total
            else spectral_density(omega, T)
        )

        if isinstance(
            noise_op, np.ndarray
        ):  # Check if the operator is given in dense form
            # if so, use numpy's vdot and dot
            rate = np.abs(np.vdot(evecs[:, i], np.dot(noise_op, evecs[:, j]))) ** 2 * s
        else:  # Else, we have a sparse operator, use its own dot method.
            rate = np.abs(np.vdot(evecs[:, i], noise_op.dot(evecs[:, j]))) ** 2 * s

        if get_rate:
            return rate
        else:
            return 1 / rate if rate != 0 else np.inf

    def t1_capacitive(
        self,
        i: int = 1,
        j: int = 0,
        Q_cap: float | Callable | None = None,
        T: float = NOISE_PARAMS["T"],
        total: bool = True,
        esys: tuple[ndarray, ndarray] | None = None,
        get_rate: bool = False,
        noise_op: ndarray | csc_matrix | qt.Qobj | None = None,
        branch_params: float | int | None = None,
    ) -> float:
        r""":math:`T_1` due to dielectric dissipation in the Josephson junction capacitances.

        References: Smith et al (2020), see also Nguyen et al (2019).

        Parameters
        ----------
        i:
            state index that, together with ``j``, defines a transition
            (``i->j``).
        j:
            state index that, together with ``i``, defines a transition
            (``i->j``).
        Q_cap:
            capacitive quality factor; a fixed value or a function of ``omega``.
        T:
            temperature in Kelvin.
        total:
            if ``False``, return a time/rate associated with the ``i -> j``
            transition only; if ``True``, sum the ``i -> j`` and ``j -> i``
            contributions. Use ``total=False`` when a single direction is
            wanted; see :meth:`t1`.
        esys:
            ``(evals, evecs)`` tuple.
        get_rate:
            whether to return the rate (``True``) or the time (``False``).
        noise_op:
            optional noise operator overriding the default ``self.n_operator()``.
        branch_params:
            scalar capacitive energy used in place of ``self.EC``.

        Returns
        -------
        time or rate
            decoherence time in the units reported by
            ``scqubits.get_units_time_label()`` (ns by default; the :math:`2\pi` factor
            is already applied), or rate in inverse units.
        """
        if "t1_capacitive" not in self.supported_noise_channels():
            raise RuntimeError(
                "Noise channel 't1_capacitive' is not supported in this system."
            )

        if Q_cap is None:
            # See Smith et al (2020)
            def q_cap_fun(omega, T):
                return (
                    1e6
                    * (2 * np.pi * 6e9 / np.abs(units.to_standard_units(omega))) ** 0.7
                )

        elif callable(Q_cap):  # Q_cap is a function of omega
            q_cap_fun = Q_cap
        else:  # Q_cap is given as a number

            def q_cap_fun(omega, T):
                return Q_cap

        def spectral_density(omega, T):
            therm_ratio = calc_therm_ratio(omega, T)
            s = (
                2
                * 8
                * (branch_params if branch_params else self.EC)
                / q_cap_fun(omega, T)
                * (1 / np.tanh(0.5 * np.abs(therm_ratio)))
                / (1 + np.exp(-therm_ratio))
            )
            s *= (
                2 * np.pi
            )  # We assume that system energies are given in units of frequency
            return s

        noise_op = noise_op or self.n_operator()  # type: ignore
        if not (isinstance(noise_op, qt.Qobj) or is_matrix_data(noise_op)):
            raise AttributeError(
                "The type of the matrix noise_op is invalid. It should be an ndarray, a SciPy sparse matrix or array, or a qutip Qobj."
            )
        if isinstance(noise_op, (qt.Qobj)):
            noise_op = Qobj_to_scipy_csc_matrix(noise_op)

        return self.t1(
            i=i,
            j=j,
            noise_op=noise_op,
            T=T,
            spectral_density=spectral_density,
            total=total,
            esys=esys,
            get_rate=get_rate,
        )

    def t1_charge_impedance(
        self,
        i: int = 1,
        j: int = 0,
        Z: float | Callable = NOISE_PARAMS["R_0"],
        T: float = NOISE_PARAMS["T"],
        total: bool = True,
        esys: tuple[ndarray, ndarray] | None = None,
        get_rate: bool = False,
        noise_op: ndarray | csc_matrix | qt.Qobj | None = None,
    ) -> float:
        r"""Noise due to charge coupling to an impedance (such as a transmission line).

        References: Schoelkopf et al (2003), Ithier et al (2005).

        Only the real part of the (possibly complex) impedance ``Z`` enters the
        spectral density; any imaginary component is discarded.

        Parameters
        ----------
        i:
            state index that, together with ``j``, defines a transition
            (``i->j``).
        j:
            state index that, together with ``i``, defines a transition
            (``i->j``).
        Z:
            impedance; a fixed value or a function of ``omega``.
        T:
            temperature in Kelvin.
        total:
            if ``False``, return a time/rate associated with the ``i -> j``
            transition only; if ``True``, sum the ``i -> j`` and ``j -> i``
            contributions. Use ``total=False`` when a single direction is
            wanted; see :meth:`t1`.
        esys:
            ``(evals, evecs)`` tuple.
        get_rate:
            whether to return the rate (``True``) or the time (``False``).
        noise_op:
            optional noise operator overriding the default ``self.n_operator()``.

        Returns
        -------
        time or rate
            decoherence time in the units reported by
            ``scqubits.get_units_time_label()`` (ns by default; the :math:`2\pi` factor
            is already applied), or rate in inverse units.
        """
        if "t1_charge_impedance" not in self.supported_noise_channels():
            raise RuntimeError(
                "Noise channel 't1_charge_impedance' is not supported in this system."
            )

        Z_fun = Z if callable(Z) else lambda omega: Z

        def spectral_density(omega, T):
            # Note, our definition of Q_c is different from Zhang et al (2020) by a
            # factor of 2
            Q_c = CONSTANTS["R_k"] / (8 * np.pi * complex(Z_fun(omega)).real)
            therm_ratio = calc_therm_ratio(omega, T)
            s = (
                2
                * omega
                / Q_c
                * (1 / np.tanh(0.5 * therm_ratio))
                / (1 + np.exp(-therm_ratio))
            )
            return s

        noise_op = noise_op or self.n_operator()  # type: ignore
        if not (isinstance(noise_op, qt.Qobj) or is_matrix_data(noise_op)):
            raise AttributeError(
                "The type of the matrix noise_op is invalid. It should be an ndarray, a SciPy sparse matrix or array, or a qutip Qobj."
            )
        if isinstance(noise_op, (qt.Qobj)):
            noise_op = Qobj_to_scipy_csc_matrix(noise_op)

        return self.t1(
            i=i,
            j=j,
            noise_op=noise_op,
            T=T,
            spectral_density=spectral_density,
            total=total,
            esys=esys,
            get_rate=get_rate,
        )

    def t1_flux_bias_line(
        self,
        i: int = 1,
        j: int = 0,
        M: float = NOISE_PARAMS["M"],
        Z: complex | float | Callable = NOISE_PARAMS["R_0"],
        T: float = NOISE_PARAMS["T"],
        total: bool = True,
        esys: tuple[ndarray, ndarray] | None = None,
        get_rate: bool = False,
        noise_op_method: Callable | None = None,
    ) -> float:
        r"""Noise due to a bias flux line.

        References: Koch et al (2007), Groszkowski et al (2018).

        Only the real part of the (possibly complex) impedance ``Z`` enters the
        spectral density; any imaginary component is discarded.

        Parameters
        ----------
        i:
            state index that, together with ``j``, defines a transition
            (``i->j``).
        j:
            state index that, together with ``i``, defines a transition
            (``i->j``).
        M:
            mutual inductance in units of :math:`\Phi_0 / \text{A}`.
        Z:
            complex impedance; a fixed value or a function of ``omega``.
        T:
            temperature in Kelvin.
        total:
            if ``False``, return a time/rate associated with the ``i -> j``
            transition only; if ``True``, sum the ``i -> j`` and ``j -> i``
            contributions. Use ``total=False`` when a single direction is
            wanted; see :meth:`t1`.
        esys:
            ``(evals, evecs)`` tuple.
        get_rate:
            whether to return the rate (``True``) or the time (``False``).
        noise_op_method:
            optional zero-argument callable returning the noise operator;
            defaults to ``self.d_hamiltonian_d_flux``.

        Returns
        -------
        time or rate
            decoherence time in the units reported by
            ``scqubits.get_units_time_label()`` (ns by default; the :math:`2\pi` factor
            is already applied), or rate in inverse units.
        """
        if "t1_flux_bias_line" not in self.supported_noise_channels():
            raise RuntimeError(
                "Noise channel 't1_flux_bias_line' is not supported in this system."
            )

        Z_fun = Z if callable(Z) else lambda omega: Z

        def spectral_density(omega, T, Z=Z):
            """Our definitions assume that the noise_op is dH/dflux."""
            therm_ratio = calc_therm_ratio(omega, T)
            s = (
                2
                * (2 * np.pi) ** 2
                * M**2
                * omega
                * sp.constants.hbar
                / complex(Z_fun(omega)).real
                * (1 / np.tanh(0.5 * therm_ratio))
                / (1 + np.exp(-therm_ratio))
            )
            # We assume that system energies are given in units of frequency and that
            # the noise operator to be used with this `spectral_density` is dH/dflux.
            # Hence we have to convert  2 powers of frequency to standard units
            s *= (units.to_standard_units(1)) ** 2.0
            return s

        noise_op = (noise_op_method or self.d_hamiltonian_d_flux)()  # type: ignore
        if isinstance(noise_op, qt.Qobj):
            noise_op = Qobj_to_scipy_csc_matrix(noise_op)
        return self.t1(
            i=i,
            j=j,
            noise_op=noise_op,
            T=T,
            spectral_density=spectral_density,
            total=total,
            esys=esys,
            get_rate=get_rate,
        )

    def t1_inductive(
        self,
        i: int = 1,
        j: int = 0,
        Q_ind: float | Callable | None = None,
        T: float = NOISE_PARAMS["T"],
        total: bool = True,
        esys: tuple[ndarray, ndarray] | None = None,
        get_rate: bool = False,
        noise_op: ndarray | csc_matrix | qt.Qobj | None = None,
        branch_params: float | int | None = None,
    ) -> float:
        r""":math:`T_1` due to inductive dissipation in a superinductor.

        References: Smith et al (2020), see also Nguyen et al (2019).

        Parameters
        ----------
        i:
            state index that, together with ``j``, defines a transition
            (``i->j``).
        j:
            state index that, together with ``i``, defines a transition
            (``i->j``).
        Q_ind:
            inductive quality factor; a fixed value or a function of ``omega``.
        T:
            temperature in Kelvin.
        total:
            if ``False``, return a time/rate associated with the ``i -> j``
            transition only; if ``True``, sum the ``i -> j`` and ``j -> i``
            contributions. Use ``total=False`` when a single direction is
            wanted; see :meth:`t1`.
        esys:
            ``(evals, evecs)`` tuple.
        get_rate:
            whether to return the rate (``True``) or the time (``False``).
        noise_op:
            optional noise operator overriding the default ``self.phi_operator()``.
        branch_params:
            scalar inductive energy used in place of ``self.EL``.

        Returns
        -------
        time or rate
            decoherence time in the units reported by
            ``scqubits.get_units_time_label()`` (ns by default; the :math:`2\pi` factor
            is already applied), or rate in inverse units.
        """
        if "t1_inductive" not in self.supported_noise_channels():
            raise RuntimeError(
                "Noise channel 't1_inductive' is not supported in this system."
            )

        if Q_ind is None:
            # See Smith et al (2020)
            def q_ind_fun(omega, T):
                therm_ratio = abs(calc_therm_ratio(omega, T))
                therm_ratio_500MHz = calc_therm_ratio(
                    2 * np.pi * 500e6, T, omega_in_standard_units=True
                )
                return (
                    500e6
                    * (
                        sp.special.kv(0, 1 / 2 * therm_ratio_500MHz)
                        * np.sinh(1 / 2 * therm_ratio_500MHz)
                    )
                    / (
                        sp.special.kv(0, 1 / 2 * therm_ratio)
                        * np.sinh(1 / 2 * therm_ratio)
                    )
                )

        elif callable(Q_ind):  # Q_ind is a function of omega
            q_ind_fun = Q_ind

        else:  # Q_ind is given as a number

            def q_ind_fun(omega, T):
                return Q_ind

        def spectral_density(omega, T):
            therm_ratio = calc_therm_ratio(omega, T)
            s = (
                2
                * (branch_params if branch_params else self.EL)
                / q_ind_fun(omega, T)
                * (1 / np.tanh(0.5 * np.abs(therm_ratio)))
                / (1 + np.exp(-therm_ratio))
            )
            s *= (
                2 * np.pi
            )  # We assume that system energies are given in units of frequency
            return s

        noise_op = noise_op or self.phi_operator()  # type: ignore
        if not (isinstance(noise_op, qt.Qobj) or is_matrix_data(noise_op)):
            raise AttributeError(
                "The type of the matrix noise_op is invalid. It should be an ndarray, a SciPy sparse matrix or array, or a qutip Qobj."
            )
        if isinstance(noise_op, (qt.Qobj)):
            noise_op = Qobj_to_scipy_csc_matrix(noise_op)

        return self.t1(
            i=i,
            j=j,
            noise_op=noise_op,
            T=T,
            spectral_density=spectral_density,
            total=total,
            esys=esys,
            get_rate=get_rate,
        )

    def t1_quasiparticle_tunneling(
        self,
        i: int = 1,
        j: int = 0,
        Y_qp: float | Callable | None = None,
        x_qp: float = NOISE_PARAMS["x_qp"],
        T: float = NOISE_PARAMS["T"],
        Delta: float = NOISE_PARAMS["Delta"],
        total: bool = True,
        esys: tuple[ndarray, ndarray] | None = None,
        get_rate: bool = False,
        noise_op: ndarray | csc_matrix | qt.Qobj | None = None,
    ) -> float:
        r"""Noise due to quasiparticle tunneling across a Josephson junction.

        References: Smith et al (2020), Catelani et al (2011), Pop et al (2014).

        Only the real part of the (possibly complex) admittance ``Y_qp`` enters the
        spectral density; any imaginary component is discarded.

        Parameters
        ----------
        i:
            state index that, together with ``j``, defines a transition
            (``i->j``).
        j:
            state index that, together with ``i``, defines a transition
            (``i->j``).
        Y_qp:
            complex admittance; a fixed value or a function of ``omega``.
        x_qp:
            quasiparticle density (in units of eV).
        T:
            temperature in Kelvin.
        Delta:
            superconducting gap (in units of eV).
        total:
            if ``False``, return a time/rate associated with the ``i -> j``
            transition only; if ``True``, sum the ``i -> j`` and ``j -> i``
            contributions. Use ``total=False`` when a single direction is
            wanted; see :meth:`t1`.
        esys:
            ``(evals, evecs)`` tuple.
        get_rate:
            whether to return the rate (``True``) or the time (``False``).
        noise_op:
            optional noise operator overriding the default
            ``self.sin_phi_operator(alpha=0.5, beta=0.5 * (2 * pi * self.flux))``.

        Returns
        -------
        time or rate
            decoherence time in the units reported by
            ``scqubits.get_units_time_label()`` (ns by default; the :math:`2\pi` factor
            is already applied), or rate in inverse units.
        """
        if "t1_quasiparticle_tunneling" not in self.supported_noise_channels():
            raise RuntimeError(
                "Noise channel 't1_quasiparticle_tunneling' is not supported in this"
                " system."
            )

        if Y_qp is None:

            def y_qp_fun(omega, T):
                """Based on Eq. S23 in the appendix of Smith et al (2020)."""
                # Note that y_qp_fun is always symmetric in omega, i.e. In Smith et al 2020,
                # we essentially have something proportional to sinh(omega)/omega
                omega = abs(omega)

                Delta_in_Hz = convert_eV_to_Hz(Delta)

                omega_in_Hz = units.to_standard_units(omega) / (2 * np.pi)
                EJ_in_Hz = units.to_standard_units(self.EJ)

                therm_ratio = calc_therm_ratio(omega, T)
                Delta_over_T = calc_therm_ratio(
                    2 * np.pi * Delta_in_Hz, T, omega_in_standard_units=True
                )

                re_y_qp = (
                    np.sqrt(2 / np.pi)
                    * (8 / CONSTANTS["R_k"])
                    * (EJ_in_Hz / Delta_in_Hz)
                    * (2 * Delta_in_Hz / omega_in_Hz) ** (3 / 2)
                    * x_qp
                    * np.sqrt(1 / 2 * therm_ratio)
                    * sp.special.kv(0, 1 / 2 * abs(therm_ratio))
                    * np.sinh(1 / 2 * therm_ratio)
                )

                return re_y_qp

        elif callable(Y_qp):  # Y_qp is a function of omega
            y_qp_fun = Y_qp

        else:  # Y_qp is given as a number

            def y_qp_fun(omega, T):
                return Y_qp

        def spectral_density(omega, T):
            """Based on Eq. 19 in Smith et al (2020)."""
            therm_ratio = calc_therm_ratio(omega, T)

            return (
                2
                * sp.constants.hbar
                * omega
                / sp.constants.e**2
                * complex(y_qp_fun(omega, T)).real
                * (1 / np.tanh(0.5 * therm_ratio))
                / (
                    1 + np.exp(-therm_ratio)
                )  # the last two factors come by writing S(-omega) in terms of  S(omega) form Smith et al.
            )

        # In some literature the operator sin(phi/2) is used, which assumes
        # that the flux is grouped with the inductive term in the Hamiltonian.
        # Here we assume a grouping with the cosine term, which requires us to
        # transform the operator using phi -> phi + 2*pi*flux
        noise_op = noise_op or self.sin_phi_operator(alpha=0.5, beta=0.5 * (2 * np.pi * self.flux))  # type: ignore

        if not (isinstance(noise_op, qt.Qobj) or is_matrix_data(noise_op)):
            raise AttributeError(
                "The type of the matrix noise_op is invalid. It should be an ndarray, a SciPy sparse matrix or array, or a qutip Qobj."
            )
        if isinstance(noise_op, (qt.Qobj)):
            noise_op = Qobj_to_scipy_csc_matrix(noise_op)

        return self.t1(
            i=i,
            j=j,
            noise_op=noise_op,
            T=T,
            spectral_density=spectral_density,
            total=total,
            esys=esys,
            get_rate=get_rate,
        )
