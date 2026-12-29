# filepath: /src/ns_sdn/engine/_internals/_initializers.py
#
# Copyright (c) 2026 Nikhil Sunder
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
r"""Data-driven starting points for the frequency head.

The loss of a sinusoidal component is periodic in its frequency, with
basins about one cycle per sample wide, so a component that starts far
from an oscillation in the data seldom travels to it: under the
published initialization every frequency starts near
:math:`\operatorname{softplus}(0) \approx 0.69` radians per unit time and
stays in that neighbourhood. This module does two things about it.
:func:`_periodogram_frequencies` reads the :math:`K` largest peaks of the
series' periodogram, and :func:`_apply_frequency_init` writes a set of
frequencies into the head so that every component starts at a constant
frequency,

.. math::

   W_\omega \leftarrow 0, \qquad
   b_\omega \leftarrow \operatorname{link}^{-1}(\omega^{(0)}),

under whichever link the head uses: the identity, the softplus of the
published run, or the cumulative-softmax gaps of the ordered head. The
weight grows from zero through training, so state dependence of the
frequency is learned rather than drawn at random.

Example:
    >>> import numpy as np
    >>> t = np.arange(400.0)
    >>> y = np.sin(0.3 * t) + 0.5 * np.sin(1.1 * t) + 0.002 * t
    >>> _periodogram_frequencies(y, t, 2).round(2)
    array([0.3, 1.1])
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

from ...exceptions import SpecificationError
from .._core._defaults import _FREQUENCY_FLOOR, _PERIODOGRAM_MIN_CYCLES
from ._modules import _SpectralNetwork

__all__ = ["_apply_frequency_init", "_periodogram_frequencies"]


def _periodogram_frequencies(
    endog: npt.NDArray[np.float64],
    time: npt.NDArray[np.float64],
    k: int,
    *,
    min_cycles: int = _PERIODOGRAM_MIN_CYCLES,
) -> npt.NDArray[np.float64]:
    r"""The ``k`` largest periodogram peaks of a series, in radians per unit time.

    The series is linearly detrended on its index, Hann-windowed, and
    transformed by a real FFT on the grid's median step
    :math:`\bar\Delta`. A peak is a bin whose power exceeds its left
    neighbour and is at least its right neighbour's, at a frequency of
    at least ``min_cycles`` cycles over the sample,

    .. math::

       \omega_i = \frac{2\pi i}{n\bar\Delta}, \qquad
       \omega_i \ge \frac{2\pi\,\text{min\_cycles}}{n\bar\Delta},

    which excludes the direct-current bin and the leakage a trend and the
    sample edges put into the slowest bins. Peaks are ranked by power and
    the top ``k`` returned in ascending order. When fewer than ``k`` peaks
    exist the remaining slots are spread log-uniformly over the band from
    the floor to the Nyquist rate :math:`\pi / \bar\Delta`, so the result
    always has ``k`` strictly positive entries.

    An irregular grid is treated as regular at its median step, which is
    the resolution a periodogram has on such a grid anyway; the result
    is a starting point, not an estimate.

    Args:
        endog: ``(n,)`` the series on any scale.
        time: ``(n,)`` the strictly increasing grid.
        k: Number of frequencies wanted, at least one.
        min_cycles: Slowest admissible peak, in cycles per sample.

    Returns:
        ``(k,)`` float64 frequencies, ascending.

    Example:
        A chirp spreads its power over a plateau and the peak lands at
        the plateau's energy centroid; a fixed sinusoid is found exactly:

        >>> import numpy as np
        >>> t = np.arange(480.0)
        >>> y = np.sin(np.cumsum(0.08 + 0.00025 * t)) + 0.4 * np.sin(0.6 * t)
        >>> _periodogram_frequencies(y, t, 2).round(3)
        array([0.144, 0.602])
        >>> _periodogram_frequencies(y, t, 4).shape
        (4,)
    """
    n = int(endog.shape[0])
    step = float(np.median(np.diff(time))) if n > 1 else 1.0
    index = np.arange(n, dtype=np.float64)
    if n > 1:
        slope, intercept = np.polyfit(index, endog, 1)
        detrended = endog - (slope * index + intercept)
    else:
        detrended = endog - endog.mean()
    power = np.abs(np.fft.rfft(detrended * np.hanning(n))) ** 2
    omega = 2.0 * np.pi * np.fft.rfftfreq(n, d=step)
    floor = 2.0 * np.pi * min_cycles / (n * step)
    nyquist = np.pi / step
    peaks = [
        i
        for i in range(1, power.shape[0] - 1)
        if power[i] > power[i - 1] and power[i] >= power[i + 1] and omega[i] >= floor
    ]
    peaks.sort(key=lambda i: -power[i])
    chosen = [float(omega[i]) for i in peaks[:k]]
    missing = k - len(chosen)
    if missing > 0:
        low = min(floor, nyquist / 2.0)
        chosen.extend(float(v) for v in np.geomspace(low, nyquist, missing + 2)[1:-1])
    return np.sort(np.asarray(chosen, dtype=np.float64))


def _apply_frequency_init(network: _SpectralNetwork, omega: npt.NDArray[np.float64]) -> None:
    r"""Start every component of ``network`` at the frequencies ``omega``.

    Zeroes the frequency head's weight and sets its bias to the inverse
    link of ``omega``:

    * linear head: :math:`b = \omega`;
    * positive head: :math:`b = \log(e^{\omega - \varepsilon_\omega} - 1)`,
      the inverse softplus after removing the floor;
    * ordered head: with :math:`\omega_0 = \omega_{\min}` and
      :math:`\omega_{K+1} = \omega_{\max}`, the :math:`K + 1` logits are
      :math:`b_j = \log\bigl((\omega_j - \omega_{j-1}) /
      (\omega_{\max} - \omega_{\min})\bigr)`, whose softmax is the gap
      vector, so the cumulative sum reproduces ``omega`` exactly.

    Args:
        network: The module to initialize in place.
        omega: ``(k,)`` frequencies in radians per unit time, strictly
            positive; strictly increasing and strictly inside the band
            under the ordered head, above the floor
            :math:`\varepsilon_\omega` under the positive one.

    Raises:
        SpecificationError: If the frequencies are not admissible under
            the head's parameterization; the message says which rule.

    Example:
        >>> import numpy as np
        >>> import torch
        >>> net = _SpectralNetwork(
        ...     input_dim=1, state_dim=8, k=3, transition="gru", positive_frequency=True,
        ...     ordered_frequency=False, gating=True, frequency_min=1e-3, frequency_max=3.14,
        ... )
        >>> _apply_frequency_init(net, np.array([0.1, 0.3, 0.6]))
        >>> heads = net.emit(torch.randn(5, 8))
        >>> heads.frequency[0].detach().numpy().round(4)
        array([0.1, 0.3, 0.6], dtype=float32)
    """
    values = np.asarray(omega, dtype=np.float64)
    if network.ordered_frequency:
        low, high = network.frequency_min, network.frequency_max
        if np.any(np.diff(values) <= 0.0):
            raise SpecificationError(
                "ordered frequencies need a strictly increasing frequency_init; "
                f"got {values.tolist()}."
            )
        if values[0] <= low or values[-1] >= high:
            raise SpecificationError(
                "frequency_init must lie strictly inside the ordered band "
                f"({low}, {high:.6g}); got {values.tolist()}."
            )
        edges = np.concatenate([[low], values, [high]])
        gaps = np.diff(edges) / (high - low)
        bias = np.log(gaps)
    elif network.positive_frequency:
        if np.any(values <= _FREQUENCY_FLOOR):
            raise SpecificationError(
                "frequency_init must exceed the frequency floor "
                f"{_FREQUENCY_FLOOR} under positive_frequency; got {values.tolist()}."
            )
        bias = np.log(np.expm1(values - _FREQUENCY_FLOOR))
    else:
        bias = values
    if bias.shape[0] != network.frequency.bias.shape[0]:
        raise SpecificationError(
            f"frequency_init needs {network.frequency.bias.shape[0]} values for this head; "
            f"got {bias.shape[0]}."
        )
    with torch.no_grad():
        network.frequency.weight.zero_()
        network.frequency.bias.copy_(
            torch.as_tensor(bias, dtype=network.frequency.bias.dtype).to(
                network.frequency.bias.device
            )
        )
