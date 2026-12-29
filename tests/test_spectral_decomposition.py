# filepath: /tests/test_spectral_decomposition.py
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
"""Behavioral tests: the alignments, the published configuration, pickling, the flags, recovery."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from ns_sdn.exceptions import DimensionError, NumericalError, SpecificationError
from ns_sdn.spectral_decomposition import NSSDN, NSSDNResult, Penalties, Stage
from ns_sdn.spectral_state import SpectralState, _wasserstein_1d

SHORT = (Stage(1e-2, 40),)
ONE_STEP = (Stage(1e-9, 1),)


def chirp(n: int = 400, seed: int = 0) -> np.ndarray:
    """The design-notebook sanity series: ramped amplitude, drifting frequency, linear trend."""
    t = np.arange(n, dtype=np.float64)
    amplitude = 0.3 + 0.25 / (1.0 + np.exp(-(t - n / 2) / 30.0))
    omega = 0.03 + 0.00005 * t
    y = 0.001 * (t - n / 2) + amplitude * np.sin(np.cumsum(omega))
    return y + 0.02 * np.random.default_rng(seed).standard_normal(n)


@pytest.fixture(scope="module")
def filtered() -> NSSDNResult:
    return NSSDN(chirp(), k=4, state_dim=24, schedule=(Stage(1e-2, 200),), seed=0).fit()


@pytest.fixture(scope="module")
def predicted() -> NSSDNResult:
    return NSSDN(
        chirp(), k=4, state_dim=24, alignment="predicted", schedule=(Stage(1e-2, 200),), seed=0
    ).fit()


def test_published_configuration_parameter_count() -> None:
    model = NSSDN(chirp(50), seed=0)
    assert (model.k, model.state_dim, model.transition, model.alignment) == (
        16,
        128,
        "gru",
        "filtered",
    )
    assert model._build_network().n_parameters == 58_849
    assert [(s.learning_rate, s.steps) for s in model.schedule] == [(1e-3, 1200), (4e-4, 1800)]
    assert model.schedule[0].penalties == Penalties(amplitude=2e-4, frequency=8e-4)
    assert model.schedule[1].penalties == Penalties(amplitude=3e-4, frequency=1.5e-3)


def test_filtered_rows_and_one_step_protocol(filtered: NSSDNResult) -> None:
    n = filtered.endog.shape[0]
    assert filtered.emission.shape == (n,) and filtered.amplitude.shape == (n, 4)
    assert filtered.observed.shape == (n,) and filtered.nobs == n - 1
    assert np.allclose(filtered.fittedvalues, filtered.emission[:-1])
    assert np.allclose(filtered.resid, filtered.endog[1:] - filtered.fittedvalues)
    full = np.concatenate([filtered.endog, chirp(100, seed=2)])
    holdout = filtered.predict(full)[-100:]
    assert holdout.shape == (100,)
    assert np.allclose(holdout, filtered.decompose(full)["emission"][-101:-1])
    assert np.sqrt(np.mean(filtered.reconstruction_resid**2)) < np.sqrt(filtered.sigma2)


def test_predicted_rows_use_only_data_through_t_minus_one(predicted: NSSDNResult) -> None:
    n = predicted.endog.shape[0]
    assert predicted.emission.shape == (n - 1,) and predicted.observed.shape == (n - 1,)
    assert np.allclose(predicted.fittedvalues, predicted.emission)
    y = chirp(seed=1)
    base = predicted.predict(y)
    bumped = y.copy()
    bumped[250] += 1.0
    shifted = predicted.predict(bumped)
    assert np.allclose(base[:250], shifted[:250])
    assert not np.isclose(base[250], shifted[250])
    one = predicted.forecast(1)
    assert np.allclose(
        one, predicted.predict(np.concatenate([predicted.endog, [0.0]]))[-1:], atol=1e-6
    )


def test_paths_reproduce_the_emission(filtered: NSSDNResult, predicted: NSSDNResult) -> None:
    for res in (filtered, predicted):
        assert res.r_squared > 0.95
        assert np.allclose(res.trend + res.components.sum(axis=1), res.emission, atol=1e-5)
        assert np.allclose(res.oscillation, res.components.sum(axis=1), atol=1e-5)
        assert np.allclose(res.effective_amplitude, np.abs(res.mix) * res.amplitude)
        assert np.allclose(res.amplitude, res.amplitude_raw * res.gate)
        assert np.all(res.frequency > 0.0) and np.all((res.gate > 0.0) & (res.gate < 1.0))
        assert np.isclose(res.power_share.sum(), 1.0)


def test_scaled_paths_are_the_training_units(filtered: NSSDNResult) -> None:
    paths = filtered.decompose(scaled=True)
    assert np.allclose(paths["observed"], filtered.scale.transform(filtered.endog))
    assert np.allclose(
        paths["trend"] * filtered.scale.slope + filtered.scale.offset, filtered.trend
    )
    assert np.allclose(paths["amplitude"] * filtered.scale.slope, filtered.amplitude)
    assert np.allclose(paths["frequency"], filtered.frequency)
    assert paths["observed"].min() >= -1.0 - 1e-9 and paths["observed"].max() <= 1.0 + 1e-9


def test_forecast_shapes(filtered: NSSDNResult) -> None:
    assert filtered.forecast(1).shape == (1,) and filtered.forecast(12).shape == (12,)


def test_pickle_roundtrip(filtered: NSSDNResult) -> None:
    clone = pickle.loads(pickle.dumps(filtered))
    assert np.allclose(clone.forecast(5), filtered.forecast(5))
    assert np.allclose(clone.predict(filtered.endog), filtered.fittedvalues)
    assert clone.n_params == filtered.n_params and clone.alignment == "filtered"


def test_rendering_and_frames(filtered: NSSDNResult) -> None:
    text = str(filtered)
    assert "NSSDN(k=4) Results" in text and "component 1" in text and "Filtered alignment" in text
    frame = filtered.to_pandas()
    assert frame.shape == (400, 4 + 6 * 4)
    assert "component_4" in frame.columns and "phase_offset_1" in frame.columns
    table = filtered.compare(filtered, criterion="bic")
    assert table.columns[3] == "BIC"


def test_ordered_frequencies_are_strictly_increasing() -> None:
    res = NSSDN(chirp(200), k=3, state_dim=8, ordered_frequency=True, schedule=SHORT, seed=0).fit()
    assert np.all(np.diff(res.frequency, axis=1) > 0.0)
    assert res.frequency.max() < np.pi


def test_timeaware_transition_and_irregular_grid() -> None:
    y = chirp(150)
    time = np.cumsum(np.random.default_rng(0).uniform(0.5, 1.5, size=150))
    for alignment in ("filtered", "predicted"):
        res = NSSDN(
            y,
            time=time,
            k=2,
            state_dim=8,
            alignment=alignment,
            transition="timeaware",
            schedule=SHORT,
            seed=0,
        ).fit()
        assert res.fittedvalues.shape == (149,)
        assert res.forecast(3, time=time[-1] + np.array([1.0, 2.0, 3.5])).shape == (3,)


def test_exogenous_columns_are_required_at_forecast_time() -> None:
    y = chirp(150)
    x = np.random.default_rng(0).standard_normal((150, 2))
    res = NSSDN(y, exog=x, k=2, state_dim=8, schedule=SHORT, seed=0).fit()
    with pytest.raises(DimensionError):
        res.forecast(3)
    assert res.forecast(3, exog=np.zeros((3, 2))).shape == (3,)
    with pytest.raises(DimensionError):
        res.predict(y)


def test_penalties_and_objectives_are_wired() -> None:
    weights = Penalties(
        amplitude=1e-3,
        frequency=1e-3,
        phase_curvature=1e-4,
        trend=1e-4,
        sparsity=1e-3,
        spectrum=1e-4,
        offset=1e-4,
    )
    res = NSSDN(
        chirp(120), k=2, state_dim=8, objective="huber", penalties=weights, schedule=SHORT, seed=0
    ).fit()
    assert set(res.history[-1].parts) == {
        "prediction",
        "amplitude",
        "frequency",
        "phase_curvature",
        "trend",
        "sparsity",
        "spectrum",
        "offset",
    }


def test_penalties_from_cutoff() -> None:
    stiff = Penalties.from_cutoff(0.05)
    assert (stiff.trend, stiff.amplitude, stiff.offset) == (400.0, 400.0, 400.0)
    assert stiff.frequency == 10.0
    assert (stiff.phase_curvature, stiff.sparsity, stiff.spectrum) == (0.0, 0.0, 0.0)
    assert Penalties.from_cutoff(0.5, frequency=2.0).frequency == 2.0
    assert Penalties().offset == 0.0
    for bad in (0.0, -0.1, float("inf"), float("nan")):
        with pytest.raises(SpecificationError):
            Penalties.from_cutoff(bad)
    with pytest.raises(SpecificationError):
        Penalties(offset=-1.0)


def test_frequency_init_explicit_sets_constant_starting_frequencies() -> None:
    y = chirp(120)
    start = np.array([0.05, 0.4, 1.3])
    model = NSSDN(y, k=3, state_dim=8, frequency_init=start, schedule=ONE_STEP, seed=0)
    assert np.allclose(model.initial_frequencies, start)
    assert model.frequency_init is not model.initial_frequencies
    res = model.fit()
    assert np.allclose(res.frequency, start[None, :], atol=1e-5)
    assert res.n_params == NSSDN(y, k=3, state_dim=8, seed=0)._build_network().n_parameters
    linear = NSSDN(
        y,
        k=3,
        state_dim=8,
        positive_frequency=False,
        frequency_init=start,
        schedule=ONE_STEP,
        seed=0,
    ).fit()
    assert np.allclose(linear.frequency, start[None, :], atol=1e-5)
    ordered = NSSDN(
        y, k=3, state_dim=8, ordered_frequency=True, frequency_init=start, schedule=ONE_STEP, seed=0
    ).fit()
    assert np.allclose(ordered.frequency, start[None, :], atol=1e-5)


def test_frequency_init_periodogram_finds_planted_sinusoids() -> None:
    t = np.arange(400.0)
    y = 0.01 * t + np.sin(0.3 * t) + 0.5 * np.sin(1.1 * t)
    model = NSSDN(y, k=2, state_dim=8, frequency_init="periodogram", schedule=ONE_STEP, seed=0)
    assert np.allclose(model.initial_frequencies, [0.3, 1.1], atol=0.02)
    assert model.frequency_init == "periodogram"
    assert NSSDN(y, k=2, state_dim=8, seed=0).initial_frequencies is None
    assert NSSDN(y, k=2, state_dim=8, frequency_init="default", seed=0).initial_frequencies is None
    many = NSSDN(y, k=6, state_dim=8, frequency_init="periodogram", seed=0).initial_frequencies
    assert many.shape == (6,) and np.all(np.diff(many) > 0.0) and many.max() < np.pi
    res = model.fit()
    assert np.allclose(res.frequency, model.initial_frequencies[None, :], atol=1e-5)


def test_frequency_init_default_leaves_the_published_fit_unchanged() -> None:
    y = chirp(120)
    base = NSSDN(y, k=2, state_dim=8, schedule=SHORT, seed=0).fit()
    same = NSSDN(y, k=2, state_dim=8, schedule=SHORT, seed=0, frequency_init="default").fit()
    other = NSSDN(y, k=2, state_dim=8, schedule=SHORT, seed=0, frequency_init="periodogram").fit()
    assert np.array_equal(base.emission, same.emission)
    assert not np.allclose(base.frequency, other.frequency)


def test_frequency_init_errors() -> None:
    y = chirp(60)
    with pytest.raises(SpecificationError):
        NSSDN(y, k=2, frequency_init="welch")
    with pytest.raises(DimensionError):
        NSSDN(y, k=2, frequency_init=[0.1, 0.2, 0.3])
    with pytest.raises(DimensionError):
        NSSDN(y, k=2, frequency_init=[[0.1, 0.2]])
    with pytest.raises(SpecificationError):
        NSSDN(y, k=2, frequency_init=[0.1, -0.2])
    with pytest.raises(NumericalError):
        NSSDN(y, k=2, frequency_init=[0.1, np.nan])
    with pytest.raises(SpecificationError):
        NSSDN(y, k=2, frequency_init=[0.1, 1e-5])
    with pytest.raises(SpecificationError):
        NSSDN(y, k=2, ordered_frequency=True, frequency_init=[0.4, 0.2])
    with pytest.raises(SpecificationError):
        NSSDN(y, k=2, ordered_frequency=True, frequency_init=[0.2, 4.0])


def test_slow_heads_recover_a_planted_decomposition() -> None:
    """The gallery's claim in miniature: binding penalties plus a periodogram start.

    Under the published penalties the trend head reproduces the series and
    the components carry nothing; under a soft-then-stiff cutoff schedule
    from the periodogram peaks they carry the planted oscillation at its
    planted frequencies.
    """
    rng = np.random.default_rng(3)
    n = 300
    t = np.arange(n, dtype=np.float64)
    level = 0.003 * t + np.cumsum(0.01 * rng.standard_normal(n))
    oscillation = 0.8 * np.sin(0.25 * t + 0.4) + 0.5 * np.sin(1.1 * t)
    y = level + oscillation + 0.03 * rng.standard_normal(n)
    schedule = (
        Stage(5e-3, 150, Penalties(trend=100.0, amplitude=1.0, frequency=10.0, offset=10.0)),
        Stage(2e-3, 150, Penalties.from_cutoff(0.05)),
    )
    res = NSSDN(y, k=2, state_dim=16, frequency_init="periodogram", schedule=schedule, seed=0).fit()
    naive = NSSDN(y, k=2, state_dim=16, schedule=(Stage(5e-3, 150),), seed=0).fit()
    share = np.var(res.oscillation) / np.var(oscillation)
    assert 0.7 < share < 1.3
    assert np.var(naive.oscillation) / np.var(oscillation) < 0.05
    assert np.corrcoef(res.oscillation, oscillation)[0, 1] > 0.9
    assert np.corrcoef(res.trend, level)[0, 1] > 0.9
    found = np.sort(res.frequency.mean(axis=0))
    assert np.allclose(found, [0.25, 1.1], rtol=0.05)


def test_specification_errors() -> None:
    y = chirp(50)
    with pytest.raises(SpecificationError):
        NSSDN(y, k=0)
    with pytest.raises(SpecificationError):
        NSSDN(y, alignment="smoothed")
    with pytest.raises(SpecificationError):
        NSSDN(y, objective="mae")
    with pytest.raises(SpecificationError):
        Stage(0.0, 10)
    with pytest.raises(SpecificationError):
        Penalties(amplitude=-1.0)
    with pytest.raises(DimensionError):
        NSSDN(np.ones((10, 2)))


def test_spectral_state(filtered: NSSDNResult) -> None:
    state = filtered.spectral_state()
    assert isinstance(state, SpectralState)
    assert state.nobs == filtered.emission.shape[0]
    assert np.allclose(state.weight.sum(axis=1), 1.0)
    assert np.all(state.velocity >= 0.0)
    assert np.all((state.effective_count >= 1.0 - 1e-9) & (state.effective_count <= 4.0 + 1e-9))
    assert 0.0 <= state.disentanglement_score <= 1.0
    assert "Spectral state" in str(state)


def test_wasserstein_closed_form() -> None:
    a = np.array([0.1, 0.5])
    w = np.array([0.5, 0.5])
    assert _wasserstein_1d(a, w, a, w) == 0.0
    assert np.isclose(_wasserstein_1d(a, w, a + 0.2, w), 0.2)
    assert np.isclose(_wasserstein_1d(a, np.array([1.0, 0.0]), a, np.array([0.0, 1.0])), 0.4)
