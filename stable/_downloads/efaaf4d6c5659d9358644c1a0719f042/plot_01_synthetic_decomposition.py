# filepath: /examples/plot_01_synthetic_decomposition.py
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
r"""
A series with a known decomposition
===================================

The model is handed a series built from the parts it is meant to find: a
linear trend, a slow oscillation whose frequency rises through the sample
and whose amplitude steps up two-thirds of the way through, a faster
oscillation at a fixed frequency, and noise. The example fits it twice.
The first fit uses the published penalty weights and shows what they do
with a series like this: the trend head reproduces the series and the
components carry nothing. The second fit changes two things, the drift
penalties and where the frequencies start, and recovers the planted
decomposition: the straight-line trend, the fixed sinusoid at its
frequency and amplitude, the chirp from its first cycle to its last, and
a third component that carries nothing because nothing is left for it.

Both fits are read with the same tools, which is the point: the
identities the package guarantees hold for either, and only the
variance accounting tells them apart.
"""

# %%
# The series
# ----------
# Four hundred and eighty steps. The slow component's frequency runs from
# 0.08 to 0.20 radians per step (periods of 79 down to 31 steps), its
# amplitude from 0.5 to 1.5 around step 300; the fast component sits at
# 0.60 (a period of about 10 steps).

import matplotlib.pyplot as plt
import numpy as np

from ns_sdn.spectral_decomposition import NSSDN, Penalties, Stage

rng = np.random.default_rng(7)
n = 480
t = np.arange(n, dtype=float)
omega_slow = 0.08 + 0.00025 * t
amp_slow = 1.0 + 0.5 * np.tanh((t - 300) / 30)
slow = amp_slow * np.sin(np.cumsum(omega_slow))
fast = 0.4 * np.sin(0.60 * t)
trend_true = 0.004 * t
y = trend_true + slow + fast + 0.05 * rng.standard_normal(n)
planted = slow + fast

fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(t, y, lw=0.9, label="series")
ax.plot(t, trend_true, lw=1.2, ls="--", label="planted trend")
ax.set_xlabel("step")
ax.legend(loc="upper left")
ax.set_title("A trend, a chirp with a step in amplitude, a fast sinusoid, noise")
plt.tight_layout()

# %%
# The published weights
# ---------------------
# Three components, a 32-dimensional state and the published stage-A
# penalty weights on a short schedule. Under the filtered alignment the
# state at ``t`` has seen ``y[t]``, and the trend head is a linear read of
# that state, so the cheapest way to lower the loss is to route the
# series through :math:`B_t`. The published amplitude and frequency
# weights are far too small to stop it, and nothing penalizes the trend
# or the phase offsets at all.

naive = NSSDN(y, k=3, state_dim=32, schedule=(Stage(5e-3, 150),), seed=0).fit()
print(
    f"published weights: trend variance {np.var(naive.trend):.4f}, "
    f"components' variance {np.var(naive.oscillation):.4f}, "
    f"series variance {np.var(y):.4f}"
)

# %%
# A fit that decomposes
# ---------------------
# Two changes. The first is the starting frequencies. The loss is periodic
# in each frequency, with basins about one cycle per sample wide, so a
# component started far from an oscillation seldom reaches it, and
# torch's initialization starts every component near 0.69 radians per
# step. The periodogram says where to start instead, but which stretch of
# the series it is taken over matters when a frequency moves. The phase
# integrates forward from the first step, so the frequency a component
# needs at the start is the one the oscillation has at the start. The
# whole-sample periodogram of a chirp peaks at its energy centroid, here
# about 0.16, where the late, loud cycles are; a component started there
# is out of phase with the opening of the chirp, and the cheapest repair
# is to close its gate for the first two hundred steps. The periodogram
# of the first half peaks near 0.10, and from there the component follows
# the chirp up. Half the sample is the compromise: a shorter window sits
# closer to the opening frequency but resolves the fixed sinusoid too
# coarsely to stay in phase with it to the end.
#
# The second is a schedule whose drift penalties bind. Stage A pins the
# trend (:math:`\lambda_B = 100` says the trend head may carry nothing
# faster than 0.1 radians per step) while leaving the amplitudes and
# offsets soft enough to lock onto the oscillations; stage B is
# :meth:`Penalties.from_cutoff`, which sets the trend, amplitude and
# offset weights to :math:`\omega_c^{-2}` so that none of those heads can
# carry a movement faster than :math:`\omega_c = 0.05` radians per step (a
# period of 126 steps) more cheaply than the sinusoids can. Starting
# stiff does not work: the heads are random reads of the state at
# initialization and a stiff penalty drives a component to silence before
# it finds anything. The learning rates are lower than the first fit's
# because the phase-integrated loss is sharp: at
# :math:`5 \times 10^{-3}` a component that has locked onto an oscillation
# can be thrown back out of its basin. Stage B is the longer one because
# following the chirp is what it spends its steps on; at half the length
# some seeds have not finished.

schedule = (
    Stage(2e-3, 300, Penalties(trend=100.0, amplitude=1.0, frequency=10.0, offset=10.0)),
    Stage(1e-3, 600, Penalties.from_cutoff(0.05)),
)
whole = NSSDN(y, k=3, frequency_init="periodogram").initial_frequencies
opening = NSSDN(y[: n // 2], k=3, frequency_init="periodogram").initial_frequencies
print("periodogram peaks, whole sample:", whole.round(3))
print("periodogram peaks, first half:  ", opening.round(3))

model = NSSDN(y, k=3, state_dim=32, frequency_init=opening, schedule=schedule, seed=0)
res = model.fit()
print(res.summary())

# %%
# The identity
# ------------
# Trend plus the sum of the component contributions is the emission,
# exactly, for either fit; the emission reconstructs the series closely
# under the published weights because the trend head is doing it, and
# less closely here because the heads are no longer allowed to.

for name, fit in (("published weights", naive), ("decomposition", res)):
    rebuilt = fit.trend + fit.components.sum(axis=1)
    print(
        f"{name:>18s}: identity {bool(np.allclose(rebuilt, fit.emission, atol=1e-5))}, "
        f"emission RMSE {np.sqrt(np.mean(fit.reconstruction_resid**2)):.4f}, "
        f"one-step RMSE {np.sqrt(fit.sigma2):.4f}"
    )

# %%
# Where the variance went
# -----------------------
# The question with a known answer. The planted oscillation accounts for
# two-thirds of the series' variance; ``oscillation`` is what the
# components account for, ``trend`` what the trend head does.

rows = {
    "series": y,
    "planted trend": trend_true,
    "planted oscillation": planted,
    "trend, published weights": naive.trend,
    "oscillation, published weights": naive.oscillation,
    "trend, decomposition": res.trend,
    "oscillation, decomposition": res.oscillation,
}
for name, values in rows.items():
    print(f"{name:>32s} variance {np.var(values):8.4f}")
print(
    f"correlation of the fitted trend with the planted trend: "
    f"{np.corrcoef(res.trend, trend_true)[0, 1]:.3f}"
)
print(
    f"correlation of the fitted oscillation with the planted one: "
    f"{np.corrcoef(res.oscillation, planted)[0, 1]:.3f}"
)

fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True, sharey="row")
for col, (name, fit) in enumerate((("published weights", naive), ("decomposition", res))):
    axes[0, col].plot(t, y, lw=0.8, color="0.6", label="series")
    axes[0, col].plot(t, trend_true, lw=1.0, ls="--", color="k", label="planted trend")
    axes[0, col].plot(t, fit.trend, lw=1.4, label="trend head $B_t$")
    axes[0, col].set_title(f"{name}: the trend head")
    axes[1, col].plot(t, planted, lw=0.8, color="0.6", label="planted oscillation")
    axes[1, col].plot(t, fit.oscillation, lw=1.2, label="components' contribution")
    axes[1, col].set_title(f"{name}: the components")
    axes[1, col].set_xlabel("step")
for ax in axes.ravel():
    ax.legend(loc="upper left", fontsize=8)
plt.tight_layout()

# %%
# The component paths
# -------------------
# Effective amplitude, instantaneous frequency and gate per component,
# the paper's Figures 4 and 5, with the planted values drawn through the
# panels. One component sits on the fast sinusoid at 0.60 with the
# planted amplitude of 0.4. One carries the chirp: its frequency climbs
# with the planted line and its amplitude steps up around step 300, more
# gradually than the planted step because the cutoff limits how fast an
# amplitude may move. The third is silent. Its frequency, near 2.0, is
# off the top of the middle panel and means nothing: a component with no
# power has no identified frequency.

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
for j in range(res.k):
    axes[0].plot(t, res.effective_amplitude[:, j], label=f"component {j + 1}")
    axes[1].plot(t, res.frequency[:, j], label=f"component {j + 1}")
    axes[2].plot(t, res.gate[:, j], label=f"component {j + 1}")
axes[0].plot(t, amp_slow, color="k", ls="--", lw=1, label="planted slow amplitude")
axes[0].axhline(0.4, color="k", ls=":", lw=1, label="planted fast amplitude")
axes[1].plot(t, omega_slow, color="k", ls="--", lw=1, label="planted slow")
axes[1].axhline(0.60, color="k", ls=":", lw=1, label="planted fast")
axes[0].set_ylabel("effective amplitude")
axes[1].set_ylabel("frequency (rad/step)")
axes[1].set_ylim(0.0, 0.75)
axes[2].set_ylabel("gate")
axes[2].set_xlabel("step")
for ax, loc in zip(axes, ("upper left", "center right", "upper left"), strict=True):
    ax.legend(loc=loc, fontsize=8, ncol=2)
axes[0].set_title("Amplitude, frequency and gate paths against the planted values")
plt.tight_layout()

print("mean frequency per component:", res.frequency.mean(axis=0).round(3))
print(
    "frequency range per component:",
    res.frequency.min(axis=0).round(3),
    "to",
    res.frequency.max(axis=0).round(3),
)
print("power share per component:   ", res.power_share.round(3))

# %%
# The spectral state
# ------------------
# The same reading in permutation-invariant coordinates: the centroid and
# dispersion of the power-weighted frequency measure, and how many
# components it effectively uses. The centroid falls from between the
# two oscillations toward the chirp's frequency as the chirp's amplitude
# steps up. The effective count starts at two, when the oscillations have
# similar power, and falls toward one as the chirp comes to dominate; the
# silent component never enters it.

state = res.spectral_state()
print(state.summary())

fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
axes[0].plot(t, state.centroid, label="centroid")
axes[0].fill_between(
    t,
    state.centroid - state.dispersion,
    state.centroid + state.dispersion,
    alpha=0.25,
    label="centroid $\\pm$ dispersion",
)
axes[0].set_ylabel("frequency (rad/step)")
axes[0].legend(loc="upper right")
axes[1].plot(t, state.effective_count, label="effective count")
axes[1].plot(t, state.participation_ratio, label="participation ratio")
axes[1].set_ylim(0.9, res.k + 0.1)
axes[1].set_ylabel("components")
axes[1].set_xlabel("step")
axes[1].legend(loc="upper right")
axes[0].set_title("Spectral-state coordinates over the sample")
plt.tight_layout()

# %%
# The predicted alignment
# -----------------------
# Trained to predict ``y[t]`` from the state after ``y[t - 1]`` instead,
# the network is a forecaster and the one-step error is the thing it
# minimizes. The comparison is the one the papers' two framings turn on.
# Under the published weights the trend head is an unconstrained
# nonlinear autoregression of the state and it forecasts well, with
# components that carry nothing. Under the decomposition schedule the
# sinusoids carry the oscillation forward through their phase and the
# paths are readable, but the heads are no longer free to forecast: the
# one-step error lands between the random walk's and the unconstrained
# fit's. Where in between varies from run to run more than anything else
# on this page.

fwd = NSSDN(
    y,
    k=3,
    state_dim=32,
    alignment="predicted",
    frequency_init=opening,
    schedule=schedule,
    seed=0,
).fit()
fwd_naive = NSSDN(
    y, k=3, state_dim=32, alignment="predicted", schedule=(Stage(5e-3, 150),), seed=0
).fit()
target = y[1:]
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))  # noqa: E731
forecasts = {
    "random walk": y[:-1],
    "predicted, published weights": fwd_naive.fittedvalues,
    "predicted, decomposition schedule": fwd.fittedvalues,
    "filtered, decomposition schedule": res.fittedvalues,
}
for name, values in forecasts.items():
    print(f"one-step RMSE, {name:>34s}: {rmse(target, values):.4f}")
variances = {
    "predicted, published weights": fwd_naive.oscillation,
    "predicted, decomposition schedule": fwd.oscillation,
    "planted": planted,
}
for name, values in variances.items():
    print(f"oscillation variance, {name:>34s}: {np.var(values):.4f}")

# %%
# What this shows
# ---------------
# The network has four heads that are linear reads of a state which has
# seen the observation the emission is scored against: the trend, the
# gated amplitudes, the phase offsets and, through the cumulative phase,
# the frequencies. Any of them can reproduce the series on its own, and
# under the published weights the trend head does, on this series and on
# the published one (see the user guide's nuances page). The sinusoids
# carry the series only when every other head is held slower than the
# oscillations, which is what :meth:`Penalties.from_cutoff` arranges,
# and only when they start in phase with the oscillations, which is what
# the opening-stretch periodogram arranges. The price is forecast skill:
# trained as a forecaster, the constrained fit gives up part of the
# unconstrained fit's advantage over the random walk.
#
# What comes back is then readable against the planted values. The trend
# head is the planted line. The fixed sinusoid is found to two decimals,
# with its amplitude. The chirp is one component whose frequency rises
# with the planted one over the whole sample. The spare component stays
# silent, which is the correct answer to a question with two oscillations
# in it. What does not come back is the sharpness of the amplitude step:
# the same cutoff that keeps the amplitudes from carrying the series
# smooths a thirty-step change into one several times as long.
#
# The starting frequencies are read off the data, not the planted
# values, but the choice of window is a judgement. Taking the periodogram
# over the whole sample is right for oscillations whose frequency holds
# still; for one that moves, compare it with the opening stretch's, and
# start from the latter when they disagree.
#
# On a real series there is no planted answer to check against, and a
# component that is not silent has to be read through the same
# accounting that told these two fits apart: ``power_share``, the
# variance of ``oscillation`` against ``trend``, a period shorter than
# the sample, and a start that was chosen rather than inherited.
