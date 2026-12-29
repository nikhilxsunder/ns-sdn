.. meta::
   :description: What NS-SDN does that a reader of the papers may not expect: the trend head absorbing the series and the penalties, initialization and schedule that stop it, the weekly-fill frequency artifact, permutation identifiability, criteria caveats, short-schedule behaviour, and what reproduces across machines.

Nuances
=======

Things the model does that are correct, documented, and still surprising
on first contact. Each entry says what happens, why, and what to do
about it.

The trend head absorbs the series
---------------------------------

Four of the five heads are linear reads of a state that has seen the
observation the emission is scored against. Under the filtered
alignment the transition at :math:`t` consumes :math:`y_t` and the
target is :math:`y_t`; under the predicted alignment it consumes
:math:`y_{t-1}` and the cheapest emission is :math:`y_{t-1}`. Either
way the trend head :math:`B_t = W_B h_t + b_B` can carry the series by
itself, and so can the gated amplitudes (modulating a sinusoid point by
point), the phase offsets (steering :math:`\sin(\theta + \phi_t)` to
any value in :math:`[-A, A]`) and, through the cumulative phase, the
frequencies. The sinusoids are the one part of the emission that cannot
reproduce an arbitrary series, so they are also the part the optimizer
reaches for last.

What stops that is the drift penalties, and only if they bind. A head
that carries a sinusoid of amplitude :math:`a` and frequency
:math:`\omega` radians per step pays :math:`\lambda a^2 (1 - \cos\omega)
\approx \lambda a^2 \omega^2 / 2` of penalty per row against the
:math:`a^2 / 2` of prediction loss it saves, so it is a cheaper carrier
than the components whenever :math:`\omega < \lambda^{-1/2}`. The
published weights (:math:`\lambda_A = 2 \times 10^{-4}`,
:math:`\lambda_\omega = 8 \times 10^{-4}`, nothing on the trend or the
offsets) put that cutoff near 70 radians per step, far above the
Nyquist rate, so nothing binds: on the published DGS10 run the trend
head is the scaled series
with its daily noise, and the paper's amplitude paths rise together
exactly where the level is at its 2020 extreme, because they are reads
of the same state rather than spectral amplitudes. The gallery's
:doc:`synthetic example <../auto_examples/plot_01_synthetic_decomposition>`
shows the same thing on a series whose decomposition is known, and
then shows what it takes to get the planted decomposition back:

1. **Penalties that bind.**
   :meth:`~ns_sdn.spectral_decomposition.Penalties.from_cutoff` sets
   the trend, amplitude and offset weights to :math:`\omega_c^{-2}`, so
   that none of those heads can carry a movement faster than
   :math:`\omega_c` more cheaply than the sinusoids. The offset weight
   is a new term (``offset``); without it the offsets absorb frequency
   corrections the ``frequency`` path does not show. The frequency
   weight is a smoothness prior of its own, and the fits are
   insensitive to it over two orders of magnitude.
2. **A starting point near the data.** The loss is periodic in each
   frequency with basins about one cycle per sample wide, and torch's
   initialization starts every component near 0.69 radians per unit
   time. ``frequency_init="periodogram"`` starts them at the
   :math:`K` largest periodogram peaks instead (ignoring peaks slower
   than two cycles per sample, which are leakage from the trend and
   seed a component that reproduces the trend as a quarter-sine), with
   the head's weight at zero so each component begins at a constant
   frequency. For an oscillation whose frequency moves, take the peaks
   over the opening stretch instead: the phase integrates forward, so a
   component has to be in phase at the start, and the whole-sample
   peak of a chirp is its energy centroid. On the gallery's series a
   component started at that centroid shuts its gate for the first two
   hundred steps, and one started from the first half's periodogram
   follows the chirp throughout. Build a model on the opening stretch
   with ``frequency_init="periodogram"``, read its
   ``initial_frequencies``, and pass them to the full fit.
3. **Soft, then stiff.** At initialization the heads are random reads
   of the state, and a stiff penalty applied from the first step drives
   a component to silence before it has locked onto anything. The
   example runs a stage that pins the trend alone before the cutoff
   stage, twice as long, at learning rates of :math:`2 \times 10^{-3}` and
   :math:`10^{-3}`; at :math:`5 \times 10^{-3}` the phase-integrated
   loss is sharp enough that a locked component can be thrown out of
   its basin.

Two things follow. A forecaster and a decomposition are different fits
of the same network: with its heads unconstrained the trend head is a
nonlinear autoregression of the state and forecasts better than the
constrained fit on the synthetic series, so the published forecasting
results and a reading of the paths as a spectrum do not come from the
same weights. And a fit's components mean something only after the
accounting has been done: ``power_share``, the variance of
``oscillation`` against ``trend``, and a period shorter than the
sample, before any path is read.

The weekly-fill artifact
------------------------

The published DGS10 series is placed on a calendar-day grid and gaps of
up to seven days are filled forward, so every weekend is two repeated
values. That is a seven-day structure in the input, and
:math:`2\pi / 7 \approx 0.898` radians per day is close to the lowest
frequency the published run reports (0.90 to 0.95). The softplus head
initializes near :math:`\log 2 \approx 0.693`, so a component that
drifts up to the weekly frequency is doing cheap work on the fill rather
than finding a cycle in yields.

Keep the published grid when reproducing the papers; for new analysis,
fit on the business-day series with the integer grid and note that the
frequency unit is then radians per trading day. Compare the frequency
paths of the two fits before attributing a component to the economy.

Components are identified up to permutation
-------------------------------------------

Nothing in the default model orders the components, so the index
:math:`k` is arbitrary: refit with another seed and component 3 may be
component 11. The summary's last note says so. Comparisons across fits
must therefore go through permutation-invariant objects, which is what
the :doc:`spectral state <spectral_state>` is for, or through
``ordered_frequency=True``, which parameterizes the frequencies as
increasing and identifies the components by rank. The ordered
parameterization is a different model from the published one (it
changes the frequency head and the parameter count, and it confines the
frequencies to the Nyquist band), so say which you used.

Compression is where disentanglement is weakest
-----------------------------------------------

Two components with the same frequency and offset are one component
with a different amplitude; as frequencies converge, the split of power
between them is not determined by the data. The spectral-compression
reading of 2020 is therefore exactly the regime in which per-component
amplitudes and gates are least identified. ``disentanglement_score``
and ``active`` are the checks, and the measure-level coordinates
(centroid, dispersion, effective count) are the quantities that remain
meaningful through it.

Two RMSEs, one fit
------------------

Under the filtered alignment the summary reports an *Emission RMSE*
and a *One-step RMSE*, and they can differ by an order of magnitude.
The first is the error of reconstructing :math:`y_t` from a state that
has seen :math:`y_t`; the second is the error of carrying that emission
forward as the forecast of :math:`y_{t+1}`. Only the second is a
forecast error, only the second enters ``llf`` and the criteria, and
even it should be read against the random walk. See
:doc:`forecasting`.

Information criteria charge the nominal parameter count
-------------------------------------------------------

``n_params`` is the number of trainable weights, which for a weight-
decayed, drift-penalized network overstates its effective degrees of
freedom, and ``llf`` is a Gaussian likelihood concentrated at a
penalized optimum rather than a maximum. BIC in particular will prefer
the smallest ``k`` almost regardless of fit. Use the criteria to rank
values of ``k`` within one engine configuration and seed, and prefer
the holdout one-step error and the spectral-state coordinates for
decisions that matter.

Short schedules are exploratory
-------------------------------

Most examples in this documentation fit in seconds with a one-stage
schedule of tens of steps. That is enough to exercise the API and to
see the shapes and identities, and not enough for the components to
mean anything; the synthetic gallery example, which is meant to be read
as a decomposition, runs the two-stage cutoff schedule described above.
Fits reported in a paper should use the published schedule or a
documented alternative, with ``seed`` set and a seed sweep for any
claim about a particular component.

What reproduces across machines
-------------------------------

The architecture and its parameter count; the validation, the scaling
and the alignment logic; the identities between the paths. Trained
weights reproduce exactly on one machine with one seed, and
approximately across BLAS backends and torch versions. The published
58,849-parameter count is checked by the test suite; the published
metrics are reproduced by the :doc:`reproduction example <../auto_examples/plot_03_reproduce_orss>` to the tolerance those differences
allow.

Torch threads
-------------

Training is a sequence of small recurrent passes, which gains little
from many threads and can lose to contention on shared CI runners.
``torch.set_num_threads`` before fitting is the control; two to four
threads is usually the fastest setting for the published size.
