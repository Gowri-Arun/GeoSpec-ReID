# Spectral descriptor notes

## Contract and representations

`tools/spectral_descriptors.py` accepts chronological `float32` features
\(x_0,\ldots,x_{T-1}\in\mathbb{R}^D\), optional timestamps, and a serializable
`SpectralConfig`. It returns a finite `float32` descriptor. A dense `[B,T,D]`
batch returns `[B,K]`; individual sequences may have different lengths while
retaining the same \(K\) for the same configuration.

The supported per-interval increments are:

- **Euclidean:** \(q_i=x_{i+1}-x_i\).
- **Origin tangent:** \(q_i=\log_0(x_{i+1})-\log_0(x_i)\), with features
  interpreted as points in a Poincare ball.
- **Geodesic:** \(q_i=P_{x_i\rightarrow 0}\log_{x_i}(x_{i+1})\), parallel
  transporting the geodesic displacement to the origin.

The hyperbolic modes reuse the repository's `PoincareBall.logmap0`,
`PoincareBall.logmap`, and `PoincareBall.ptransp`. Hyperbolic inputs must be
finite and strictly inside the Poincare ball of radius \(1/\sqrt{c}\). The
HHA-compatible preset fixes \(c=1.0\), matching `network/model.py`; custom
curvature is appropriate only for points generated in that same geometry.
Do not pass Euclidean `frame_cls` values to a hyperbolic representation.

For positive interval duration \(\Delta t_i=t_{i+1}-t_i\), the rate is
\(v_i=q_i/\Delta t_i\). Timestamps must be finite, length-matched, and
nondecreasing. Decreasing timestamps are rejected, never sorted. If omitted,
unit-spaced frame indices are used.

## Estimators and exact midpoint equations

Let \(S=t_{T-1}-t_0\) be total elapsed duration, \(s_i\in[0,1]\) the normalized
midpoint of interval \(i\), and \(N_+\) the number of positive-duration
intervals. For harmonics \(k\) on the configured grid:

### Duration-weighted midpoint estimator (default)

\[
C_k^{\mathrm{duration}}
=\frac{1}{S}\sum_{i:\Delta t_i>0}
q_i\,\exp(-2\pi\mathrm{i}k s_i)
=\frac{1}{S}\sum_{i:\Delta t_i>0}
v_i\Delta t_i\,\exp(-2\pi\mathrm{i}k s_i).
\]

This is the composite midpoint approximation to the time-average Fourier
coefficient of a piecewise-constant interval-rate signal. It weights by elapsed
time and normalizes by total valid elapsed duration. The phase is evaluated at
the interval midpoint; the method is still an approximation to an integral,
not an exact transform for a varying within-interval signal.

### Equal-valid-interval estimator (controlled comparison)

\[
C_k^{\mathrm{equal}}
=\frac{1}{N_+}\sum_{i:\Delta t_i>0}
v_i\,\exp(-2\pi\mathrm{i}k s_i).
\]

This gives each positive-duration interval equal weight. It is not a
time-average when interval durations differ. Both estimator choices are
explicit in `SpectralConfig.fourier_estimator`.

The phase coordinate is selected independently:

- `uniform`: \(s_i=(r_i+\tfrac12)/N_+\), where \(r_i\) is the chronological
  rank of positive-duration interval \(i\).
- `sampling_aware`: \(s_i=((t_i+t_{i+1})/2-t_0)/S\), based on timestamps.

With uniform timestamps, these phase grids agree. With irregular timestamps,
`uniform` is an index-position control while `sampling_aware` uses observed
spacing. In either mode, inserting a zero-duration interval does not shift the
phase or frequency support of the positive-duration intervals. Frequencies are
cycles over normalized elapsed time in `sampling_aware` mode and over
normalized interval rank in `uniform` mode; neither is in hertz.

## Repeated timestamps

An interval with \(\Delta t_i=0\) has zero measure and contributes neither to
the coefficient numerator nor to the duration/equal-interval denominator.
Its rate is undefined and is never evaluated by division. A sequence with no
positive-duration interval—including a one-frame sequence or a sequence of
entirely repeated timestamps—is rejected.

The valid-interval count \(N_+\) also limits runtime frequency support to
\(\min(F,\lfloor N_+/2\rfloor+1)\), with unsupported output slots zero-filled.
Thus repeated timestamps do not create frequency information or shift the
uniform phase grid. This differs from the previous zero-rate/equal-slot
implementation, which included zero intervals in a \(1/(T-1)\) average. That
behavior did not create a nonzero term directly, but it diluted coefficients
and could shift the uniform phase grid. If repeated timestamps mark a real
instantaneous event rather than padding, that event is not represented by
these estimators.

## Frequency grid, dimensions, and short sequences

The HHA-compatible reference configuration uses six frames, hence five
interval samples. For real interval signals on a uniform grid, the independent
nonnegative DFT-bin count is \(\lfloor M/2\rfloor+1\), where \(M\) is the
interval count. The six-frame preset therefore uses at most three harmonics:
\(k=0,1,2\). The previous four-bin choice included \(k=3\), whose magnitude
duplicates \(k=2\) for five uniformly spaced real samples.

`reference_sequence_length` defines the supported uniform-grid reference;
configuration validation rejects a harmonic count above its independent-bin
limit. For an input with \(N_+\) positive-duration intervals, only
\(\min(F,\lfloor N_+/2\rfloor+1)\) harmonics are evaluated and the remaining
configured output slots are zero. No temporal samples are padded. The output
dimension remains fixed:

- Magnitude: \(K=FD\), flattened frequency-major.
- Real/imaginary: \(K=2FD\), with real and imaginary values interleaved per
  feature channel within each harmonic.

For example, \(D=768,F=3\) gives 2304 magnitude values, or 4608
real/imaginary values. These dimensions do not imply that all input lengths
contain \(F\) independent measurements. A one-interval sequence resolves only
DC; its higher slots are zero. A sequence with no positive-duration interval
is rejected.

For irregular sampling, a nonuniform Fourier sum has no general uniform-grid
Nyquist theorem. The configured grid is capped using the reference uniform
grid to avoid known redundant harmonics there, but irregular gaps can still
make coefficients aliased, correlated, or poorly resolved.

## Coefficient representation and normalization

`coefficient_representation="magnitude"` returns \(|C_k|\) and discards phase.
`"real_imag"` returns the real and imaginary parts separately, retaining the
complex coefficient phase for ablation. Neither is selected based on retrieval
performance.

`normalization="none"` preserves coefficient scale. `normalization="l2"`
divides the complete flattened descriptor by its Euclidean norm; an all-zero
descriptor remains zero. L2 normalization removes global spectral magnitude,
which may encode average feature-change rate. Magnitude versus real/imaginary
and unnormalized versus L2-normalized outputs are separate experimental
choices.

## Interval API

`tools/spectral_intervals.py` consumes interval vectors that already share one
vector space. It applies no hyperbolic map. The frame API above is unchanged
except that L2 normalization now scales by the largest absolute value, so
`real_imag` descriptors are unit-norm and keep their signs.

### Exact integration

For a rate that is constant at \(q_i/\Delta t_i\) on an interval with midpoint
\(m_i\), substituting \(u=t-m_i\) in the normalized Fourier integral gives

\[
\frac{1}{S}\frac{q_i}{\Delta t_i}e^{-2\pi\mathrm{i}k(m_i-t_0)/S}
\int_{-\Delta t_i/2}^{\Delta t_i/2}e^{-2\pi\mathrm{i}ku/S}\,du
=\frac{q_i}{S}\,\mathrm{sinc}\!\left(\frac{k\Delta t_i}{S}\right)
e^{-2\pi\mathrm{i}k(m_i-t_0)/S},
\]

with \(\mathrm{sinc}(x)=\sin(\pi x)/(\pi x)\), which is `np.sinc`. Summing over
\(i\) gives `integration="exact"`; omitting the sinc factor gives
`"midpoint"`. The result is exact for the piecewise-constant model, not for
unobserved motion inside an interval. On \(N\) equal intervals the two differ
only by the fixed factor \(\mathrm{sinc}(k/N)\) per harmonic. On unequal
intervals only the exact form maps a constant rate to pure DC.

### Contract

- `value_kind` is mandatory: `displacement` is \(q_i\), `rate` is
  \(q_i/\Delta t_i\).
- Zero-duration rows are dropped and counted. The formula alone would treat
  such a displacement as an impulse, since \(\mathrm{sinc}(0)=1\).
- `sampling="irregular"` uses observed durations and is valid for any input.
  `"uniform"` raises unless durations are equal.
- The result carries raw complex coefficients, a resolved-harmonic mask, and
  interval counts. Normalization affects only the descriptor.
- A sequence without a valid interval raises `NoValidIntervalError`.
  `no_valid_interval="zero"` instead returns a zero descriptor with
  `valid=False`. A motionless sequence is also zero but stays `valid=True`.

### Adapter for geometry-v1

`transported_temporal_vectors` (`research/geometry`, `d76fb31`) returns vectors
and centers, without durations or value kind. Centers alone do not determine
durations: `[1, 3]` fits both `[0, 2, 4]` and `[0.5, 1.5, 4.5]`. The adapter
therefore requires the positions that were passed to geometry, checks them
against the centers, and reads the value kind from the geometry descriptor
name. It rejects unknown descriptors, other contract versions, mismatched
positions, and `reversed_temporal_order`, whose rows no longer match their
centers. `mean_rate` and `sampling_aware_geodesic_rate` return the same
vectors, so they are one spectral arm. The adapter cannot detect a caller that
supplies the wrong geometry config.

### Controls

- `matched_time_domain_descriptor` averages the same rate signal over equal
  time bins, with the same output dimension as the spectral descriptor.
- `shuffle_intervals` permutes whole (value, duration) intervals. Reversal and
  cyclic shifts leave every coefficient magnitude unchanged, so they are never
  drawn. With three or fewer intervals no effective shuffle exists, and the
  function says so.

## Retrieval protocol

`tools/spectral_protocol.py` scores a pair as HHA plus centred spectral
evidence, or exactly as HHA when either tracklet is invalid. It reports the
full set, the valid subset (identical samples for every method), query strata
by sampling class, and fallback counts per direction. Fusion constants must
come from held-out training identities.

HHA's loader keeps test tracklets of at least 12 frames. From VCM metadata,
with six sampled frames:

- **Official (at least 12 frames):** 9,683 tracklets, 440 nonuniform (220 IR,
  220 RGB), none without a valid interval. Full and valid-subset results
  coincide here.
- **Extended (all lengths):** 10,802 tracklets, 108 without a valid interval.
  IR to RGB has 52 such queries and 56 such gallery items; RGB to IR has 56
  and 52. This set is not comparable with published HHA results.

`configs/spectral_ablation.json` lists the planned arms. None has been run.

## Complexity and reproducibility

For \(T\) frames, feature dimension \(D\), and \(F\) harmonics, interval
construction costs \(O(TD)\), and midpoint coefficient evaluation costs
\(O(FTD)\). Working storage is \(O(TD+FD)\), excluding hyperbolic tensor
intermediates. NumPy and hyperbolic operations use float64 internally; output
is checked and returned as float32.

Reproducible experiments must freeze and report:

- checkpoint hash, model revision, and exact tensor source (`frame_cls` versus
  `hyperbolic_temporal`);
- frame sampler, sequence length, image preprocessing, timestamp source and
  units, and treatment of repeated timestamps;
- geometry, curvature, estimator, phase mode, reference sequence length,
  harmonic count, coefficient representation, and normalization;
- retrieval scoring, fusion procedure, identity splits, random seeds, and all
  development-only selection decisions.

HHA's training-cache timestamps are sampled frame indices unless an externally
verified timestamp source is supplied. Filenames alone are not verified
capture times. Test-set labels must not be used to select any of the above.

## Limitations

- Midpoint integration approximates a continuous-time coefficient; it assumes
  a piecewise-constant rate over each interval.
- Equal-valid-interval coefficients intentionally estimate a sample-weighted
  statistic, not a time-weighted one.
- A fixed descriptor size does not create temporal resolution. Short sequences
  leave higher harmonics zero; irregular sampling can still alias.
- Magnitude coefficients lose phase and some temporal-order information;
  real/imaginary coefficients retain phase but remain coordinate-wise and do
  not encode cross-channel spectral covariance.
- Origin-tangent and transported-geodesic representations depend on the
  chosen Poincare origin and model geometry.
- These descriptors and notes make no retrieval-performance or novelty claim.
