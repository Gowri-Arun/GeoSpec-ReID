# Geometry Integration Handoff

## Verified implementation state

- Branch: `research/geometry`
- Commit: `fc9cd92cd9888d0d1831751602bce8b5dfd19268`
- Scope: this is the implemented standalone geometry component. It contains no
  spectral transformation and does not establish compatibility with another
  module.

## `GeometryConfig` contract

```python
@dataclass(frozen=True)
class GeometryConfig:
    representation: str
    curvature: float = 1.0
    temporal_position_kind: str | None = None
    duplicate_policy: str = "drop_zero_duration"
    descriptor: str = "geodesic_parallel_transport"
    output: str = "mean_std"
    descriptor_version: str = "geometry-v1"
```

`validate()` accepts exactly the following combinations:

| Field | Type | Default | Accepted value(s) |
| --- | --- | --- | --- |
| `representation` | `str` | required | `"poincare_ball"` or `"euclidean_cls"` |
| `curvature` | `float` | `1.0` | exactly `1.0` |
| `temporal_position_kind` | `str | None` | `None` | exactly `"frame_indices"`, `"timestamps"`, or `"sample_order"`; it must not remain `None` |
| `duplicate_policy` | `str` | `"drop_zero_duration"` | exactly `"drop_zero_duration"` |
| `descriptor` | `str` | `"geodesic_parallel_transport"` | Poincare: `"origin_tangent_displacement"`, `"geodesic_parallel_transport"`, `"sampling_aware_geodesic_rate"`, `"mean_rate"`, or `"reversed_temporal_order"`; Euclidean: exactly `"euclidean_displacement"` |
| `output` | `str` | `"mean_std"` | exactly `"mean_std"` |
| `descriptor_version` | `str` | `"geometry-v1"` | exactly `"geometry-v1"` |

Poincare points are validated as inside the open unit ball at `c=1.0`.

## Public descriptor API

```python
def transported_temporal_vectors(
    features: np.ndarray,
    timestamps: np.ndarray | None,
    config: GeometryConfig,
)

def geometry_descriptor(
    features: np.ndarray,
    timestamps: np.ndarray | None,
    config: GeometryConfig,
) -> np.ndarray
```

Despite the parameter name, `timestamps` is the declared temporal-position
array. It must be finite, nondecreasing `float64` with exact shape `[T]`.
`features` must be finite `float32` with shape `[T,D]`, `T >= 2`, and `D >= 1`.
When positions are `None`, only `temporal_position_kind="sample_order"` is
accepted and the implementation creates `float64` positions `0, 1, ..., T-1`.

`transported_temporal_vectors` returns a tuple `(vectors, centers)`:

- `vectors`: `float64`, shape `[N,D]`.
- `centers`: `float64`, shape `[N]`.
- `N` is the count of adjacent input pairs with strictly positive position
  duration.

For `poincare_ball`, the vector is either the adjacent difference of origin-log
coordinates (`origin_tangent_displacement`) or the adjacent `logmap(x_i,
x_{i+1})` parallel transported from `x_i` to the origin (all other supported
Poincare controls). For `euclidean_cls`, it is `features[i+1] - features[i]`.
`sampling_aware_geodesic_rate` and `mean_rate` divide each retained vector by
its positive interval duration. `reversed_temporal_order` reverses the retained
vector rows after filtering; it does not reverse or otherwise alter `centers`.

Each returned interval position is the arithmetic midpoint
`(positions[i] + positions[i + 1]) / 2.0` for the same retained adjacent input
pair. Its unit is therefore the input position unit: source-frame-index units,
sidecar timestamp units, or ordinal sample-order units. It is not a duration,
an original frame index, or a reindexed output ordinal.

## Cache adapter contract

```python
def load_tracklets(
    cache_dir,
    feature_stream="hyperbolic_temporal",
    timestamp_sidecar=None,
)
```

`feature_stream` accepts exactly `"frame_cls"` and `"hyperbolic_temporal"`.
The adapter is read-only and requires `hha_diagnostic_cache_v2` artifacts.

```python
@dataclass(frozen=True)
class TrackletRecord:
    features: np.ndarray
    temporal_positions: np.ndarray
    temporal_position_kind: str
    representation: str
    curvature: float | None
    tracklet_id: str
    pid: int
    camera: int
    modality: int
    dataset_split: str
    sampled_frame_indices: tuple
    source_filenames: tuple
    duplicate_interval_indices: tuple
    checkpoint_sha256: str
    cache_format_version: str
    retrieval_embedding: np.ndarray
    hierarchical_memory: np.ndarray | None
    timestamp_provenance: str | None
```

Feature-stream behavior is verified as follows:

| Requested stream | `features` representation | `features` shape/dtype | `representation` | `curvature` |
| --- | --- | --- | --- | --- |
| `"frame_cls"` | cached per-frame CLS vectors | `[T,D]`, `float32` | `"euclidean_cls"` | `None` |
| `"hyperbolic_temporal"` | cached per-frame Poincare-ball vectors | `[T,D]`, `float32` | `"poincare_ball"` | `1.0` |

The cache also contains `retrieval_embedding` (`float32`, per-record leading
dimension) and optional `hierarchical_memory` (`float32`, per-record leading
dimension), but neither is selected as `features` or consumed by the geometry
descriptor.
Without a sidecar, `temporal_positions` is a copied `float64` conversion of
`sampled_frame_indices`, `temporal_position_kind` is `"frame_indices"`, and
`timestamp_provenance` is `None`. These are cached sampled indices, not parsed
from filenames. With a sidecar, positions are that tracklet's finite,
nondecreasing `float64` values, kind is `"timestamps"`, and provenance is the
required non-empty sidecar `provenance` string. Timestamp units are not defined
by the adapter; the provenance string is the source of that meaning.

`duplicate_interval_indices` is a tuple of raw adjacent sampled-frame-index
positions `i` where `sampled_frame_indices[i + 1] == sampled_frame_indices[i]`.
It remains based on raw sampled indices even when an external timestamp sidecar
is used. Descriptor filtering instead uses the temporal positions actually
passed to `transported_temporal_vectors`.

## Temporal edge cases

- A zero-duration adjacent pair is any passed position pair with equal values.
  It is removed after that pair's vector is computed; rows are not merged or
  bridged across it. At least one positive-duration pair must remain or the
  function raises `ValueError("sequence has no positive-duration intervals")`.
- Descending positions, non-finite positions, non-`float64` positions, and
  invalid feature rank/dtype/non-finite values raise `ValueError`.
- Irregular positive sampling is accepted. Only `sampling_aware_geodesic_rate`
  and `mean_rate` normalize vectors by elapsed position units; all other
  controls aggregate unscaled interval vectors.
- Constant valid sequences produce zero temporal vectors. Their ordinary
  `mean_std` descriptor is all zeros; `mean_rate` likewise returns zero means
  followed by zero standard-deviation slots.
- One positive-duration interval is sufficient. Its ordinary per-coordinate
  standard deviation is zero. Fewer than two feature rows are rejected before
  interval construction.

## Descriptor aggregation

`geometry_descriptor` always returns `float32` shape `[2*D]`.

- Controls other than `mean_rate`: concatenate per-coordinate temporal-vector
  population mean (`numpy.std` default `ddof=0`) and population standard
  deviation: `[mean(D), std(D)]`.
- `mean_rate`: concatenate the per-coordinate mean of duration-normalized
  vectors and `D` literal zeros: `[mean(D), zeros(D)]`.

## Verified fixture and test commands

Run from the repository root:

```bash
python fixtures/geometry/generate_fixture.py .tmp/geometry-cache
python -m unittest discover -s tests/geometry -p "test_*.py"
```

The generator uses `numpy.random.RandomState(17)` and creates one v2 cache
chunk with four six-frame `[6,4]` `float32` CLS and Poincare sequences. The
sampled indices are `[0,2,4,6,8,10]`, `[0,1,1,4,7,11]`, `[0,3,4,8,9,15]`, and
`[0,1,2,3,4,5]`; the final CLS sequence is all zeros. It writes an optional
sidecar whose positions equal each index divided by `10.0` and whose provenance
states that these are synthetic numeric times.

Verified on the branch and commit above:

```text
...........
----------------------------------------------------------------------
Ran 11 tests in 0.544s

OK
```

## Executable examples and observed smoke results

Generate the fixture first using the command above. This loads both streams for
the same synthetic tracklet and extracts a Poincare descriptor:

```python
import numpy as np

from geometry.cache_adapter import load_tracklets
from geometry.config import GeometryConfig
from geometry.descriptor import geometry_descriptor

root = ".tmp/geometry-cache"
hyper = {r.tracklet_id: r for r in load_tracklets(root, "hyperbolic_temporal")}
frames = {r.tracklet_id: r for r in load_tracklets(root, "frame_cls")}
record = hyper["synthetic:1"]
assert np.array_equal(record.temporal_positions, frames[record.tracklet_id].temporal_positions)

config = GeometryConfig(
    record.representation,
    curvature=record.curvature,
    temporal_position_kind=record.temporal_position_kind,
    descriptor="sampling_aware_geodesic_rate",
)
descriptor = geometry_descriptor(record.features, record.temporal_positions, config)
print(record.features.shape, frames[record.tracklet_id].features.shape, descriptor.shape)
```

This is the vector-level input available for spectral composition; it does not
perform any spectral transform:

```python
from geometry.config import GeometryConfig
from geometry.descriptor import transported_temporal_vectors

config = GeometryConfig(
    record.representation,
    curvature=record.curvature,
    temporal_position_kind=record.temporal_position_kind,
    descriptor="sampling_aware_geodesic_rate",
)
vectors, interval_positions = transported_temporal_vectors(
    record.features, record.temporal_positions, config
)
print(vectors.shape, vectors.dtype, interval_positions.shape, interval_positions.dtype)
```

Observed smoke result for `synthetic:1`:

```text
shared_positions True
feature_shapes_dtypes (6, 4) float32 (6, 4) float32
descriptor (8,) float32 True
vectors (4, 4) float64 (4,) float64 [0.5, 2.5, 5.5, 9.0]
duplicate_interval_indices (1,)
```

## Proposed joint integration acceptance tests

The following are proposals, not current cross-module verification:

1. Load both streams for identical tracklet IDs and assert equal default
   positions, metadata identity (`pid`, `camera`, `modality`), and expected
   representation/config pairing.
2. Feed `transported_temporal_vectors` output to the spectral consumer and
   assert its declared accepted shape `[N,D]`, temporal-position companion
   shape `[N]`, dtype conversion policy, and deterministic output.
3. Cover the duplicated `synthetic:1` tracklet and assert four retained vectors
   with interval positions `[0.5, 2.5, 5.5, 9.0]` under frame-index positions.
4. Repeat the duplicate case with a timestamp sidecar to establish whether
   duplicate sampled indices and duplicate timestamps are intentionally treated
   differently.
5. Cover nonuniform positive intervals using both unscaled and rate descriptors
   and verify the spectral module's sampling assumptions explicitly.
6. Cover constant vectors, exactly one retained interval, and all-zero-duration
   input, including agreed error or fallback behavior on the spectral side.
7. Persist and validate a full composed-input schema containing geometry version,
   descriptor control, representation, curvature, position kind, position units,
   and timestamp provenance.

## Outstanding decisions requiring joint approval

- **Irregular sampling:** choose whether a spectral consumer accepts irregular
  `interval_positions`, resamples, rejects them, or requires one of the
  duration-normalized controls. The geometry component currently permits them.
- **Spectral input dtype:** vectors returned for composition are `float64`; cache
  features and aggregate descriptors are `float32`. Decide whether the spectral
  boundary consumes `float64` or converts explicitly to `float32`.
- **Normalization:** no cross-module spectral normalization is implemented.
  Decide whether to use raw transported vectors, duration-normalized vectors,
  per-tracklet normalization, dataset normalization, and how zero-variance
  cases behave.
- **Configuration/versioning:** geometry accepts only `geometry-v1`. Agree on a
  serialized composed-contract schema, ownership and compatibility policy for
  geometry and spectral versions, and whether all descriptor controls may be
  composed.
- **Timestamp meaning:** sidecar units and provenance are external metadata.
  Agree on accepted units, clock origin, and policy when raw duplicate frame
  indices have distinct external timestamps.
