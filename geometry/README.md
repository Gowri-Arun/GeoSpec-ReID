# Geometry Research Component

This isolated module is a proposed shared interface, not a change to HHA or the
existing GeoSpec benchmark. It reuses the Poincare equations in
`model_hyperbolic_poincare/manifolds/poincare.py` and `geospec_benchmark.py` at
curvature `c=1`: `lambda_x=2/(1-c||x||^2)`, `log_x(y)`, Mobius addition,
gyration, and `PT_x_to_y(u)=gyr[y,-x](u) lambda_x/lambda_y`. NumPy calculations
are float64. The open-ball validation rejects, rather than projects, points with
`||x|| >= 1/sqrt(c)`; divisions/artanh use `1e-15` numerical guards.

## Descriptor contract

```python
geometry_descriptor(features: np.ndarray, timestamps: np.ndarray | None,
                    config: GeometryConfig) -> np.ndarray
```

`features` is finite float32 `[T,D]`, `T>=2`; supplied positions are finite,
nondecreasing float64 `[T]`. Missing positions are allowed only with explicit
`temporal_position_kind="sample_order"`, which creates ordinal positions and
does not claim frame or capture time semantics. Supported declared kinds are
`frame_indices`, `timestamps`, and `sample_order`.

`GeometryConfig` has `representation`, `curvature`, `temporal_position_kind`,
`duplicate_policy`, `descriptor`, `output`, and `descriptor_version`. Only HHA
verified `curvature=1.0`, `drop_zero_duration`, `mean_std`, and `geometry-v1`
are accepted. `poincare_ball` supports origin-tangent displacement, geodesic
parallel transport, sampling-aware rate, mean-rate, and reversed-order controls.
`euclidean_cls` supports the Euclidean displacement control. No FFT is included.

The lower-level `transported_temporal_vectors` returns float64 `[N,D]` vectors
and `[N]` midpoint positions after dropping zero-duration intervals. It errors
when none remain. The aggregation is new (not the benchmark): concatenate
per-coordinate mean and standard deviation, yielding fixed dimension `2*D`
float32. The `mean_rate` control uses mean followed by zero standard-deviation
slots, retaining the same dimension.

## Read-only cache adapter

`load_tracklets(cache_dir, feature_stream="hyperbolic_temporal",
timestamp_sidecar=None)` validates and reads v2 manifest/chunks with
`allow_pickle=False`. It returns `TrackletRecord` containing: `features`,
`temporal_positions`, `temporal_position_kind`, `representation`, `curvature`,
`tracklet_id`, `pid`, `camera`, `modality`, `dataset_split`,
`sampled_frame_indices`, `source_filenames`, `duplicate_interval_indices`,
`checkpoint_sha256`, `cache_format_version`, `retrieval_embedding`, optional
`hierarchical_memory`, and `timestamp_provenance`.

Default positions are cached sampled frame indices, never numeric filename
parsing. A timestamp sidecar must be `{"provenance": "...", "timestamps":
{"tracklet_id": [..]}}`; it is validated exhaustively. `frame_cls` maps to
`euclidean_cls`; `hyperbolic_temporal` maps to `poincare_ball` at c=1.

```python
record = load_tracklets("cache", "hyperbolic_temporal")[0]
config = GeometryConfig(record.representation, curvature=record.curvature,
    temporal_position_kind=record.temporal_position_kind,
    descriptor="sampling_aware_geodesic_rate")
vector = geometry_descriptor(record.features, record.temporal_positions, config)
```

## Fixture and tests

```bash
python fixtures/geometry/generate_fixture.py .tmp/geometry-cache
python -m unittest discover -s tests/geometry -p "test_*.py"
python -m unittest tests.test_baseline_infrastructure tests.test_geospec_benchmark tests.test_synthetic_hha
```

The fixture is synthetic only. Mathematical parity is tested against Torch HHA,
but that is not scientific validation, real-data evaluation, or compatibility
with a collaborator's spectral interface. Integration requires a jointly agreed
descriptor schema and an inspected spectral consumer; composition should consume
`transported_temporal_vectors`, not add spectral code here.
