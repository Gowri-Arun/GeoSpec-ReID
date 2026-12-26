# Geometry fixture

Generate a deterministic synthetic v2 cache with:

```bash
python fixtures/geometry/generate_fixture.py .tmp/geometry-cache
```

It contains four six-frame `[6, 4]` CLS and Poincare sequences, two identities,
two modalities, repeated indices, nonuniform spacing, and a constant CLS sequence.
Numeric timestamp sidecars are external to the cache and must carry explicit
provenance and a temporal unit.
These values are fixtures, not real HHA outputs. Invalid-cache cases are constructed
in unit tests so no invalid artifacts need be retained.
