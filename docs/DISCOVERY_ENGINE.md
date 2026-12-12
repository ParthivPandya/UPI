# Discovery Engine Specification

Every algorithm implements `upi.discovery.base.DiscoveryAlgorithm` and exposes `DetectorImplementation` metadata (`algorithm_id`, `algorithm_version`, `supported_modalities`, `input_requirements`, `output_schema`, `parameters`, `complexity`, `license`, `known_limitations`).

## Implemented Algorithm Families
- `upi.statistical.v1`: Pearson/Spearman associations, KMeans regimes, IsolationForest anomalies.
- `upi.temporal.v1`: Z-normalized motifs, discords, mean-shift change points, FFT periodicity, shapelet candidates.
- `upi.sequential.v1`: Frequent n-grams and Markov state transitions with lift.
- `upi.structural.v1`: NetworkX triangle motifs and hub-star structures.
- `upi.semantic.v1`: PMI-weighted concept co-occurrence.
- `upi.software_ast.v1`: Python AST broad-except and nested-loop detection.
- `upi.multimodal_media.v1`: Spatial hotspots, image gradient structures, video motion transitions.
- `NoveltyDetector`: Assigns `UPI-NOVEL-*` (`PROVISIONAL` / `UNVERIFIED`) to unmatched patterns.
