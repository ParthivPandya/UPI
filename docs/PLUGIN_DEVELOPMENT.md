# Plugin & Domain Adapter Development Tutorial

## 1. Writing a Custom Discovery Algorithm

Every discovery plugin subclasses `upi.discovery.base.DiscoveryAlgorithm` and exposes full reproducibility metadata:

```python
from upi.core.models import ContextSpec, Modality, PatternDefinition, PatternFamily
from upi.discovery.base import DiscoveryAlgorithm, DiscoveryCandidate
from upi.ingestion.engine import DatasetBundle


class RangeAnomalyAlgorithm(DiscoveryAlgorithm):
    algorithm_id = "custom.range_anomaly.v1"
    algorithm_version = "1.0.0"
    supported_modalities = (Modality.TABULAR,)
    input_requirements = {"min_rows": 5}
    parameters = {"z_threshold": 3.0}
    complexity = "O(N)"
    license = "Apache-2.0"
    known_limitations = ["Assumes unimodal numeric feature distributions."]

    def discover(self, dataset: DatasetBundle, **kwargs):
        # Return list[DiscoveryCandidate]
        return []
```

Register and run:

```python
from upi import PatternEngine

engine = PatternEngine()
engine.discovery.register_algorithm(RangeAnomalyAlgorithm())
```

## 2. Writing a Custom Domain Similarity Adapter

Subclass `upi.dna.similarity.DomainSimilarityAdapter` to customize dimension weighting for `PatternDNAEngine.compare(..., domain_weights=adapter.dimension_weights())`.
