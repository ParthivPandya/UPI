# Migration Guide: `UPI` (`upi-engine`) → `VeriPattern` (`veripattern`)

VeriPattern is the evolved, rebranded continuation of **Universal Pattern Intelligence (`UPI` / `upi-engine`)**, created to avoid search and naming collisions with India's Unified Payments Interface (`UPI`) and sharpen focus on **leakage-free ML validation, independent replication, cross-dataset transferability checks, and universal reusable pattern knowledge**.

---

## 1. Quick Summary of Changes

| Legacy (`upi-engine <= 0.5.0`) | New (`veripattern >= 0.6.0`) | Backward Compatibility |
|---|---|---|
| `pip install upi-engine` | `pip install veripattern` | Prior `upi-engine` (`0.1.0`–`0.5.0`) remains untouched on PyPI |
| `import upi` | `import veripattern` | `import upi` emits `DeprecationWarning` and aliases `veripattern` |
| `from upi.sdk import PatternEngine` | `import veripattern` (`veripattern.analyze(...)` / `veripattern.PatternEngine`) | `from upi.sdk import PatternEngine` resolves to same class |
| `upi discover ...` CLI | `veripattern analyze ...` / `veripattern discover ...` | `upi` CLI binary remains installed as deprecated alias |
| `.upipack.json` packs | `.vpack.json` packs | `PatternPackManager` installs both `.vpack.json` & `.upipack.json` |
| `veripattern-registry.db` | `veripattern_registry.db` (default) | Pass `--db upi_registry.db` or `PatternEngine("upi_registry.db")` |
| `UPIClient` (`@upi-engine/client`) | `VeriPatternClient` (`@veripattern/sdk`) | `UPIClient` & `upi-client.ts` re-export `VeriPatternClient` |
| `UPI_API_KEY` / `UPI_TEST_*` | `VERIPATTERN_API_KEY` / `VERIPATTERN_TEST_*` | Both `VERIPATTERN_*` and `UPI_*` env vars supported |

---

## 2. Updating Python Code

### Minimal Migration (Low-Level Engine)
```python
# Before
from upi import Modality, PatternEngine, ReplicationEvidence

# After (Recommended)
from veripattern import Modality, PatternEngine, ReplicationEvidence
```

### Recommended High-Level Workflow (`v0.6.0+`)
```python
import veripattern

report = veripattern.analyze(
    data=df,
    target="failure",
    task="classification",
    timestamp="timestamp",
    validation="walk_forward",
)
print(report.summary)
```

---

## 3. Migrating Pattern Packs & Registries

- **Existing SQLite Databases:** Your existing `upi_registry.db` files require no destructive migration—open them directly with `PatternEngine("upi_registry.db")` or `veripattern inspect <ID> --db upi_registry.db`.
- **Legacy Envelopes (`1.0.0`):** Automatically upgrade to `1.1.0` via `veripattern.core.migrations.migrate_envelope(...)`.
- **Legacy Packs (`.upipack.json`):** `DetectorRegistry` retains `"upi.detector.*"` aliases alongside `"veripattern.detector.*"`, and `PatternPackManager.search_directory()` discovers both `.vpack.json` and `.upipack.json`.
