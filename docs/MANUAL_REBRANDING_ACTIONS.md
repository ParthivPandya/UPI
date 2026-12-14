# Manual Rebranding Actions Checklist (`UPI` → `VeriPattern`)

This document separates actions **completed automatically in code/repo** from **owner/external-platform steps** that require account permissions on external registries.

---

## 1. Completed Automatically in Repository
- Created canonical `veripattern` package (`src/veripattern/`) and tested `upi` deprecation compatibility shim (`src/upi/__init__.py`).
- Updated `pyproject.toml` (`name = "veripattern"`, `version = "0.6.0"`, scripts `veripattern` & `upi`, GitHub URLs `ParthivPandya/VeriPattern`).
- Updated TypeScript SDK (`sdk/typescript/package.json`, `veripattern-client.ts`, compatibility `upi-client.ts`).
- Rebuilt starter packs cleanly in `packs/` (`*.vpack.json` + `veripattern_community_public.pem`).
- Updated Docker (`Dockerfile`, `docker-compose.yml`, `docker-compose.backends.yml`), Conda draft (`conda/meta.yaml`), workflows, examples, and documentation.
- Verified availability of `veripattern` on PyPI JSON, PEP 503 PyPI Simple, npm, and GitHub global search (2026-12-14).

---

## 2. Owner Manual / Account Actions Required on External Services

1. **PyPI (`pypi.org`) — Register Trusted Publisher for `veripattern`:**
   - Log into `https://pypi.org/manage/account/publishing/`.
   - Add a **Pending Trusted Publisher**:
     - **PyPI Project Name:** `veripattern`
     - **Owner:** `ParthivPandya`
     - **Repository name:** `VeriPattern`
     - **Workflow name:** `release.yml`
     - **Environment name:** `pypi`
   - Once registered, publishing GitHub Release `v0.6.0` (or next release tag) triggers `.github/workflows/release.yml` to publish `veripattern` directly via OIDC without storing API tokens.
2. **Legacy PyPI Notice on `upi-engine` (Optional):**
   - Preserve existing `upi-engine` (`0.1.0`–`0.5.0`) history (do **not** yank or delete).
   - Optionally publish one final deprecation-notice `upi-engine` transition note pointing README links to `pip install veripattern`.
3. **npm Registry (`npmjs.com`) (Optional for TypeScript SDK):**
   - Publish `@veripattern/sdk` from `sdk/typescript/` if distributing JS/TS packages publicly.
4. **Conda-Forge Feedstock (Optional):**
   - Fork `conda-forge/staged-recipes` and submit `conda/meta.yaml` with the real PyPI sdist SHA-256 checksum after `veripattern 0.6.0` lands on PyPI.
5. **Formal Legal Trademark Search (Optional before commercial trademark registration):**
   - Consult IP counsel for USPTO TESS / IP India Nice Classes 9 & 42 clearance before filing trademarks.
