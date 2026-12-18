# 📓 atrium-page-classification — agent_dev_logs/DEVLOG.md (timeline index)
> _Historical page-image classification. Open issue: #58 (decision-model experiments, 2026-10-20; renamed 2026-11-06 "Decision Models (DM) application to incoming documents", a sub-issue of atrium-project#83; parked during the pilot phase since 2026-11-11); #64 (the
> scheduled-smoke failure of 10-27) closed 2026-11-04; no open pull request (11-28). #61 (the directory-run bug) closed
> 2026-10-22, fixed in **v1.9.6-beta**; #48 closed 2026-09-17. Its pilot work is tracked in hub issues (atrium-project
> #6, #66, #77, #79, #84; #72 and #81 closed 11-16). **Starting set of the pilot phase: v1.12.3-beta** (`0a96bce`, 2026-11-04; immutable, with `images.json`;
> atrium-project#77). **v1.9.5-beta** (2026-10-19, the runbook) is the first immutable release (atrium-project#72).
> Since: **v1.13.0-beta** (11-06, the Galaxy entry point) · **v1.14.2-beta** (11-08, atrium-project#10's fixes) · **v2.0.0-beta** (2026-11-28, `9d5f4b8`: record 2.0,
> atrium-project#84's decisions; immutable, with `images.json`); v1.14.0-beta and v1.14.1-beta were tagged,
> not released; then **v2.0.1-beta** (12-02) and **v2.0.2-beta** (12-04). `test` = `f8bf6ff`: the research split (#89)
> and its docs commit, unreleased until 2.1.0-beta; `vit` (the default branch) = `fa3d408` (#89) catches up with the
> release pull request; `master` is `1e80e7a`. `research` holds the experiments and takes the files `test` updated by
> name at each tag release. Hub workflows pinned to `0ba471d` (`v1`). Latest entry: 2026-12-18 (v2.1.1-beta prepared, for 21 December; not pushed)._
> _Per-issue detail: `digests/58.digest.md` · `plans/58.plan.md` · `plans/doc-schema-v2.plan.md` (this repository's part of atrium-project#84)._
> _Cross-repo/hub history lives in `ufal/atrium-project/agent_dev_logs/DEVLOG.md` (deduplicated out of this file)._

## 2026-06-25
- **#15 Retrain 5 best models on the new dataset (N−318 pages)** — Opened by K4TEL: retrain the five best models —
EffNet `model_1241` (CV split 1, seed 420), RegN `model_741` (split 1, seed 420), Vb-2 `model_245` (split 5, seed 424),
Vb-3 `model_342` (split 2, seed 421), Vl-3 `model_542` (split 2, seed 421) — on the licensed dataset minus the 318 removed
pages; attached `licensed_crossval_folds_CUT.csv`. Confirms the atrium-project **#21** dataset release: it becomes the
key reference once the re-finetuned models reach the same accuracy on the same (minus-318) eval data.

## 2026-06-27
- **#15** — Eval fold path committed (`b86c431`): `--eval --folds_csv` scores only the chosen fold's `test` pages from
the global EVAL dir (single-model only, not `--best` — each best model uses a different fold). Builds on the fold-CSV
**training** path already merged on `test` (`992c5df`, `split_data_from_folds` + `REVISION_BEST_FOLDS` + the v*.4 registry
, released in **v1.5.0-beta** with the paradata-template sync and `agent_dev_logs/`). Second fine-tuning round **launched**
on the cropped dataset.

## 2026-06-28
- **#15** — `f0643a0` fixes the train-finishing evaluation path.

## 2026-06-29
- **#15** — Retrain **evaluated**: vX.4 vs vX.3 prediction diff = **24 mismatches of 229 samples** (`diff_models_3-4.csv`,
down from 25) — **all ambiguous cases**. Conclusion: removing the 318 pages only affects cases the vX.3 best-5 ensemble
already disagreed on; obvious category-specific classification does not suffer. Pushing the vX.4 models to the HF hub
is possible if needed — **awaiting the call**.

## 2026-07-12
- **#15** — `55e604c` lands `tests/test_folds_split.py` (18 tests: routing, −318/absent-page drop, NA/whitespace/case,
eval subset, registry ordering, real-CSV `slow` check) + the shared `tests/test_para_licenses.py`; fixed a pandas
≥3.0 NA-preservation crash in `split_data_from_folds` (~225 blank `fold1` cells — now `pd.isna`-guarded). Released
**v1.5.1-beta** (licenses test per template, fixed automatic version reading via `_read_tool_version()`, dependency
bumps, GHA fixes). Digest+plan refreshed to the committed reality — remaining decision: the HF-hub push / canonical vX.4 release.
- **#26 Agent-skill branch for page classifier prediction** — Opened by K4TEL: package the classifier as an agent
skill on the [`honzas83/uwebasr-skill`](https://github.com/honzas83/uwebasr-skill) pattern — `SKILL.md` (frontmatter + agent guidelines) + a **stdlib-only
client** (`scripts/atrium_classify.py`) wrapping the existing FastAPI service, with a two-phase workflow (ensure-server-
up via `/info`, then classify) so the same client flips to kosarko's future LINDAT endpoint via `--base-url` / `ATRIUM_PC_URL`
only. The [`agent-skill`](https://github.com/ufal/atrium-page-classification/tree/agent-skill) branch with cleaned-up files created 08:14; digest+plan pair added (client, `SKILL.md`, `serve.sh`,
multi-agent install docs, smoke fixtures = next).

## 2026-08-02
- **#15** — HF-hub push completed and canonical vX.4 release finalized. Issue closed.
- **#26** — Completed agent-skill integration tasks including the client, `SKILL.md`, `serve.sh`,
multi-agent install docs, and smoke fixtures. Branch merged and issue closed.

## 2026-08-03 – 2026-08-04

* Hub template (`atrium_document.py` / `atrium_document.schema.json`) synced across three commits (`8a4ecce`
"clean up", `bf935ee`/`b56781e` template scripts, `2ed7ba1` formatting), then re-aligned again (`e2d0375`, `f6de640`)
— the same expanding-shared-contract pattern seen ecosystem-wide this window.
* **Real defect fixed**: `469b1d7`/`a1700ed` — `setup/requirements.txt`'s `numpy` pin had drifted past the
Python-3.12-only `2.5.x` line while every image and CI job here still runs **3.11**, exactly the break the hub's
cross-repo audit caught live on `test` on 07-30 (`project_state_3007.md`, finding N1 — `pip` failing outright with
"No matching distribution found"). Fixed here on 08-04 (five days after the hub flagged it) by floor-pinning numpy
back to `<2.5` and adding a `dependabot.yml` ignore rule so the same bump can't recur.

## 2026-08-06

* **v1.7.4-beta.** A further "LLM review+fix round by Opus" (`fe14d24`) lands several things at once:
`atrium_document_adapter.py` +121 lines, `run.py`, a new `service/document_json.py` splitting the per-page-image
(`/predict_image`) and whole-document (`/predict_document`) upload paths onto one shared derivation, and
`service/api.py`/`README.md` updated to match. **Real defect found and fixed in the same commit**:
`service/requirements.txt` had held six pytest/contract dependencies and **no ASGI server at all** since it was
last touched — the same class of defect the hub's cross-repo audit later flagged as N2 for `atrium-page-classification`
in `project_state_3007.md` (07-30), except this repo had already caught and fixed its own instance four days
earlier. Nothing had noticed because the test suite drives the app in-process via `TestClient` (no server needed)
and the hub's docker-build-smoke job only *builds* the image — `docker compose --profile api up api` would have
died at container start with "executable file not found" the first time anyone actually ran it. Fixed by rewriting
the file as a documented runtime manifest and adding `tests/test_service_runtime_deps.py`, which parses
`docker-compose.yml`/`setup_api_service.sh` for the console entrypoints they invoke and asserts each is declared in
an installed requirements file — so pruning the list again fails the fast lane, not just the deployment.
`ruff.toml` gains a full 79-line config (`550fdcd`) — pc had none before this. Two more `atrium_document.py` fix
passes (`ae61664`) and a version bump (`c86037a`); `DocumentRecord` now inherits `doc_id` from the baseline instead
of letting a later stage re-key it.

## 2026-08-18 – 2026-08-19

* Dependabot bumps `pymupdf` (service) and `ultralytics` (setup). **v1.7.5-beta** ships: GHA fixes (`a1e5ba5` —
`gpu-inference.yml`/`release.yml` timeout guards), a further Opus-reviewed round (`7439514`) hardening `codeql.yml`/
`scheduled-smoke.yml`/`security.yml` concurrency scoping (so a push can no longer cancel a cron) plus another
`atrium_document.py` alignment with a new `tests/test_document_originators.py`; `4548deb` fixes a test the previous
commit's changes broke. `857307b` cleans up `.coveragerc`/`.gitignore`.
* Confirmed live: the hub reusable-workflow references are pinned to the tagged **`@v1`** release across all seven
workflows (api-contract, codeql, docker-tool, para-drift, pre-commit, security, workflow-lint) — this repo closed
the cross-repo N8 finding (the `@test`→`@v1` repin) in the same window the other four tool repos did.

## 2026-09-03 – 2026-09-06

* Routine dependency/action bumps (`335bd02` — `softprops/action-gh-release`). `60f58bc` fixes the scheduled-smoke
GHA workflow (adding the timeout/failure-notification pattern the other four repos picked up around the same date).
No functional or categorization changes; no issue activity — the tracker has been at zero open issues since #26
closed on 08-02.

## 2026-09-07

* **State**: 0 open issues. `test` and `vit` (default) both at `60f58bc`, **v1.7.5-beta**. Since the last refresh
(08-02) all work has been infrastructure hardening driven by the hub's ongoing cross-repo LLM-review passes
("atrium-project#10" in commit messages/comments across the ecosystem) — the shared `atrium_document.py` template,
the `@v1` reusable-workflow repin, and GHA concurrency/timeout hardening — plus one real, quickly-fixed defect (the
numpy/Python-3.12 pin mismatch). Recommend this repo gain a `digests/`/`plans/` pair the next time a substantive
issue opens, matching its four siblings.

## 2026-09-25 — doc ids of dotted PDF names (atrium-alto-postprocess#31)

* The hub's `KNOWN_PIPELINE_SUFFIXES` gains `.pdf` and the other text-lines input suffixes. `doc_id_for_document()`
  (`service/document_json.py`) is `canonical_doc_id()` alone, so `CTX01.scan.pdf` is now `CTX01.scan` (it was `CTX01`
  by the first-dot fallback). Decided with K4TEL; the two tests in `tests/test_service_document_json.py` that pinned the
  old answer now pin the new one and must land together with the re-vendored `atrium_document.py`. Image names are
  unchanged (`doc_id_and_page()` strips the image extension and the page label first; no image suffix is listed).
* With the new `atrium_document.py`: `tests/test_service_document_json.py` has exactly the 9 environment failures it has
  without it (no scikit-learn/torch here), and nothing else in the suite moves. Not pushed: files delivered in chat.

## 2026-09-26 — AMČR baseline (atrium-project#67): this repository's pilot items, tracked in the hub

* **What arrived:** [atrium-project#67](https://github.com/ufal/atrium-project/issues/67) (motyc, AMČR) — no issue of
  this repository is in the baseline (#48 closed 09-17), but four of its requests land here. All are tracked in hub
  pairs; nothing is changed in code by this entry.
  * **Licences (hub #6, motyc 16:08):** `/predict_document` rasterises PDFs with PyMuPDF (`import fitz`,
    `service/api.py:120`; `PyMuPDF>=1.28.2` in `service/requirements.txt`, installed in `base`), which is AGPL-3.0 and
    not declared in `setup/para_config.txt [components]`. Recommended: swap to `pypdfium2` (render at
    `PDF_RENDER_DPI / 72`), with a regression run over the PDF samples; the fallback is to declare it.
  * **Limits (hub #53, motyc 16:03):** `MAX_PDF_PAGES = 50` (`service/api.py:58`) and `PDF_RENDER_DPI = 300` (`:64`)
    become environment settings; `/info` reports both (today it shows `max_upload_mb` and `max_pdf_pages`).
  * **Seeded record, paradata (hub #67 R1, R2):** the service already accepts a `document_json` part and writes to an
    explicit path (correct when the seed's `doc_id` differs from the file name; a regression test is planned); it has no
    `ParadataLogger`, so the plan is to add one and return the `CreateAction`.
  * **Record-only (hub #67 R3):** build `page_categories` from an existing predictions table
    (`atrium_document_adapter.py` has the logic, not the entry point).
* **Also 2026-09-26:** the `doc-schema-v1` freeze files and the re-vendored freeze test (blob `7c35fbf1`, `2e27073`).
* **Pair to remove:** `48.*` (issue closed 2026-09-17).
* Not pushed: files delivered in chat.

## 2026-09-30 — atrium-project#72 round 1: PyMuPDF → pypdfium2, the production image declared
* **PDF engine** — `service/pdf_render.py` renders with pypdfium2 (Apache-2.0/BSD-3-Clause) at `PDF_RENDER_DPI / 72`,
  under a process lock (PDFium is not thread-safe); `service/api.py` opens, counts and renders under it and classifies
  outside it; a PDF PDFium cannot open is a 422. `MAX_IMAGE_PIXELS` is checked on PDFium's own pixel size
  (`pixel_size`: it rounds up from a 32-bit page size, so a 595.2 pt page at 300 dpi is 2481 px). PyMuPDF (AGPL-3.0,
  installed and declared nowhere) left `service/requirements.txt`; pypdfium2 declared `conditional` in
  `setup/para_config.txt`.
* **Decision record** — `data_scripts/pdf_rasteriser_comparison.md`: why not PyMuPDF, pdftoppm or Ghostscript (the
  renderer's licence becomes every PDF record's), and the pixel comparison against pdftoppm (the training renderer)
  over twelve geometries, made with `data_scripts/compare_pdf_rasterisers.py` (`--canvas`, `--scan-dpi`, `--labels`).
  The label run on AMČR samples is the user's; its table is empty until then.
* **Production image** — `.github/production-image.json` (the `api` target's first-party files), checked by the hub's
  `tools/ci/image_closure.py` in workflow-lint; `docker.yml` names `api` as the production target. Revendored
  `atrium_openapi.py`, `service/atrium_service.py`, `tests/test_openapi_contract.py` (declared-rename rule).
* Tests: fake-PDFium fixtures for the contract and document tests, real-PDFium tests (size checked = size rendered,
  thread safety, closes), `tests/test_compare_pdf_rasterisers.py`. Fast suite 645 passed, 7 skipped.
* Tag: `v1.9.1-beta` (drafted here as `v1.10.0-beta`; the maintainer set the number). Pushed as `db834e6`.

## 2026-10-04 — `/predict_document` for digital-convert's `/describe` (atrium-digital-convert#2)
* **Why:** digital-convert `v1.1.0-beta`'s `POST /describe` asks this service about the pages of a born-digital PDF
  whose text layer is unusable, and sends the record it made. That record names its pages by their PDF page labels
  (`i`, `ii`, `1`, …) with the position in `pages[].page_index`; `/predict_document` keyed every page "1".."N", so on a
  labelled PDF its categories landed on the wrong rows (or on new ones).
* **Code:**
  * `pages` form field (`1,3,5-7`, 1-based physical): only those pages are rendered and classified; malformed or past
    the end → 422; `MAX_PDF_PAGES` counts the pages classified.
  * Categories go under the baseline row's own label wherever it carries `page_index`
    (`service/document_json.baseline_page_labels` / `record_page_keys`, torch-free). A position with no row whose
    number is another row's label is left out of the record. ALTO records are unchanged.
  * `page_label` in each page entry. The spec stays compatible (additive).
* **Tests:** `test_service_document_json.py` (+26, a real `digital-convert`-built baseline). Full suite 710 passed.
  The real app ran live against digital-convert's `/describe`.
* **Docs:** `service/README.md`, `.env.example` / `tool_limits.py` wording of `MAX_PDF_PAGES`, CONTRIBUTING row.
* Tag: `v1.9.2-beta` (drafted here as `v1.10.0-beta`; the maintainer set the number). Pushed as `41c84ca`.
* 2026-10-04, evening: the CONTRIBUTING row now also lists the shared modules re-vendored since `v1.9.1-beta`
  (`f3e8f34`, `0e6af27`, `9bf252b`: the AMČR seed profile, `source.sha512` and `run_uuid` in the record schema,
  `run_uuid`/`run_agent` in CLI paradata, RO-Crate 1.2, the program successors; `41c84ca`: `SCORING_FIELDS`).

## 2026-10-05 (evening) — The `v1.9.2-beta` tag smoke; tag line corrected
* **Red tag run:** the `v1.9.2-beta` Docker run (37269822039) failed "Run container on a NON-DEFAULT port
  (issue #58)". The cause was not the port. Each probe container downloaded the five models again, and the
  `PORT=9000` container was still loading the fifth when the HEALTHCHECK budget ran out. The images were promoted
  anyway, because the smoke job does not gate publishing.
* **Fix, in the hub:** `4cbf900` (in `v1`) shares one named volume at `HF_HOME` across a job's probe containers and
  names the warm-up in the error. This repository's first run on it (37298437914) is green.
* **Still open here:** `paradata` is not returned yet. `/predict_image` returns `null` and `/predict_document`
  omits it (atrium-project#71).
* **DEVLOG:** the 2026-09-30 entry's tag draft now says what shipped: `v1.9.1-beta`, pushed as `db834e6`.

  Files delivered in chat.

## 2026-10-07 — `paradata` from both routes (atrium-project#71 R2)
* **Why:** the one service without a `CreateAction` (#71, plan C.1): `/predict_image` returned `null`,
  `/predict_document` omitted it.
* **`service/api.py`:** one `ParadataLogger(program="page-classification", paradata_dir=None)` per call
  (`_open_run`); `_action()` builds `atrium_rocrate.create_action()` as digital-convert does: `object` is the upload
  (and `#record` when one was sent), `result` the blocks the call stamped and `predictions.json`.
  `/predict_document` logs `pypdfium2`. The two field descriptions say what is returned.
* **The record:** `service/document_json.build_document_record()` passes the run to
  `atrium_document_adapter.write_document_record()`, which now stamps `run_uuid`; for a run that writes no paradata
  file, `paradata_ref` is the run_uuid, as in the other services.
* **Tests:** `tests/test_api_contract.py` requires a valid action (`action_problems()`) on both routes; a new test
  checks `@id` = the stamps' run_uuid and the `object`/`result` entries. `tests/test_service_document_json.py`: the
  response key set includes `paradata`.
* **Spec:** `service/openapi.json` regenerated (two descriptions); `atrium_openapi.py check`: current; `compare`
  against the committed spec: compatible.
* **Docs:** `service/README.md` (*Provenance*), the CONTRIBUTING row.
* **Checks:** `-m "not slow"`: 733 passed, 7 skipped, 2 xfailed; ruff clean.
* Tag draft: `v1.9.3-beta`. **Not pushed: files delivered in chat.**

## 2026-10-07 (later) — The release bundle ships `atrium_rocrate.py`
* **Why:** the `v1.9.3-beta` tag run
  ([37624299589](https://github.com/ufal/atrium-page-classification/actions/runs/37624299589)) stopped at "Verify
  bundle is self-contained". `service/api.py` imports `atrium_rocrate` since the CreateAction change, and the `cp`
  list in `.github/workflows/release.yml` did not ship it. No release was published.
* **Fix:** `atrium_rocrate.py` joins the `cp` list; `atrium_vocab.py`, which it imports, was already there.
* **Checked locally** on `test` (`c8be0eb`) with the fix: the bundle check passes (23 modules), and so do the steps
  after it: the version guard for `v1.9.3-beta`, the spec check, the stamp, and the compare against `v1.9.2-beta`
  (compatible; oasdiff runs in CI only).
* **Missed this morning:** the CreateAction change was checked with the test suite and the spec check, but not with
  the bundle check, which only runs on a tag.
* Tag: `v1.9.3-beta`, to be re-cut on the commit carrying this fix. **Not pushed: files delivered in chat.**

## 2026-10-07 (evening) — A truncated image is refused for the life of the process
* **Found in the atrium-project#53 audit (09-27), checked today:** `utils.py` set `ImageFile.LOAD_TRUNCATED_IMAGES =
  True` and `Image.MAX_IMAGE_PIXELS = 4221790634` at import. The service imports `utils` lazily, in
  `doc_id_for_image()` on the first `/predict_image`, so the first request of a process refused a truncated upload (422
  from `_decode_image`) and every later one classified its grey fill. `service/api.py` had already worked around the
  pixel half of the same history (`Image.MAX_IMAGE_PIXELS = None`, its own `MAX_IMAGE_PIXELS` check); the truncated
  half had no such guard.
* **Fix:** the two assignments left the import. `utils.tolerate_scan_quirks()` sets them, and the batch tools call it:
  `run.py` after its `utils` import, `parallel_best.py` in both of its engines. The CLI decodes truncated scans as
  before; the service no longer changes Pillow when it imports `utils`.
* **`tests/test_pillow_switches.py` (5):** each case in a fresh interpreter, since the switches are process-wide:
  importing `utils` and `doc_id_for_image()` leave them alone; a truncated JPEG is still refused after `utils` has been
  imported; `tolerate_scan_quirks()` decodes it and sets both switches; `run.py` and `parallel_best.py` make the call.
  All five fail on `test` (`5bc982c`) and pass now. No torch needed.
* **Docs:** `service/README.md`: the published image is `ghcr.io/ufal/atrium-page-classification-api:<version>`, not
  `…:<version>-api`; the dataset handle is `1-6184`, as in the README (hub #21).
* **Checks:** full suite 750 tests, 0 failures, 12 skipped; ruff clean.
* Not released: the fix rides the next page-classification tag (the maintainer's).
* **Dev logs:** the pair of #48 belongs to a closed issue and can be deleted.

  Files delivered in chat.

## 2026-10-09 — Shared modules re-vendored (atrium-project#73, atrium-nlp-enrich#41)
* `atrium_document.py`, `atrium_document.schema.json`, `service/atrium_service.py`,
  `tests/test_document_originators.py` and `tests/test_schema_freeze.py` re-vendored from the hub: the record's
  `keywords` and `quality_summary` blocks (owned by keyword-extract and ocr-postprocess; this repository writes
  neither) and the reason `upstream_unavailable`. `service/openapi.json` regenerated (the hoisted record schema, the
  reason list). No behaviour change, no release.
* **Checks:** 751 passed, 10 skipped, 2 xfailed; ruff check and format clean; spec current; image closure OK.

  Files delivered in chat.

## 2026-10-13 — Shared modules re-vendored (atrium-project#51, atrium-nlp-enrich#41)
* `atrium_rocrate.py`, `atrium_vocab.py`, `atrium_document.schema.json`, `service/atrium_service.py`,
  `tests/test_atrium_rocrate.py` and `tests/test_schema_freeze.py` re-vendored from the hub:
  * the crate names AMČR/TEATER concepts by their source URIs, from `teater_category_ids`, and no longer mints
    `w3id.org/atrium/theme/<label>`;
  * the schema declares `enrichment.items[].teater_category_ids`;
  * the registry's theme maps follow keyword-extract's taxonomy;
  * the shared 502 text says when to retry.
* `service/openapi.json` regenerated (the record schema and its sha, the 502 description). No behaviour change, no
  release.
* **Checks:** the API-contract and vendored shared tests, 223 passed; spec current.

  Files delivered in chat.

## 2026-10-15 — The Hub loader puts its model on the device (atrium-digital-convert#5)
* **Why:** in digital-convert#5's run of 2026-10-14 (job 7100515, stage 61), `classifier.load_from_hub` left the
  three ViT models (v2.4, v3.4, v5.4) on the CPU on a GPU node. Every inference failed: "Input type
  (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) should be the same". The `all` ensemble answered
  with the two models left, and nothing in its answer said so. 21 of the 533 routes there differ from the run with
  all five models.
* **`f6c1aeb` (14 October):**
  * `classifier.py`: `load_from_hub` moves the model to `self.device`, as every other load does;
  * `service/inference.py`: a failing model is logged once, not once per page (a 529-page document had logged
    1,599 identical errors). An ensemble answer from fewer models logs "N of M models answered; failing: …" at
    WARNING the first time.
  * Tests: `tests/test_classifier.py`
    `test_a_model_loaded_from_the_hub_is_moved_to_the_classifier_s_device` and `tests/test_inference.py`
    `test_a_failing_model_is_reported_once_and_the_others_still_answer`.
* **CI:** green on `f6c1aeb`.
* **Not released.** It ships with this repository's next tag. Turn immutable releases on before that tag
  (atrium-project#72). digital-convert#5's clean re-run (C2) checks it: no model failure in the log, and the 533
  flagged pages routed alike in its stages 61 and 62.
* **Dev logs:** this entry and the header (the `test` head, the latest tag, where the pilot work is tracked).

  The code was delivered in chat on 2026-10-14 with digital-convert#5's R2; this entry is written after the push.

## 2026-10-18 — v1.9.4-beta prepared: the loader fix, the Pillow switches, the shared modules
* **Release row and files** (the tag waits for immutable releases, atrium-project#72): `setup/para_config.txt`,
  `CITATION.cff`, the spec (`--prepare tests.openapi_contract_data:prepare`; compare: compatible). The row covers
  the five commits since `v1.9.3-beta`:
  * `f6c1aeb`: Hub-loaded models on the classifier's device; a failing model logged once; a reduced ensemble said
    once (atrium-digital-convert#5);
  * `cc07344`: `utils.py` no longer sets Pillow's globals on import, so a truncated upload stays a 422 on every
    request; the batch tools call `tolerate_scan_quirks()`;
  * `29bd955`, `4160a1a`: the shared modules of 5 and 13 October.
* **#72's label run** (D1-c): stage 30 of atrium-digital-convert's `issue5_extras_job.sh` runs
  `data_scripts/compare_pdf_rasterisers.py --labels --version all` on the 15 AMČR PDFs, in parts of 40 pages (the
  script holds every render of a PDF in memory), with PyMuPDF only in a throwaway `--target` folder. Its table
  goes into `data_scripts/pdf_rasteriser_comparison.md` from the archive.
* **Checks:** 757 passed, 10 skipped, 2 xfailed (without torch); ruff clean; `check_version` OK
  (`--para-config setup/para_config.txt`).

  Files delivered in chat.

## 2026-10-19 — #72's label run: the renderer changes 5 of 2,514 AMČR page labels
* **The run** (atrium-digital-convert's extras job 7147054, RTX A4000, `v1.9.4-beta` at `d0fac40`): the 15
  born-digital AMČR reports of atrium-digital-convert#5, 2,514 pages in parts of 40, every published model
  (`--version all`), the service's pypdfium2 render against PyMuPDF. pdftoppm was not on the node.
* **Result:** top-1 labels agree on 2,509 pages (99.8 %); the five that differ move between neighbouring classes
  (`TEXT_P`/`TEXT`, `LINE_P`/`DRAW`, `LINE_P`/`TEXT_P`, `DRAW`/`DRAW_L`). Median PSNR against PyMuPDF 28.1 dB at full
  size, 45.8 dB at the 224 px input (lowest 30.9). The table per report and the five pages are in
  `data_scripts/pdf_rasteriser_comparison.md`, whose "still to run" section this replaces. The fallback of #6
  (declare the training renderer) is not needed.
* **On the way:** the job's first two attempts stopped on the project's disk quota (job 7147053), which the
  scripts now test for before they start.
* **Releases:** immutable releases are on here since 10-19 (atrium-project#72, @stranak); `v1.9.4-beta` (10-18)
  stays mutable. Nothing in this entry needs a release.

  Files delivered in chat.

## 2026-10-19 (evening) — v1.9.5-beta: the service README as a runbook (atrium-project#77)
* **`service/README.md`** gets the five runbook sections of the hub's outline:
  - Start: the published image first, with the model cache as a volume;
  - Models and caches: the five classifiers from `ufal/vit-historical-page` by revision name into `HF_HOME`, loaded before `/ready`;
  - a "What to do" column on all six error rows;
  - Partial results;
  - Known limits.

  README.md now links it. The hub's `tools/runbook_check.py` passes.
* **Found while writing it, not fixed here:** with `version=all`, a model that cannot be loaded is left out
  and the others are averaged, but the response does not say so (only the log does). Stated in Known
  limits; reporting it in the response is an additive API change for the next code release
  (atrium-project#77).
* **Release `v1.9.5-beta`:** no code change; the first immutable release here (switched on 10-19), so the S2
  pinned set can name it. `setup/para_config.txt`, `CITATION.cff`, the spec (version only; compatible), the
  CONTRIBUTING row.

  Files delivered in chat.

## 2026-10-21 — The renderer note in README.md; two directory-run bugs found (atrium-project#66, #15)
* `README.md` (§ licences, the PDF route): the two renderers are not identical; on 2,514 pages of 15 born-digital
  AMČR reports, 2,509 kept their top-1 label and five moved to a neighbouring class. Linked to
  `data_scripts/pdf_rasteriser_comparison.md`.
* **Found while writing the Galaxy wrapper (atrium-project#66), not fixed here:**
  * a directory run drops an unreadable image in `custom_collate`, and `dataframe_results` then pairs the
    predictions with the file names by position: every later image gets its neighbour's row, and the last one is
    lost, with no error. With `--no-inner`, any non-image file in the folder does it;
  * with `-tn 1`, `infer_dataloader` returns class numbers, so `SCORE-1` holds the class number, not a score. The
    service avoids it (`internal_topn = max(topn, 2)`).
  Both need a run with torch to fix and test; this session had none. Issue text drafted for the user.
* **Found for the paper (atrium-project#15):** in `result/stats/*FOLD_*_DATASETS.txt`, 4,296 of the 5,449 pages of
  the manually checked evaluation set are in fold 1's training partition (the other folds are alike), and no stored
  table gives 99.16 %. The held-out figures are each fold's 4,823-page test partition.
* Docs only. **Checks:** none needed beyond the link check.

## 2026-10-21 (round 2) — #61 fixed: the two directory-run bugs; the document-overlap evaluation (atrium-project#15)
* **Alignment:** `ImageDataset.__getitem__` returns the image's index; inference uses `inference_collate`, which
  keeps the indices of the images that loaded (training keeps `custom_collate`: the Trainer passes every collated
  key to the model). `infer_dataloader` returns one entry per dataset item, `None` for an unreadable image.
  `utils.keep_readable` drops those before `dataframe_results` and `run.py` logs each to the paradata as skipped;
  `dataframe_results` refuses lists of different lengths. `parallel_best.py` (both paths) and
  `service/inference.py` `predict_directory` do the same; YOLO models share the scoring.
* **Top-N scores:** `classifier.topn_pairs` returns (class, probability) pairs for every N, renormalised over the
  best max(N, 2) classes, the service's rule. `-tn 1` wrote the class number to `SCORE-1`, and
  `top_n_predictions(top_n=1)` failed. README's score note says so.
* **#15:** `data_scripts/eval_by_document_overlap.py` reports top-1 accuracy for pages in training, held-out pages
  of documents seen in training, and unseen documents, from a folds CSV or a `*_DATASETS.txt`. On the stored fold 1
  split it reproduces the 4,296 of 5,449 pages in training.
* CONTRIBUTING: an Unreleased row. No version bump: the Galaxy wrapper stays on `1.9.5-beta` with its guard.
* **#61** was opened at 07:59 from the issue text drafted the day before; its milestone is CAA Proceedings, because
  the `vX.4` re-run for the papers (atrium-project#13, #15) needs the fix. Digest and plan:
  `digests/61.digest.md`, `plans/61.plan.md`.
* **The agent-skill branch** (atrium-project#77 C, archive only): re-derived with this fix; the client retries a 502
  only when it is not final and exits 1 on a usage error; `scripts/server.sh` waits for `/ready`; `service/README.md`
  is the v1.9.5 runbook, with the LINDAT frontend pointed at `test`. Skill-validate steps 1–4a and the drift check
  pass. Delivered as `atrium-page-classification-agent-skill.zip`.
* **Checks:** a py3.11 venv with torch 2.7.1 (PyPI). Full suite: 884 passed, 3 skipped, 2 xfailed; 2 failed, the
  same 2 as on unmodified `test` in this sandbox (one needs huggingface.co; one fails only after ultralytics has
  tried to install `pi-heif` offline). `ruff check` and `ruff format --check` clean.

## 2026-10-21 (round 3) — The 5,449-page set's selection bug; v1.9.6-beta prepared (atrium-project#15, #61)
* **Why 4,296 of the 5,449 "held-out" pages are training pages.** The set is
  `result/stats/unused_entries_da5_f12345.csv`, made by `result/stats/unused.sh` from the five `*_FOLD_*_DATASETS.txt`
  files as the pages no fold trained on: held out by design. The script matched only `CTX<digits>-<digits>` and
  compared the page as text, so fold 1's training pages `CTX192100040-01.png` (3,679 zero-padded) and
  `CTX193401761A-11.png` (617 ids with a letter) never met the CSV's `CTX192100040,1`. Every literal match it saw
  is in a dev or test partition, as for a run with `-t`.
* **Fixed:** `extract_doc_page` uses the rule of `utils.doc_id_and_page` (the label after the last `-` or `_`, as a
  decimal number; a name without one is page 1), and the CSV's page is compared as a number. Re-run on the stored
  splits and the old CSV, it leaves **130** of 5,450 pages, the ones in no fold's training partition. Two tests in
  `tests/test_data_scripts.py` (`TestUnusedSh`) fail on the old script and pass on the new one.
* README: a note under the accuracy table (the `vX.3` figures come from that set; the `vX.4` re-run on the LINDAT
  test sets replaces them). CONTRIBUTING's model table points to it. `eval_by_document_overlap.py` names the cause.
* **v1.9.6-beta prepared:** `setup/para_config.txt`, `CITATION.cff` and `service/openapi.json` (version only);
  `check_version.py` agrees. The GitHub notes and the CONTRIBUTING row, which replaces the Unreleased row, are
  drafted in chat. Tagging is the maintainer's.
* **Dev logs:** the #48 pair is removed (closed 2026-09-17; the hub's history page links the copy on `vit`).
* **Checks:** see the round's summary.

## 2026-10-21 (round 4) — The vX.4 re-run as one SLURM job; `-rev` builds on its own base (atrium-project#15)
* **Why:** the user re-runs the `vX.4` models on the test sets of the LINDAT record on the cluster, and the results
  replace the stored `vX.3` ones (atrium-project#15, #13).
* **Found while tracing the run:** `run.py -rev vN.M` kept the config's base (`timm/regnety_160`) unless `-b` named
  another (`if args.base != config_base_model`). The eval transforms (resize, mean/std) are built from that base and
  are not rebuilt when the weights load. So `--eval -rev v2.4` gave the 224 px ViT 384 px images with ImageNet
  statistics, and the other ViTs and EfficientNet got ImageNet statistics; `--train -rev v2.4` would have trained a
  RegNetY. **Fixed:** `run.resolve_revision_base()` takes the registry's base, exact key first
  (`model_registry.resolve_base_model`, as in the service), and the paradata records it.
* **`--eval_dir`** (default `[EVAL] FOLDER_PAGES`): the folder to evaluate, from the command line.
* **`data_scripts/stage_fold_pages.py`:** a fold's test pages out of the LINDAT category zips, into all 11
  category folders. The cluster has no folder with the CSV's names: `PNG/data/` is per document with unpadded page
  numbers, and `test_F12345` holds JPEGs. A page in no zip, or in another category's zip, stops it; a re-run
  extracts nothing it already has. A row without a PNG name is left out with a note: the published
  `licensed_crossval_folds.csv` has such rows (28 of fold1's `test` rows, job 7271549; folds 2 and 5 have some
  too), which the user's prefetch of 10-22 reported as one page missing from the zips
  (`licensed_crossval_folds_CUT.csv` has none).
* **`supplementary/scripts/eval_vX4_job.sh`:** `prefetch` on the login node (Hub revisions to `model/`, their
  commits, the folds against `licensed_crossval_folds_CUT.csv`, a dry run of the staging); then `sbatch`, offline.
  It runs each model on its fold's test pages (Top-1; Top-3 with `--raw`), the 5,449-page set, the sample pages and
  the `--best` ensemble. Each step is logged and the job goes on after a failure. The summary gives accuracy and the
  per-group Top-1 of `eval_by_document_overlap.py`.
* `supplementary/scripts/result_analysis.sh`: the `v14`–`v54` names (`v44` parsed as `v4`, fold 4).
* **v1.9.8-beta prepared:** `setup/para_config.txt`, `CITATION.cff`, `service/openapi.json` (version only), the
  CONTRIBUTING row. Tag it before the cluster run, so the paradata names the release.
* **Checks:** a py3.11 venv with torch 2.7.1 (PyPI), `HF_HUB_OFFLINE=1`. Full suite (`-m "not slow"`): 905
  passed, 2 xfailed, 1 failed; untouched `test` gives 885 passed and the same failure
  (`test_an_unreadable_image_is_422_not_500`, which fails only in the full run, after ultralytics has tried to
  install `pi-heif` offline). `ruff check` and `ruff format --check` clean; shellcheck clean; `check_version.py`
  and `atrium_openapi.py check` OK. The job ran end to end on a fixture (zips built from `small_data_samples`, a
  stand-in for `run.py`): 25 steps OK, 20 tables in the summary, the staged folds removed. The Hub lookup of the
  prefetch needs network and was not run here.

  Files delivered in chat.

## 2026-10-22 — The vX.4 results kept, the old ones explained; evaluation paradata (atrium-project#15)
* **The run** (job 7271549, `v1.9.8-beta` at `f14bc4b`; the user's push `582938c`…`f6ef687`): 25 steps OK, no
  unreadable page, no fold-test page in training. Top-1 on each model's fold test pages 94.64–95.87 %, unseen documents
  93.87–95.60 %, Top-3 99.75–99.90 %. Checked before writing:
  * TOP-1 and TOP-3 tables agree page by page; RAW agrees except one tie at 0.496/0.496;
  * Wilson intervals about ±0.6 points;
  * McNemar on the shared folds: `v1.4`/`v4.4` p = 0.86, `v3.4`/`v5.4` p = 0.76.
* **Kept and removed:**
  * kept: the fold tables, plots and RAW; the 5,449-set tables (by group only); the ensemble demo; the run records;
  * removed: the 5,449-set confusion plots, the 229-page sample evaluations (outside the training data, labels never
    checked), the prefetch paradata, and `20260723-1659_model_v43_TOP-3.csv`. That last file holds `v4.4`'s
    predictions: the same top-3 classes on all 229 pages, unlike the May `v4.3` table.
* **The old results** (preserved at `789ff04`, as motyc asked on #15), in `result/README.md`:
  * every `vX.3` figure, the README's "Best_Acc" included, is the 2025 sweep's on the 5,449-page set;
  * the sweep chose each base model's fold (the highest figure, the lowest fold on a tie), and `REVISION_BEST_FOLDS`
    matches it for all five;
  * the README's plots contradicted its text: `v4.3` 98.92 % against 99.16 %, `v1.3` 96.81 % against 98.83 %;
  * the 96.81 % run is consistent with the `-rev` base bug fixed in `v1.9.8-beta`;
  * no two models' tables are identical, so the brief's "shifted labels" guess is wrong;
  * the `a5` models had seen all but 129 of the 5,449 pages.
* **README, CONTRIBUTING:** the held-out table leads; the sweep table stays, labelled; the results section shows the
  fold matrices. The `vX.2` table had `v4.2`/`v5.2` swapped and `v3.2` 96.49 %, which no stored table gives (97.41 %).
  The four `vX.2` RAW links all pointed to `v2.2`'s file, and the paradata example link was dead.
* **`run.py`:**
  * `--eval` counts its pages and tables in the paradata (`input_files_total` was 0, "processed" was the plot
    count) and declares `lindat_dataset`, as `--train` does;
  * `result/tables` and `result/plots` are made on their own: the paradata logger makes `result/` first, so an
    evaluation into a new output folder failed on its first table.

  Test: `tests/test_run.py::test_an_evaluation_counts_its_pages_and_declares_the_dataset` (it fails on the old
  code).
* **Not fixed, noted:** `utils.confusion_plot` needs every category in the evaluated set (`classification_report`
  without `labels=`).
* **v1.9.9-beta prepared:** `setup/para_config.txt`, `CITATION.cff`, `service/openapi.json` (version only), the
  CONTRIBUTING row.
* **Checks:** a py3.11 venv with torch 2.7.1 (PyPI), `HF_HUB_OFFLINE=1`. Full suite (`-m "not slow"`): 907
  passed, 2 xfailed, 1 failed, the same `test_an_unreadable_image_is_422_not_500` as on untouched `test` in this
  sandbox. `ruff check` and `ruff format --check` clean; `check_version.py` and `atrium_openapi.py check` OK; every
  relative link in `README.md` and `result/README.md` resolves. README also: RegNetY-160's input is 384 px (its Hub
  config, `MODEL_STATIC`), not 224.

  Files delivered in chat.

## 2026-10-22 (round 4) — `models_used` in the service; a later evaluation kept apart (atrium-project#77, #15)
* **Why:** motyc on atrium-project#77 (10-21): add `models_used` to the responses, per page in `/predict_document`,
  in the next release. On #15 (10-22): the corrected evaluation with its revisions, provenance and evaluated and
  skipped counts, kept apart from the original results.
* **`models_used`:** `ModelManager.predict_detailed()` returns the predictions and the revisions that answered (the
  one asked for, or every ensemble member that answered); `predict()` wraps it, so the batch paths are unchanged.
  `ImageResponse` and `PagePredictions` declare the field; `service/openapi.json` regenerated (additive); the
  service README's examples and its Partial results; "a reduced ensemble is silent" is gone from Known limits.
* **`data_scripts/collect_evaluation.py`**, run as `eval_vX4_job.sh collect <stamp>`: for a later run, moves the files
  it wrote (its `_outputs.txt`) to `result/evaluations/<stamp>_vX4/`, keeping their paths under `result/`, and writes
  `PROVENANCE.md` (the commit, the revisions and their Hub commits, the folds CSV's SHA-256, the LINDAT record, per
  table the fold's test rows, the rows without a PNG name, the pages evaluated and not). The 10-22 run itself stays
  in `result/` as committed (entry above); the README says so. 4 tests.
* `stage_fold_pages.py` and the 10-21 entry say 28 nameless rows in fold1, not one.
* **Merged with the entry above (10-22 evening):** this round's README, CONTRIBUTING and this file were built on
  `789ff04` and, pushed whole as `d67c7b1`, replaced the versions of `c91665b`; they are merged back, the results
  documentation of `c91665b` winning wherever both changed a line.
* `atrium_vocab.py` and its two shared tests re-vendored (atrium-project#51). `scheduled-smoke.yml` reports through
  the hub's lane notifier (atrium-project#81).
* **Dev logs:** the #48 and #61 pairs are removed (closed 2026-09-17 and 2026-10-22).
* **v1.9.10-beta prepared (10-22 evening):** `v1.9.9-beta` was tagged at `c91665b` (12:12), before `models_used`
  and `collect` reached `test` (`d67c7b1`, 19:13), so the tag carries neither, while `test` and `vit` held them under
  the same version. They get their own release: `setup/para_config.txt`, `CITATION.cff`, `service/openapi.json`
  (version), the runbook's image example, a CONTRIBUTING row of their own; the `v1.9.9-beta` row is back to what
  that release holds.

## 2026-10-25 — The documentation on the skeleton, the hub's section folded back (atrium-project#79); the release gate (#81)
* **Shared modules (hub re-vendor, atrium-project#13, #6, #79):** `atrium_rocrate.py` writes David Novák's
  correct ORCID (`0000-0001-6592-6291`) as a tool creator in every crate; `atrium_document.schema.json` describes
  `provenance.license*` as calculated from the components, not the output's licence (descriptions only, no
  `POST_FREEZE_CHANGES` entry); an `atrium_vocab.py` comment names page-classification's new categories page.
  `service/openapi.json` regenerated: description-only, and the `x-atrium-record-schema` digest.
* **`CITATION.cff`:** the ORCID corrected; each author's affiliation in its ROR name (Charles University;
  Czech Academy of Sciences, Institute of Archaeology, Prague). Authors unchanged until they confirm (#13).
* **atrium-project#81:** `release.yml` gains the `image` job (the hub's `docker-tool.reusable.yml` with this
  repository's `docker.yml` inputs and `release-gate: true`), the `simulate-probe-failure` dispatch input, and
  `images.json` in the release; `docker.yml` no longer runs on tags. It takes effect at the next tag, after
  digital-convert's dispatched demonstration. No version bump.
* **atrium-project#79:** README 2,009 → 160 lines on the hub's template; the rest, and the hub's five
  `tools/page-classification/` pages, moved into `docs/` (usage, how-it-works, configuration, data-preparation,
  training, development, reference/ (categories, the one home of the definitions; models, cli, outputs,
  paradata, licences), evaluation/ (results, data, the 2025 sweep), decisions/history); map: the hub's
  `plans/79.page-classification_relocation_map.md`. `README.html` (a stale rendering, 2,211 lines) removed.
  `service/README.md`: plain headings; its examples follow the current response (`models_used`, no
  `model_version`), RegNetY at 384 px. `model_registry.py`: its notice names the categories page.
* **Left for the maintainer:** CONTRIBUTING's branch table calls `master` the stable branch, though the default
  branch is `vit`; the SWAG RegNetY base weights' licence is not declared in `setup/para_config.txt` (#6).
* **Checks:** 790 passed, 13 skipped, 2 xfailed (the docs agent's venv); 142 of the registry, vocabulary, docs
  and limits tests after the last edits; docs_check, runbook_check OK.


## 2026-10-25 (evening) — CONTRIBUTING links the two checklists; the documentation check in CI (atrium-project#79, #81)
* **CONTRIBUTING (atrium-project#79, #81):** the "Repository Documentation Management" section links the
  hub's documentation style guide and `ci_policy.md#changing-ci`, the questions a new or changed CI check
  answers, as the hub's CONTRIBUTING template does. Nothing else in the file changed.
* **The documentation check in CI (atrium-project#79 E):** Workflow Policy Lint runs the hub's
  `tools/docs_check.py` over this repository, advisory until the newcomer review, from the pin to the hub commit
  that carries it (atrium-project#72 step B). It passes today.
* **Quick start:** every endpoint, field, flag and sample file it shows exists at `v1.9.10-beta`, the release it
  names (a static check; running it needs Docker and the Hugging Face Hub or LINDAT).
* **atrium-project#81:** the release gate gets one clean dry run (`release.yml` dispatched on `test`)
  before the next tag.


## 2026-10-25 (night) — The hub's reusables by commit (atrium-project#72)
* **Hub by commit (atrium-project#72 E.4):** every hub reusable caller (8) and hub-action step (1) runs at
  `@18f06680dfb6…  # v1`; `para-drift` and `workflow-lint` read the hub at the same `hub-ref`, and the lint has
  `require-sha-pins: true`, so a caller or action left at `@v1` fails it. A hub change reaches this repository only
  through a pin move (`scripts/pin_hub_reusables.py` in the hub).
* **The documentation check (atrium-project#79 E)** comes with this hub commit: Workflow Policy Lint now runs
  `docs_check.py` over this repository, advisory.


## 2026-10-26 — `vit` named the default branch; the SWAG base licence stated (atrium-project#6)
* **CONTRIBUTING, Branches:** `vit` is the default and stable branch (releases are tagged from it; merged from `test`
  by a human), `master` the short index of the variants, as `docs/development.md` already said. The "no PRs" rule and
  the hotfix row say `vit`; the rule's unclosed bold is closed. The release table is unchanged.
* **The SWAG base:** `docs/reference/licences.md` states that `timm/regnety_160.swag_ft_in1k`, the base of `v4.3`
  and `v4.4`, is CC BY-NC 4.0 on its model card. It is not a `para_config.txt` component, so a classification run's
  calculated label stays MIT. Whether that base's licence, and the CC BY-NC 4.0 of the `vX.4` training data, carries
  over to the fine-tuned models is asked on atrium-project#6. `docs/reference/models.md` points there.
* **Checks:** `docs_check` OK.


## 2026-10-26 (round 2) — The command line reads what the service reads (atrium-project#72, `v1.10.0-beta` prepared)
* **Gaps closed:** the CLI took no PDF (it had to be split with `pdf2png.sh`) and one case-sensitive extension; `-f`
  only printed; a born-digital baseline got its categories under positions, not its page labels; `-d` with
  `--document-json-out` was ignored. New `page_inputs.py` (torch- and FastAPI-free) gives `run.py` the service's
  renderer and helpers: `-f x.pdf`, `-ff png,jpg,pdf`, `--pages`, the same doc_id and page keys; `-f` writes its
  one-row table; the flag combinations write or exit 2.
* **Service:** `application/octet-stream` uploads are recognised by their bytes; `per_model=true` returns each model's
  own top-N (`service/inference.py` keeps them beside the average). The spec gains the field.
* **Kept apart, documented and pinned:** the ensemble average, the rounding, the default model, transparency
  (open question on #72). `tests/test_cli_service_parity.py`: 12 tests, a colour-reading stand-in model on both sides.
* **Citation:** the schema reference goes back to 1.0 (2026-09-25) with the hub's authors (atrium-project#13).
* **Checks:** 802 passed, 13 skipped (torch, tensorboard, Hugging Face not reachable here); `docs_check` OK.

## 2026-10-27 — v1.10.4-beta: the release the v1.10 tags did not get; the image Galaxy can start (atrium-project#72, #66)
* **Why no release since v1.10.0:** v1.10.0 and v1.10.2 failed at the image's tests (`page_inputs.py` was not
  committed yet), v1.10.1 at the version check, v1.10.3 at "Verify bundle is self-contained" (`page_inputs.py`, which
  `run.py` imports, was not in `release.yml`'s `cp` list). The images were pushed each time; the GitHub release was
  not. The nightly smoke on `vit` (still at `1191e20`) opened #64 for the same missing module.
* **Fixed:** `page_inputs.py` in the bundle. New `tests/test_release_bundle.py` reads the packaging step's `cp`
  commands and applies the workflow's closure rule on every push (it fails on `f66ced0` with exactly the release's
  message); the same test goes to ocr-postprocess. A local replay of the two release steps passes.
* **Galaxy (atrium-project#66):** Mark's `planemo test --docker` failed with `run.py: error: unrecognized arguments:
  /bin/sh …/tool_script.sh`: the entry point forwarded every argument to `run.py`. `entrypoint.py` is now a tracked
  file (the Dockerfile wrote it with `printf`): options go to `run.py` as before, a first argument that names a
  program runs it (the official images' docker-entrypoint rule; `run.py` takes no positional argument).
  `tests/test_container_entrypoint.py`, 7 tests; a simulated `entrypoint.py /bin/sh script.sh` runs the script.
* **Staged models:** `run.py --models-dir DIR` puts `model/`, `checkpoint/` (base models) and `hf/` (processors) in
  one folder; `--hf` downloads into it, a run without `--hf` reads it with `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1` set before any Hugging Face import. A GPU profile that cannot be saved (read-only folder)
  is reported, not fatal. `.env.example` documents the two variables; `HF_HOME` leaves `CONSUMED_ELSEWHERE` (the
  scanner sees `run.py` set it). `tests/test_models_dir.py`, 7 tests (one needs torch: skipped here).
* **Docs:** usage (staging, the entry point), reference/cli (`--models-dir`); README: no decorative emoji (style
  guide; the other four tools have none), the quick start's `-f` output line and version, the PDF limit (the CLI
  renders PDFs since v1.10.0), the 2026 preprint and the Hub repository in the citation line; the service README's
  tree and credits without emoji, `model_v44`; CONTRIBUTING's table loses two empty columns (and one doubled cell).
* **Release:** v1.10.4-beta in `CITATION.cff`, `setup/para_config.txt`, the regenerated spec (version only),
  `service/README.md`'s example.
* **Checks:** 817 passed, 14 skipped (torch, tensorboard, Hugging Face), 2 xfailed; ruff and format clean;
  compileall; `check_version.py` OK; `docs_check` OK; `image_closure.py` OK.
* **For the user:** bring `test` into `vit` after the tag, so the nightly smoke passes and #64 can close.

## 2026-10-27 (round 2) — v1.10.5-beta: v1.10.4-beta stopped at one test (atrium-project#72, #66)
* **Why:** the v1.10.4-beta release (run 40588142730) failed at "image / test": in
  `tests/test_models_dir.py::test_a_staged_run_loads_the_base_and_the_model_from_the_folder`, the stand-in
  classifier had no `top_n_predictions`, which a `-f` run calls. The test needs torch, so it was skipped in this
  session's checks and ran only in CI (944 passed, 1 failed there). The images of v1.10.4-beta were not pushed.
* **Fixed:** the stand-in answers `top_n_predictions`. The suite now also ran with torch 2.7.1 and transformers
  4.57.6 (CPU wheels from PyPI, Python 3.11 as in CI): 945 passed, 2 xfailed, 5 slow deselected — the CI lane.
* **Release:** v1.10.5-beta in `CITATION.cff`, `setup/para_config.txt`, the spec (version only), the two READMEs'
  examples and `docs/usage.md` (the entry point's dispatch ships with this release's images).

---
_Timeline index refreshed 2026-09-26 (AMČR baseline entry and header); earlier 2026-09-07 against live `test`/`vit` HEAD, the `CONTRIBUTING.md` changelog table, open-issue
state via the GitHub API (zero open), and the confirmed `@v1` reusable-workflow pin. Nothing removed from the issues
themselves (per hub #29); this file is a derived reading aid in `agent_dev_logs/`._

## 2026-10-28 — Documentation review: no decorative emoji, one table re-aligned (atrium-project#79)

* The emoji callouts of `docs/usage.md`, `docs/how-it-works.md`, `docs/training.md`, `docs/data-preparation.md` and
  three evaluation pages become GitHub alerts (WARNING, TIP, NOTE) with the same text; the category list in
  CONTRIBUTING loses its emoji; `service/README.md` takes the runbook template's `> **Note:**` for the `HOST`
  warning, and its drain-budget paragraph loses the emoji.
* `docs/reference/cli.md`: the `--models-dir` row of v1.10.5-beta was wider than its table; shortened to fit.
* No release (documentation only); it rides the next tag. `docs_check.py` and `runbook_check.py` OK.

## 2026-10-28 (round 3) — v1.11.0-beta: the service averages and flattens as the command line does (atrium-project#72)

* **Decided on #72 (K4TEL, 10-28):** the two differences kept apart since the alignment are aligned on the command
  line's side.
* **The ensemble:** `service/inference.py` asks each member for the request's `topn` (renormalised over its N best,
  `classifier.topn_pairs`) instead of all eleven, and `ensemble.average_prediction_dicts` sums and divides by the members
  that answered: the same as `ensemble.average_rdfs` for `--best`. `per_model` now shows each member's own top-N as
  `--save-intermediates` writes it. `predict_directory`'s ensemble does the same.
* **Transparency:** `page_inputs.flatten_on_white` is the one place an image becomes RGB with its transparency on white;
  `classifier.preprocess_image`, the directory dataset and the service's `_decode_image` call it.
  `.github/production-image.json` lists `page_inputs.py` (the service reaches it now).
* **Tests:** `test_cli_service_parity.py` replaces the pinned difference with three checks (white on both sides; the
  two averages agree on three members; the service asks each member for its top-N). Two of them fail on v1.10.5-beta.
* **Docs:** `how-it-works.md` ("One model or five"), `usage.md` ("The command line and the service"), the service
  runbook's ensemble example.
* **Checks:** 948 passed, 3 skipped, 2 xfailed with torch; 1 failure needs huggingface.co, unreachable here
  (`test_classifier.py::test_image_classifier_instantiation`). The spec is current (version only); image closure,
  `check_version.py --tag v1.11.0-beta`, `docs_check.py`, ruff OK.

## 2026-10-29 — v1.12.0-beta: one average, one confidence (atrium-project#72, #77)

* **How it was checked:** a scratch harness (not committed) ran `run.main` and `/predict_image` /
  `/predict_document` with the real `ImageClassifier` code (`flatten_on_white`, the eval transform, `ImageDataset`,
  `inference_collate`, softmax, `topn_pairs`) and a deterministic network in place of the weights, seeded by the
  revision so the five members differ: PNG, JPEG, TIFF, a transparent PNG, a truncated JPEG, a three-page PDF; one
  model and the ensemble; top 1, 3, 11; the PDF whole and as `2-3`, `3`, `1,3`, `4`. 50 cases. Before: 43 differed
  (the record's confidence: 0.989 against 0.98869…; the ensemble's scores, from member scores rounded to 3 decimals,
  e.g. 0.3638 against 0.364; a top-11 of 8–10 categories against 11). After: only the truncated JPEG, which the
  batch decodes and the service refuses (documented).
* **CLI:** `parallel_best` uses `ensemble.average_rdfs` on unrounded member scores (`utils.dataframe_results(...,
  decimals=None)`), and `_rounded` rounds the AVG and per-model tables on writing; its copies of `average_rdfs` and
  `average_prediction_dicts` are gone. A member that cannot load or run is left out with a warning and a paradata
  skip, and the run says which answered; every member failing is an error. `--pages` past the last page:
  `parser.error`, exit 2, as the service's 422. `--raw` with `-f` on one image writes the RAW table; RAW tables are
  ordered by FILE and PAGE, as the TOP ones.
* **Both:** `atrium_document_adapter` writes `category_confidence` to 3 decimals.
* **Service:** `service/api_client.py` defaults to `all` and `--top 3`, routes by content (`%PDF-`), and passes
  `--pages`, `--per-model`, `--document-json`, `--document-json-out`. The unused `PageImageDataset` and
  `ModelManager.predict_directory` (with its test) are removed.
* **Tests:** `tests/test_cli_service_parity.py` pins the confidence, `--raw` with one image, `--pages` past the end,
  and the `--best` engine on stand-in members (the service's average, rounded; a failing member left out).
* **Docs:** `docs/usage.md`'s parity section is one table (the kept differences: the tables' rounding, the default
  model and `main`, `derived_from.classification`, `--strict-document-json`, truncated and very large scans, an
  unreadable page, the limits); README; how-it-works (the PDF renderer on both sides, the average, rounding);
  licences.md (pypdfium2 on both sides); the docstrings of `ensemble.py`.
* **Release:** v1.12.0-beta in `CITATION.cff` (2026-10-29), `setup/para_config.txt`, the regenerated spec, the
  examples; CONTRIBUTING row.

## 2026-10-29 (evening) — v1.12.1-beta: a record that cannot be added to is refused (atrium-project#72)

* **Shared modules** (re-vendored from the hub with `scripts/revendor_shared.sh`): `atrium_document.py` raises
  `InvalidRecordError` when a list block the merge adds rows to is not a list of objects, before anything is written,
  and `service/atrium_service.py` answers it with 422 `invalid_record`. Here that is `pages`: a baseline whose `pages`
  is a string or an object was a 500 from the service and a traceback from the CLI. The spec's registry text names the
  case, and the `invalid_record` row of `service/README.md` names `pages`.
* **README:** the style-guide link on `main`, as in the other five.
* **CI:** the hub's workflows are pinned to the commit that carries the modules (the maintainer's pin move; the Trivy
  database retry of `b07090f` is already in).
* **Release:** v1.12.1-beta in `CITATION.cff`, `setup/para_config.txt`, the spec's version; CONTRIBUTING row; the
  version examples of the README and the service README.
* **Checks:** 859 passed, 12 skipped, 2 xfailed (without torch; the torch tests skip); pre-commit clean.

## 2026-11-02 — The fine-tuned models declared CC BY-NC 4.0 (atrium-project#6)

* **`setup/para_config.txt`:** `vit_models = CC BY-NC 4.0` (was MIT). motyc, 10-29: "MIT is software licence, not a
  model/data licence … it needs to stay CC BY-NC 4.0". Every generation is trained on the CC BY-NC 4.0 LINDAT
  dataset, and `v4.3`/`v4.4` (so the default ensemble) also on Meta's SWAG weights. The code stays MIT.
* **Test:** `tests/test_para_config.py::test_the_fine_tuned_models_are_cc_by_nc`.
* **Docs:** README, `docs/reference/licences.md` (the SWAG paragraph records the answer; "The label the paradata
  computes" becomes "What the list does not say"), `docs/reference/models.md`, `docs/reference/paradata.md`.
* **Checks:** 823 passed, 16 skipped, 2 xfailed (baseline 822: the new test).

## 2026-11-02 — atrium-project#79 phase F, tool round: the docs for each kind of reader

Documentation only; no code, test or configuration change.
* **F3:** `docs/development.md` § Working records is the one Markdown pointer into `agent_dev_logs/`; other pages cite
  the issue. CONTRIBUTING's documentation table follows the hub template.
* **F4:** the opening is 74 words; "Start here" and the version clauses are gone; the CLI/service parity paragraph moved to `docs/usage.md`; "What you need" before the quick start.
* **F5:** the runbook follows the template's order, with "At a glance" under Start and "Shutdown behaviour"; tracker
  shorthand and version history are out of its running text. Its eleven legacy sections are relocated (Endpoints, Start, `docs/usage.md`, `docs/development.md`, the reference pages, Tests, a README link). It now says what the code does at start-up: no endpoint answers, `/health` included, until the five models are loaded.
* **F6/F7:** task headings and a task list on `docs/usage.md`; "In short" on `evaluation/{data,results,sweep-2025}` and `decisions/history`; sentence passes (`sweep-2025` 22.9 → 16.8).
* **Map:** the hub's `agent_dev_logs/plans/79.F-relocation_map.md` § atrium-page-classification (every moved block, corrected facts,
  renamed anchors).
* **Checks:** `docs_check` and `runbook_check` pass; 823 passed, 16 skipped, 2 xfailed, as at the head.

## 2026-11-03 — What the green CI runs on the 11-02 `test` head hid (atrium-project, CI audit)

* **An AMČR seed is checked against the seed profile:** `atrium_document_adapter.py` validates the inherited
  baseline with the shared `validate_baseline()`, as the other five tools do. The full schema refuses every seed (no
  `provenance`), so each pilot run warned that its baseline was invalid and demoted its own output check to a
  warning (hub E2E, 11-01). Three new tests in `tests/test_atrium_document_adapter.py`; two of them fail on the old adapter.
* **`/health` answers while the models load:**
  * the lifespan starts the warm-up in a daemon thread and serves at once: `/health` 200, `/ready` 503 `starting`,
    and the two `/predict_*` endpoints 503 "The models are still loading" until it ends;
  * a daemon thread, not `asyncio.to_thread`: SIGTERM during the download then exits at once;
  * before, a slow first download kept `/health` unanswered past the smoke probe's budget (11-02);
  * new `tests/test_service_warmup.py`, whose SIGTERM test fails on the old lifespan;
  * the runbook, README and usage sentences written on 11-02 now say this.
* **`model_registry.py`:** the `v3.3`, `v4.3` and `v5.3` keys precede their generic prefixes, so `v4.3.1` resolves to
  RegNetY, not EfficientNetV2-L; the two strict xfails that recorded it are gone.
* **uvicorn gets the configured log level** (`service/api.py`); it logged INFO under `LOG_LEVEL=WARNING`.
* **Hygiene:**
  * every pandas `inplace=` in `run.py`, `ensemble.py`, `parallel_best.py`, `supplementary/scripts/averaging.py` and
    `tests/test_averaging.py` became a rebinding;
  * `use_fast=False` on the image processors (the slow processor transformers already picked, without its warning);
  * `httpx2` instead of `httpx` in `setup/requirements-test.txt`;
  * `.coveragerc` `fail_under` 38 → 65;
  * pre-commit `ruff-check`; the weekly scan targets `-api`.
* **Not changed:** `hf-cache-key` stays `v4.3`: it tracks the Dockerfile's default `-rev`.
* **Checks:**
  * without torch: 830 passed, 16 skipped (823, 16 and 2 xfailed at the head);
  * with torch: 921 passed, 2 skipped, coverage 71.7 %;
  * a real start with `LOG_LEVEL=WARNING`: `/health` 200 at 11 s, `/ready` 503 during the warm-up, exit 1.25 s after
    SIGTERM, no INFO line.

## 2026-11-03 — v1.12.2-beta

* **Version:** v1.12.1-beta → v1.12.2-beta in `setup/para_config.txt`, `CITATION.cff`, `service/openapi.json`, the version examples in README, `docs/usage.md` and `service/README.md`. `CITATION.cff` `date-released` 2026-11-03.
* **CONTRIBUTING.md:** the release row. It covers the 11-02 licence wording (atrium-project#6), the documentation
  round (#79) and the 11-03 CI fixes, with the hub's workflows pinned to `6a10787` (the pin sweep, committed
  before this one).
* **The 11-03 CI logs:** the transformers warning "Using a slow image processor as `use_fast` is unset" is gone.
  The notice "Fast image processor class … is available … Using slow image processor class" stays: transformers
  logs it for checkpoints whose processor config names no class, whether `use_fast` is unset or `False`.

## 2026-11-03 (evening) — The torch download retries; the hub pin moves again

* **`Dockerfile`:** the pip install that fetches torch from download.pytorch.org gets up to three attempts, 20 s
  apart. The base stage's `ENV` sets `PIP_DEFAULT_TIMEOUT=60`, so a stall may last 60 s instead of pip's 15.
  On 11-03 keyword-extract's `llm` build failed on "Read timed out" at 25.7 of 196.2 MB of the CPU torch wheel.
  `PIP_RESUME_RETRIES` would not help here: the `python:3.11` images ship a pip that predates it.
* **Hub pin:** the callers move to the hub commit that turns the build cache off on tags (a tag run cannot read
  the `test` caches) and lists each CRITICAL and HIGH finding in the scan summary.

## 2026-11-04 — The week's issue activity read in (#58, #64, atrium-project#66)

* **#58:** the export now has the body's UPD of 10-29 16:58 and the first comment (K4TEL, 10-29 17:51), which posted
  the digest's notes and asks who could annotate 100–200 pages. Digest and plan refreshed: track 1 can start; track
  2's gold set waits for annotators.
* **#64 (bot):** the scheduled-smoke run of 10-27 (40443152586) could not collect tests at `1191e20`: `tests/test_run.py`
  imports `run.py`, which failed on `ModuleNotFoundError: No module named 'page_inputs'`. The lane has been green on
  every run since 10-28 (the latest 41765334565, 11-04). Next round: close #64, citing those runs.
* **The CSV's `CATEGORY` column (atrium-project#66):** Mark Greenwood's `planemo test` expected
  `FILE,PAGE,CLASS-1,SCORE-1`; at `-tn 1` the CSV also has `CATEGORY`, a copy of `CLASS-1` (`utils.py:176`). Only
  `docs/reference/outputs.md:23` says so. `README.md:16` and `docs/how-it-works.md:187` list
  `FILE, PAGE, CLASS-1…N, SCORE-1…N`. Next round: both summaries mention the column and link the reference, in the
  next patch release (after the atrium-project#77 candidate decision).
* Not pushed: files delivered in chat.

## 2026-11-04 — v1.12.3-beta prepared: no licence asserted on a crate (atrium-project#6)

* **Shared modules (atrium-project#6, step 1 of the rights proposal; re-vendored from the hub, byte-identical):**
  * `atrium_rocrate.py`: a document or run crate's root `license` names `#no-licence-asserted`, a contextual
    entity that asserts nothing (the rights depend on the source and on AMČR's permission). The calculated
    licence is no longer exported as the crate's. A fragment carries no licence entity; `--wrap` gives its stub
    root `#no-licence-asserted`.
  * `atrium_document.py` and the schema: a record marks its calculated `provenance.license` with
    `provenance.license_basis: "calculated"` (declared, optional, `calculated` only; registered in
    `tests/test_schema_freeze.py`). `service/openapi.json` carries the new record schema.
  * `para_licenses.py`: the notes list the components and say that no output licence is asserted; the
    "Effective output license is X, the most restrictive among N" sentence is gone.
  * Tests: `tests/test_atrium_rocrate.py`, `tests/test_document_originators.py`, `tests/test_schema_freeze.py`.
* **The CSV's `CATEGORY` column (atrium-project#66):** `README.md` and `docs/how-it-works.md` name the
  `CATEGORY` column a `-tn 1` CSV carries (`utils.py:176`, tested in `tests/test_utils.py`), with a link to
  `docs/reference/outputs.md`. Mark Greenwood's `planemo test` had expected the header without it.
* **Version v1.12.3-beta** (prepared, not tagged): `setup/para_config.txt`, `CITATION.cff` (`date-released` 2026-11-04), `service/openapi.json`, the version examples in `README.md`, `service/README.md`, `docs/usage.md`; the `CONTRIBUTING.md` row.
* **Yours:** push the hub first and move `v1` to it; then, in this repository, run
  `python3 scripts/pin_hub_reusables.py --sha <that commit>` from the hub so the pins and these copies land in one
  commit (para-drift compares them with the hub at the pin); then tag.
* **Checks:** the suite on Python 3.11 with `requirements-test.txt` (the release lane, no torch): 838 passed, 17 skipped; `tests/test_openapi_contract.py` 12 of 12 against the app; `check_version.py --tag` agrees; the shared selftests pass; ruff clean.

## 2026-11-04 (afternoon) — The pilot release out; records and comments aligned

* **Released:** v1.12.3-beta (10:13Z), the pilot release (atrium-project#77). #64 closed 11:22 (the lane is green every day since 10-28).
* **Hub pin:** the workflows move from `14110d7` to `51aad6c` (`v1`), which adds the 30 s pause before the Trivy scan's retry and the CVE gate's blocking retry (atrium-project#81). No release; the next one carries it. `workflow_lint --require-sha-pins` OK; shared files in parity.
* **#6 wording:** `data_scripts/pdf_rasteriser_comparison.md` calls the most-restrictive value a calculated label, not the result's licence.
* **Records:** the #58 export takes the first comment (10-29 17:51), which the 11-04 push left out; the header names the pilot release.

## 2026-11-05 — #58: decision models planned across four repositories

* **#58 export:** K4TEL's comment of 11-05 20:09 added. The order is Clef 27B, then Clef-Flash 9B, then Strands
  Decider 2B; the comment also links the Superteams guide.
* **Read:**
  * the three model cards: Clef, Clef-Flash, and Strands Decider `v1-2610`;
  * oMLX PR 4315;
  * the guide (the user's upload; its site is not reachable from here).
* **Found:**
  * **One API for all three:** `POST /v1/systemone` (Jev/SystemOne). It is not OpenAI chat completions.
  * **Clef:** run on 1×H200 with torch 2.11 / transformers 5.10.2; input capped at 16,384 tokens by default.
  * **Strands** reads text; its image support is experimental.
* **Decided with the user:**
  * this repository owns the shared `decision_client.py`, and ocr-postprocess, digital-convert and keyword-extract
    pin copies;
  * digital-convert's type set is a new document-type list, from AMČR's heslář `dokument_typ`.
* **Plan and digest refreshed** (`plans/58.plan.md`, `digests/58.digest.md`):
  * Phase 0: the client and the servers;
  * B1, the 11 labels standalone;
  * B2, a cascade behind the CNN, below τ, choosing among the CNN's top 3;
  * B3, four yes/no routes whose gold derives from the 11 labels.
  * Track 2 is unchanged.
* **Sibling plans:** ocr-postprocess, digital-convert and (the same evening) keyword-extract, each at
  `agent_dev_logs/plans/decision_models.plan.md`. keyword-extract's descends the vocabulary for its #2.
* **Prepared:** comments for #58 and keyword-extract#2, delivered in chat.
* **Yours:**
  1. post the comment;
  2. AMČR's answer on the `dokument_typ` list;
  3. the annotator question (10-29).
* Not pushed: files delivered in chat.

## 2026-11-06 — The shared container entry point vendored, not adopted (atrium-project#66)

* The hub-canonical `container_entrypoint.py` and `tests/test_container_entrypoint_shared.py` are vendored here like
  every shared file (para-drift needs them once the pins move), and `ruff.toml` excludes them from formatting (the
  stated count is 26). The batch image keeps its own `entrypoint.py` (it also reports the GPU) until its next release;
  no version change.
* **Yours:** commit them with the pin sweep to the hub commit that adds them.

## 2026-11-06 (evening) — #58: the shared client and the experiment CLI, written (atrium-project#83)

* **Read:**
  * the push of 16:49 (`f6fc3a9`: the refreshed #58 pair);
  * #58 renamed and made a sub-issue of atrium-project#83, beside ocr-postprocess#10, digital-convert#8 and
    keyword-extract#3;
  * the Clef model card and its `joint_schema_model.py`: answers keyed by id, `noul` as `{"type": "noul", "noul": p}`,
    probabilities rounded to 4 decimals.
* **Written (not pushed):**
  * `decision_client.py`: builders, validation, the six statuses, lanes, metrics, `FakeSystemOne`, `--selftest` and
    `--probe` (which image form the server reads; the report never names the host). Standard library only.
  * `decide_pages.py`:
    * B1;
    * B2, behind a `run.py --raw` table: below τ, among the CNN's top 3;
    * B3, the four routes.

    It writes `DECIDE_RAW` tables with a summary and paradata, and takes `--resume`. It needs no torch and no
    `requirements_decide.txt`.
  * `decisions/page_category.v1.json` and `decisions/page_routes.v1.json` (`--write-question-sets`).
  * `supplementary/scripts/decide_server_job.sh`: SGLang or `strands-decider serve` on a node, the probe, then the run.
    A template, not run.
  * `setup/para_config.txt`: `decision_model` (Apache-2.0, conditional). `tests/env_contract_data.py`: `DECISION_*`
    under `NOT_PUBLISHED`.
* **Checked:**
  * `tests/test_decision_client.py` (56) and `tests/test_decide_pages.py` (16), with the env, para-config and licence
    tests: 149 passed;
  * the selftest's 15 cases;
  * ruff;
  * the hub's image closure: 19 files, unchanged.

  **Not run here:** the probe of the internal endpoint.
* **Records:** the #58 export (the new title, 3 comments); `plans/58.plan.md` and `digests/58.digest.md` (Phase 0 and
  Phase B written; the siblings' numbers).
* **Yours:**
  1. push;
  2. a version and a release, which the consumers' `ADOPTED` names (not prepared);
  3. with `DECISION_MODEL_URL` set: `python3 decision_client.py --probe --model clef-oQ8e --image
     small_data_samples/PHOTO/caa_conference-01.png --image small_data_samples/TEXT_P/<a page> --out probe.json`;
  4. the comment for @david-spacil, delivered in chat.
* Not pushed: files delivered as per-repo zips.

## 2026-11-06 (late evening) — #58: v1.13.0-beta prepared, the release the consumers' pins name (atrium-project#83)

* **Read:** `test` at `39a7bea` (the client and the CLI, landed); the comment for @david-spacil on #58, posted.
* **Written (not pushed):**
  * **Version v1.13.0-beta** (prepared, not tagged): `CITATION.cff`, `setup/para_config.txt`, `service/openapi.json`,
    the version examples in `README.md`, `service/README.md` and `docs/usage.md`, and the `CONTRIBUTING.md` row.
  * **`decide_pages.py --served-on`:** where the pages went, in the paradata and the summary, never the URL. The Slurm
    template passes `cluster-job`.
  * `decision_client.py` is unchanged (`7031b3f5…`), so the consumers' pins of `39a7bea` hold.
* **Checked:**
  * `check_version.py --para-config setup/para_config.txt --tag v1.13.0-beta --require-tag`: OK;
  * `tests/test_decide_pages.py` (17) with `test_decision_client.py`: 73 passed;
  * ruff;
  * shellcheck on the template.
* **Records:** `plans/58.plan.md`, `digests/58.digest.md`.
* **Yours:**
  1. push `test`;
  2. `python3 ../atrium-project/scripts/tag_release.py v1.13.0-beta`;
  3. then push the three consumers, whose pins name this release.
* Not pushed: files delivered as per-repo zips.

## 2026-11-08 — #58: page triage (B3 v2) and page condition (B4); v1.14.0-beta prepared (atrium-project#83)

* **Asked (K4TEL, in session):** the image alone decides which processors a page goes to (HTR, table/form
  extraction, graphics extraction, each separately; a page may need all), and how damaged it is (stains, skew, faint
  ink, torn edges, yellowing, water, rotated text, and similar), with a damage score for the paper and the content.
* **Read:** `v1.13.0-beta` is tagged at `d5adc7b`, so the change is a new version.
* **Written (not pushed):**
  * **`decide_pages.py`:**
    * B3 rewritten: 7 elements, 4 computed processor tags (OCR, HTR, tables, graphics), `primary_route`;
    * B4 new: 15 defects, `orientation`, 3 scores from 0 to 4, check indices in code;
    * `--task triage` (B3 + B4, 27 questions in one request);
    * `--degradations` reads a manifest; the summary reports per-injected-defect pairs.
  * **Question sets:** `decisions/page_routes.v2.json` (v1 removed, never run) and `decisions/page_condition.v1.json`.
  * **`data_scripts/degrade_pages.py`:** controlled defects at three levels and a manifest.
  * **Version v1.14.0-beta:** `CITATION.cff`, `setup/para_config.txt`, `service/openapi.json`, the version examples,
    the `CONTRIBUTING.md` row. `decision_client.py` is unchanged.
* **Checked:**
  * the full suite: 952 passed, 14 skipped;
  * `check_version.py --para-config setup/para_config.txt`: OK;
  * the selftest;
  * ruff;
  * a contact sheet of the degradations;
  * a triage run of 242 degraded sample images against the fake server.
* **Records:** `plans/58.plan.md` (B3 rewritten, B4 and Phase S), `digests/58.digest.md`.
* **Yours:** unpack and push `test`; tag `v1.14.0-beta`; the comment for #58, delivered in chat.
* Not pushed: files delivered as per-repo archives.

## 2026-11-08 (round 2) — #58: v1.14.0-beta not released; v1.14.1-beta prepared (atrium-project#83)

* **Read:** `test` at `db01c12`, tagged `v1.14.0-beta`.
* **Release run 42466674320:**
  * tests, smoke builds and the push of the immutable image tags passed;
  * both Trivy attempts failed while installing Trivy: `github.com/aquasecurity/trivy/releases/download/…` answered
    504;
  * so the CVE gate never ran, the release tags were not promoted, and there is no GitHub release.
* **The same outage** turned API Meta-Contract red on `db01c12` (the baseline `openapi.json` is a release download).
  Reproduced from here: every `github.com/…/releases/download/…` answered 504, while the API's asset endpoint answered
  200.
* **Written (not pushed):**
  * **Version v1.14.1-beta:** `CITATION.cff`, `setup/para_config.txt`, `service/openapi.json`, the version examples.
  * **`CONTRIBUTING.md`:** a v1.14.1 row ("v1.14.0-beta, released", as keyword-extract's v1.6.4); the v1.14.0 row
    marked "Tagged, not released".
  * **`plans/58.plan.md`, `digests/58.digest.md`:** the siblings' inputs. digital-convert reads the page image by
    default, with the text layer on request and its new CLI; keyword-extract reads OCR text only.
  * No code change.
* **Checked:** the full suite; `check_version.py`; ruff.
* **Yours:** push; once GitHub's release downloads work, re-run API Meta-Contract and tag `v1.14.1-beta`.
* Not pushed: files delivered as per-repo archives.

## 2026-11-08 (round 3) — #58: review fixes; v1.14.2-beta prepared (atrium-project#83)

* **Read:** `test` at `d73f273`. `v1.14.0-beta` and `v1.14.1-beta` are tagged, neither released: GitHub's release
  downloads answered 504, so Trivy could not be installed and the CVE gate never ran. The tags are protected and stay.
* **Written (committed locally, not pushed):**
  * **`decide_pages.py`:** `--accept-at`/`--review-below` outside [0, 1] (or NaN), or `--review-below` above
    `--accept-at`, now exit 2 before any page is read or request sent; `decision_client.lane()` raised `ValueError` on
    the first answer, after a paid call. Docstrings for the nine public functions that had none.
  * **`run.py`:** an out-of-range `--topn` is `parser.error` (exit 2), not `ValueError`, as the `--pages` errors and the
    service's 422. Nothing caught the `ValueError`.
  * **Tests:** `tests/test_decide_pages.py`, the threshold refusals (checked to fail fast on the old code), thresholds
    on the bounds, and `--limit`; `tests/test_run.py`, the two `--topn` tests now expect exit 2 and the stderr message.
    `run.py` has no `--limit`; the flag tested is `decide_pages.py`'s.
  * **Docs:** `decide_pages.py` in `docs/reference/cli.md` (tasks, flags, lanes, outputs, paradata; no API counterpart),
    `degrade_pages.py` and its manifest in `docs/data-preparation.md`, a README pointer, the decision-model files in
    the `docs/development.md` file map, `decision_model` in `docs/reference/licences.md` and `paradata.md`; the `--topn`
    row says exit 2.
  * **Version v1.14.2-beta:** `CITATION.cff` (date kept), `setup/para_config.txt`, `service/openapi.json`, the version
    examples; `CONTRIBUTING.md` row for v1.14.2-beta, the v1.14.1-beta row retitled "tagged, not released".
  * `decision_client.py`, the vendored files and the workflows are unchanged.
* **Checked:** the light lane, 956 passed, 14 skipped (torch, tensorboard, uvicorn absent), 3 slow deselected;
  `check_version.py --tag v1.14.2-beta --require-tag`: OK; ruff; the hub's `docs_check.py`.
* **Yours:** re-pin the hub reusables in the same push to `test`; once its runs are green, tag `v1.14.2-beta`.

## 2026-11-09 — #58: form from images, content from text; Track 2 image-only (atrium-project#83)

* **Asked (K4TEL):** terms about a document's form and terms about its content are two groups, never mixed. This
  repository gets images only; digital-convert images only; keyword-extract and ocr-postprocess text only. The
  schemes are to suit a historical documentary archive.
* **Decided in session:** Track 2 keeps form and what is visibly depicted (Artefact, Material, Feature); no text input.
* **Written (not pushed):**
  * **`plans/58.plan.md`:** B1–B4 stated as form, from the image; B3's "content and processors" heading is now
    "elements and processors". Track 2 (Phases F–H): the linked-document block and the with/without-document runs
    removed; `capture_context` replaced by `image_type`, AMČR's picture types from digital-convert's list v3 (to be
    vendored when Track 2 is written); terms from the visual facets only; labels transcribed, with no key-value
    parsing; gold annotated from the image. The siblings' summaries; the done criteria and out of scope.
  * **`docs/reference/cli.md`:** B3's "content elements" → "page elements".
  * **`digests/58.digest.md`.**
* **No code or question set changes;** the client is unchanged, so the consumers' pins hold.
* Committed locally, not pushed; files delivered as per-repo archives.

## 2026-11-11 — The output contract: this repository's part of doc-schema-v2 (atrium-project, issue to be opened)

* **Asked (K4TEL):** align the logs with the meeting of 11-11 (ARÚP's output contract) and write this repository's
  slice of the hub's consolidated schema issue
  ([meeting digest](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/digests/project_state_1111.md),
  [hub plan](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/plans/84.plan.md)).
* **Decided in session:** plans only this round; the schema issue is not opened yet (placeholder name
  `doc-schema-v2`); page classification runs on every PDF and image, bundled with the ATR call, and without ATR when
  no page needs OCR; digital-convert's text-layer verdicts become their own marker set (`decode`), `categ` is
  ocr-postprocess's only.
* **Found:**
  * the page rows are keyed by the record's page label; `page_index` would make the label mapping
    (`page_inputs.pdf_page_keys()`, `service/document_json.record_page_keys()`) and the baseline input unnecessary;
  * `predictions.json` is named in the action's result but is not a stored output (`service/api.py:625-626`);
  * `gpu-inference.yml` has had no cron since 2026-07-29; only `scheduled-smoke.yml`'s daily cron goes with
    atrium-project#81;
  * `MAX_PDF_PAGES` already refuses rather than trims, as D13 wants.
* **Written here (not pushed):**
  * **`plans/doc-schema-v2.plan.md` (new):** the slice: its fields, seven tasks with their code locations, the
    paradata, what it depends on, the superseded statements, what is not in scope (#58's decision models, the
    TrueOpen.AI hosted pilot).
  * **`digests/58.digest.md`, `plans/58.plan.md`:** parked during the pilot phase (the meeting's §0); `/describe` not
    used in the pipeline (H11); the statements on Phase A, the next round and `/describe` marked superseded; the
    rest kept as the record.
  * **`DEVLOG.md`:** the header names v1.12.3-beta the starting set of the pilot phase, #58 parked, the latest entry
    11-11 (it said 11-08 round 3); this entry.
* **Not posted:** the question this slice depends on is the hub plan's Q1; nothing on GitHub.
* Plans only; no code changed. Files delivered as full files.

## 2026-11-12 — atrium-project#84: the `needs_atr` pages only; TrueOpen.AI

* **Asked (K4TEL):** align the logs with ARÚP's output contract of 12 November (the .docx of that day, replacing the
  meeting document of 10 November) and with David Novák's comments of 11-12 (atrium-project#84 opened, #13, #16,
  #78); `test` fetched first (all seven working branches = `test`).
  Anchor: contract digest · [hub plan of #84](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/plans/84.plan.md).
* **Decided in session:** the tool slices are named `plans/84.plan.md`; the translator keeps `amcr-fields.txt` as a
  documented example that nothing loads (no default list, D34); the hub's #84 plan carries a reply draft agreeing on
  points 1 and 2.
* **Found:** `plans/doc-schema-v2.plan.md` of 11-11 was delivered but is not on `test`. `/predict_document` already
  takes a `pages` selection; `MAX_PDF_PAGES` (50) applies to the selection (`service/api.py:337-361`). The hub's
  Galaxy test images are copies of `small_data_samples/`, whose source dataset is not recorded.
* **Written here (not pushed):**
  * **`plans/84.plan.md`** (new): the `needs_atr` pages only, beside the ATR (H3, D33); `page_index`; no
    `derived_from`; `predictions.json` out of the result; the 50-page limit for the pipeline;
  * **`plans/58.plan.md`, `digests/58.digest.md`:** 11-12 sections: still parked; TrueOpen.AI option B (Kate answers
    them); #16's Galaxy condition;
  * **`DEVLOG.md`:** the header and this entry.
* **Not posted:** nothing on GitHub; questions stay on the hub's list for the next meeting.
* Plans only; no code changed. Files delivered as full files.

## 2026-11-13 — atrium-project#84 round 2: the page rows keyed by `page_index`

* **Asked (K4TEL):** adapt the tool repositories to the hub side of doc-schema-v2, on the re-vendored shared
  modules; every new or edited file delivered, the vendored ones excepted. Decided: adapt plus the tasks that need
  no docproc answer from ARÚP; windows as `split`, prompt budgets as `sampled`, every other cut fails (D13).
* **Done (local branch, delivered as an archive):** page rows by `page_index`; paradata 3.0 (`original`, the record read, the fields written); no licence; docs and spec.
* **Checked:** the full test suite; ruff; the regenerated spec against its contract test.
* **Detail and what is deferred:** `plans/doc-schema-v2.plan.md`, "Status — round 2". Hub: [plan of #84](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/plans/84.plan.md).
* **Not posted; not pushed.**
* **Merged 11-14** as #71 (`bfebf36`).

## 2026-11-13 — atrium-project#84 round 4: the push checked

* **Asked (K4TEL):** fetch the pushed branches and the comments since 12 November, and bring the logs up to them.
* **Found:** the push of 11-13 on `doc-schema-v2` lacks the addendum's re-vendored shared files; with them the suite passes (873, offline lane).
* **Written here (not pushed):** `plans/doc-schema-v2.plan.md` (the round-1 text in place of the 11-11 one, the round-2 status, the push, atrium-digital-convert#9 point 5). This file: the round-2 entry of 11-13 and this one.
* **Detail:** `plans/doc-schema-v2.plan.md`, "Status — round 2"; hub: [plan of #84](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/plans/84.plan.md).
* **Not posted; not pushed.**
* **Merged 11-14** as #71 (`bfebf36`).

## 2026-11-14 — atrium-project#84 round 5: the PR's checks

* **Asked (K4TEL):** check the doc-schema-v2 PRs and fix their problems.
* **Found:** [atrium-page-classification#71](https://github.com/ufal/atrium-page-classification/pull/71) fails drift (the hub pin at `v1`) and api-contract (record major 1.0 → 2.0, no major version yet).
* **Written here (not pushed):** the re-vendored `atrium_rocrate.py` and `tests/test_atrium_rocrate.py` (`#no-licence-asserted` on the crate root again); `plans/doc-schema-v2.plan.md`, "Status — PR".
* **Checked:** the full suite (offline lane), 875 passed.
* **Next:** the pin commit after the hub's PR merges; the major version at the release. Hub: [plan of #84](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/plans/84.plan.md), "Status — PRs".
* **Not posted; not pushed.**
* **Merged 11-14** as #71 (`bfebf36`).

## 2026-11-14 (afternoon) — atrium-project#84 round 6: the rest of this repository's part

* **Asked (K4TEL):** complete the doc-schema-v2 update in every repository.
* **Done (local, not pushed):** `atrium_document.py`, its schema and `tests/test_document_originators.py` re-vendored: rows may carry `lines[].unit: "block"` (rule 5, written by ocr-postprocess only), and `quality_summary.lines` counts them as `block_units`. `v2.0.0-beta` as the unreleased version: `setup/para_config.txt`, `CITATION.cff`, `service/openapi.json` (re-exported) and a CONTRIBUTING.md row marked Unreleased; api-contract passes with it.
* **Checked:** the full suite, 876 (offline lane) passed; the spec export; `compare` against the latest release: compatible at v2.0.0-beta.
* **Next:** the hub's second PR for #84, then the pins; then this PR. Hub: [plan of #84](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/plans/84.plan.md), "Status — round 6".
* **Not posted; not pushed.**
* **Merged 11-14** as #71 (`bfebf36`).

## 2026-11-14 (evening) — atrium-project#84 round 8: the `api` smoke and the dependabot PRs

* **Asked (K4TEL):** fix this PR's failing check and handle the two dependabot PRs.
* **Found:** `docker-build-smoke (api)` ended with exit 139 when stopped during the model warm-up: Python's teardown met the warm-up thread (PID 1 ignores the SIGTERM uvicorn raises again, so `uvicorn.run()` returns). #69 and #70 each raise `pypdfium2` in one manifest only, which `tests/test_service_runtime_deps.py` refuses.
* **Written here (not pushed):** `service/api.py` (`_exit_now_if_warming()`), `tests/test_service_warmup.py`, the v2.0.0-beta row of CONTRIBUTING.md, `plans/doc-schema-v2.plan.md` (Status — round 8). For #70: `service/requirements.txt` with the same `pypdfium2` floor as `/setup`.
* **Checked:** the warm-up tests, with the PID-1 case failing when the exit is removed; the full suite (offline lane).
* **Not posted; not pushed.**
* **Merged 11-14** as #71 (`bfebf36`).

## 2026-11-14 (evening) — atrium-project#84 round 9: shared dependencies in one dependabot PR

* **Asked (K4TEL):** fetch `test` and its CI, and solve what remains before the report on atrium-project#84.
* **Found:** `test` (`ed9105d`) is green, with the `api` smoke passing. Dependabot reopened #69 as `pypdfium2>=5.15.2` in `/service` only: one pip entry per directory splits every bump of a dependency both manifests declare.
* **Written here (not pushed):** `.github/dependabot.yml` (one pip entry for `/setup` and `/service`, a `shared-deps` group by dependency name for Pillow and pypdfium2), `tests/test_service_runtime_deps.py` (the numpy guard reads `directories`; a new test keeps every shared dependency in that group), `plans/doc-schema-v2.plan.md` (Status — round 9).
* **Checked:** the full suite (offline lane); the new test fails without pypdfium2 in the group and with the old two-entry config.
* **Not posted; not pushed.**
* **On `test` 11-14** as `7c2e97a` (direct push, no PR).

## 2026-11-16 (night) — atrium-project#84 round 8: the meeting's follow-ups

* **Asked (K4TEL):** the follow-ups of #84 that the meeting decided and need no outside answer; per-repository archives.
* **Written here (not pushed):** `/predict_document` page entries in the record's names (`page_index`, `page`). 882 passed.
* **Detail:** `plans/doc-schema-v2.plan.md`, "Status — the meeting's follow-ups"; hub: [plan of #84](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/plans/84.plan.md), "Status — round 8 (implemented)".
* **Not posted; not pushed.**
* **Merged 11-16** as #74 (`e232052`).

## 2026-11-18 — #75: `ultralytics` raised (dependabot)

* **Merged 11-18** as #75 (`340be2d`): `setup/requirements.txt` only, one line.

## 2026-11-19 (round) — the threads since 16 November, Ronald's answers, the pilot dates

* **Asked (K4TEL):** the log round of 11-19: `test` heads, open issues' threads and the ARÚP issues they link.
* **Fetched:** `test` = `340be2d`; `master` = `1e80e7a`; the hub `a7e440b`, `v1` = `02cbd01`. No new comment on #58
  (parked with atrium-project#83).
* **Found:**
  * Ronald's ask 6 (aiscr-docs-pipeline#17, 11-17): the page categories are not sent to the ATR; motyc agreed. D33
    is resolved: the output goes only into the record.
  * `README.md:5` and `CITATION.cff:7` still say the category tells which processing the page needs next (H3, D33):
    a later docs PR (atrium-project#84). aiscr-docs-pipeline#2 still says "a category for every page": a meeting
    question.
  * `scheduled-smoke.yml` runs daily: dropped under the agreement of 11-12 (atrium-project#40).
* **Written here:** `plans/doc-schema-v2.plan.md` ("Status — 11-19"); the hub links `doc-schema-v2.*` → `84.*`;
  `Merged` lines on the entries of 11-13 to 11-16; the #75 entry; this header. No pair to remove (#58 is open).
* **Next:** the docs PR for the two sentences; the release batch (atrium-project#77).
* Logs only; no code changed. Files delivered as full files.

## 2026-11-22 — atrium-project#79: documentation and CI triggers, merged as #76

* **Merged 11-22** as #76 (`e6a5761`), squash: this repository's documentation round for atrium-project#79 and the CI
  trigger change of atrium-project#40. Its last commit re-pinned the hub reusables to `fbffe25` (`v1`, the merge of
  atrium-project#93), so Workflow Policy Lint now refuses a branch push and a schedule outside `codeql` and
  `security`.
* **Checked after the merge:** the merged pull request's `docker.yml` run (its `closed` event) passed on the new
  reusable. `docs_check.py` and `runbook_check.py` pass on `test`.
* **Not yet in effect:** GitHub reads `schedule:` and `dependabot.yml` from the default branch, `vit`, which still has
  the old workflows: `scheduled-smoke.yml` keep their schedules there, and Dependabot its version updates, until
  `test` is merged into it with the 2.0.0-beta release batch (atrium-project#77).
* **Follow-ups the PR left:** a reduced ensemble answers 200, against the pilot's failure rule; an interrupted model
  download is never repaired; the command line's paradata name page images by path; `ultralytics` installs `pi-heif`
  at run time, so the image answers 500 instead of 422 for an unreadable image.
* **Detail:** hub [plan of #79](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/plans/79.plan.md),
  "Where it stands — 2026-11-22";
  [plan of #40](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/plans/40.plan.md).
* Logs only; not pushed.

## 2026-11-24 → 2026-11-25 — v2.0.0-beta release prep (#78), the samples

* **PR #78** (`v2-beta-prep` → `test`, head `90b4c6f`): the fail-fast ensemble; a 422 for an unreadable image under
  ultralytics; `--best` paradata name their five revisions; `CITATION.cff` dated 2026-11-26; the pre-3.0 paradata
  removed.
* **Samples** (`935ea01`, runner `466aeb7`): two demonstration runs over `small_data_samples/`, one model and
  `--best`, with their tables and paradata; the earlier demo files removed (`90b4c6f`); the docs link the new tables.
* **Checked 11-25:** every table has 229 rows, one per image; 2 of 2 paradata `completed`. CI green.
* **Open (v2.0.1):** `/ready` answers 200 when a model failed to load; an interrupted download is never repaired;
  the command line's paradata name page images by path (asked on [#84](https://github.com/ufal/atrium-project/issues/84)); `--best` paradata count CSV rows
  as processed (1,146 for 229 pages); the command line goes on without a `--document-json` record it cannot find.
* Logs only; not pushed.

## 2026-11-27 — atrium-project#84: the non-A options prepared (ARÚP's answers pending)

* **R7:** `service/document_json.py` `baseline_media_type()`, `input_distribution()`; `/predict_document`'s optional `distribution`; a contradicting value is 422 `cause: distribution_mismatch` (no new registered reason code). Tests in `test_api_contract.py` and `test_service_document_json.py`.
* **1b:** `run.py` records `input_path` by name, `model_path` with `local_only`, and `pages` as the service does. The 11-25 open item (page images named by path) is prepared. `decide_pages.py` untouched (parked).
* **Checked:** 893 passed (882 at baseline); openapi regenerated.
* **Shared:** the re-vendored `atrium_paradata.py` (`name_only`, `start --config-name`, `RENDERED_PDF_DISTRIBUTION`), `atrium_document.schema.json` (H3 descriptions: the forced pages and the pages showing graphics) and `atrium_rocrate.py` (a docstring), byte-identical to the hub's; the pin moves to the hub's squash commit before the PR opens.
* **Not in the PR:** the committed samples, regenerated from the merged code before the tags.
* The change is `atrium-page-classification.decisions-84.zip`, these logs `atrium-page-classification.agent_dev_logs.zip`.
* Logs only; not pushed.

## 2026-11-27 (evening) — atrium-project#84: ARÚP's answers, #79 adjusted

* **ARÚP (comment 7, motyc 16:25):** 1(c), 2(b), 4(b) with the selection rule in `parameters`, 5(a) named and not
  stored.
* **Decision 4:** `/predict_document` takes `page_selection` (a rule of the shared `atrium_page_selection.RULES`:
  `forced+figures`, `explicit`, `all`) and records `pages`, `page_selection` and the rule's statement, so a page
  without a category reads as not selected. The pipeline selects; this tool records.
* **Decision 5:** the PDF read is `rendered-pdf` (`stored: false`) for an office document, `original` otherwise.
* **Decision 1:** `run.py`'s `config` without `input_path`, `inner_dirs` or paths; the images and PDFs it reads and
  the tables it writes are entries by name and SHA-512; `--page-selection` beside `--pages`.
* **Bug:** `atrium_document_adapter._write_one` hashed the baseline after the atomic replace, so an in-place
  `--document-json` named the new record as the input. It now hashes before writing; a test covers it.
* **Not done here:** the 229-image sample runs are for the cluster.
* **Verified:** 905 passed, 19 skipped; the release bundle carries `atrium_page_selection.py`.
* Not pushed.

## 2026-11-28 — atrium-project#84: merged, v2.0.0-beta released

* **Merged:** #78 (release prep, `8e0760d`, 11-25) and #79 (`a7ccb60`, 11-28: ARÚP's answers, decisions 1, 4, 5),
  squash. Before the merge #79 was re-pinned to the hub's `ff0a8ea` (`v1`, atrium-project#95's merge; 10 references)
  and got its samples.
* **Released:** `v2.0.0-beta` on `9d5f4b8` (#79 plus `CITATION.cff` `date-released: 2026-11-28`), published 11:47 UTC,
  immutable, "Record Schema 2.0 update of `atrium_document`", the curated notes above the generated part. Release run
  46140784765 green: tests, smoke, build and push with Trivy, the CVE gate and the promotion to the scanned digest,
  the OpenAPI checks, the assets (`images.json`, `openapi.json`, `service_page_classifier.zip`). `vit` = `test` = the
  tag; `CITATION.cff`, `service/openapi.json` and `setup/para_config.txt` say 2.0.0-beta.
* **Samples:** the two demonstration runs (229 pages each) made again on the cluster:
  `result/paradata/261128-110334_*`, `261128-110424_*` and the eight `result/tables/20261128-*` tables; runner
  `f457430`, #79's head before the sample commit (the tag differs from it only in two doc links to the new tables).
* **Not yet, in the hub:** both E2E lanes on the `2.0.0-beta` images; the chain sample (`fixtures/chain/CTX000000003`)
  re-run at this tag, since its paradata name #84's PR heads; `doc-schema-v2`'s tag, asked of motyc on
  atrium-project#84.
* Logs only; not pushed.

## 2026-11-28 (later) — atrium-project#84 / #10: the command line on the service's default (record 2.0, paradata 3.0)

* **Asked (K4TEL):** after the release, the command line and the service aligned once more; K4TEL chose the
  ensemble as `run.py`'s default (the Galaxy wrapper passes `-rev` or `--best` itself, so it is unaffected).
* **Changed:**
  * `run.py` classifies with the five-model ensemble when no `-rev`, `-m` or `--yolo` is given, as `version=all`;
    `-rev main` is the old default. `--hf` fetches the members the models folder lacks.
  * A member that cannot load or run fails the run (`parallel_best.EnsembleMemberError`, failed paradata, exit 1), as
    it fails the request; since #72 it had been left out of the average while `parameters.revisions` named all five.
  * Classifying, a truncated scan is an unreadable page (`tolerate_scan_quirks(truncated=False)`), as the service
    refuses it; training and evaluation still decode them. A document with an unreadable page gets no record,
    listed as skipped, and the run exits 1.
  * The service records `parameters.revisions` and the settings under `run.py`'s keys (`revision`, `top_n`);
    `/predict_image` records `page_selection` (`all`); `/predict_document`'s `pages` is a parameter only.
* **Tests:** the parity tests that compare one model name it on both sides; new tests pin the default (the ensemble
  and its revisions in both paradata), a failing member, and an unreadable page. 1042 passed, 4 skipped; coverage
  72.9 % (floor 65).
* **Local note:** a fresh `uv` environment resolved `datasets 2.14.4` against `pyarrow 26`, which breaks
  `transformers.Trainer`'s import; pip resolves a current `datasets`. Not a repository change.
* **Pushed (11-29):** #80 (`v2-beta-post` → `test`) and #81 (`agent-skill-v2-beta` → `agent-skill`), with the hub's
  atrium-project#96 (atrium-project#84); #81 got a follow-up commit for the deletions the first one missed. The
  `gh-pages` card is deployed. CI: checks green on the first commits.

## 2026-11-29 — #58: the decision-model command line re-based on record 2.0 (atrium-project#83, parked)

* **Asked (K4TEL):** adapt the DM issue and command line to record 2.0 and paradata 3.0, with better JSON schemas for
  the answers; then align them with atrium-project#84's decisions (motyc, comment 7). Parked: nothing asked of ARÚP or
  ARÚB, nothing run.
* **Changed:**
  * `decisions/question_set.schema.json` and `decisions/answers.schema.json` (new), four examples (one a pipeline
    document by `doc_id` and its original's file name and SHA-512), `tests/test_decision_schemas.py`.
  * The sets regenerated; `page_processors.v1` replaces `page_routes.v2`: the suggested processors are a research
    signal and route nothing (in the pipeline a page digital-convert cannot read goes to the ATR, decision 3).
  * `decide_pages.py`: answers as JSON Lines per set (the image as `{dataset, item, sha512}`, `page_index`; no run
    data); `DECIDE_RAW.csv` rebuilt from them; one `--max-side` per run; `--out-dir`, `--dataset`; a failed page gets
    no answers and the run exits 1; `--resume`.
  * Paradata: `config` only what shaped the answers (`served_on` moved to the summary); every file by name and
    SHA-512; `parameters.selection`; the `--per-label` draw a `sampled` note in `limits`.
  * `supplementary/scripts/decide_brief_job.sh` runs once per size; both job scripts name their files by SHA-512;
    `docs/reference/cli.md`, `docs/development.md` and CONTRIBUTING's Unreleased row.
* **Tests:** 115 DM tests; the suite (`-m "not slow" --cov`, here without torch) 930 passed, 16 skipped, coverage
  68.8 % (floor 65); ruff 0.15.18 check and format clean; the sets regenerate unchanged.
* **Left as is:** `decision_client.py` (byte-identical, SHA-256 `7031b3f5…`); Track 2 is specified (figure blocks,
  the `forced+figures` pages), not coded.
* **Not pushed;** no release. The files and the rewritten issue body delivered for review.

## 2026-11-30 — atrium-project#84 file names; #16, #67, #83, #14

* **atrium-project#84:** `atrium_paradata.py` (file names `<run_id>-<8 hex>_<program>.json`);
  `docs/reference/paradata.md`, `docs/reference/outputs.md`.
* **atrium-project#16:** `.gitattributes` keeps `agent_dev_logs/` out of the release archives.
* **atrium-project#67 R7 / #83:** `.dockerignore` leaves `decision_client.py`, `decide_pages.py`, `decisions/`,
  `data_scripts/degrade_pages.py` and `agent_dev_logs/` out of the image; `tools/ci/image_closure.py` clean.
* **atrium-project#14:** `.coveragerc` floor 70 (the test lane measured 73.05 % on 11-29).
* **Tests:** the suite (`-m "not slow" --cov`, here without torch) 928 passed, 18 skipped, coverage 68.82 %: below the
  new floor only because the torch-backed modules are not run here; the test lane, which installs them, measured
  73.05 %. The DM tests 128 passed; ruff clean; `tools/docs_check.py` OK.
* **Not pushed;** no release. Per-PR archives with their descriptions delivered.

## 2026-12-01 — #83 (`v2-beta-fix`): the README's ensemble

* `README.md`: `--best` fails the run like the service fails the request when a model fails (it said the model was
  left out with a warning); the tracker shorthand in the pipeline paragraph is gone.
* **Not pushed.**

## 2026-12-01 (A2) — #83: v2.0.1-beta

* Built on `bbf32a3`, the re-pin commit that points the hub's reusables at `v1` = `8d0742d`
  (atrium-project#98).
* `CITATION.cff` 2.0.1-beta, `date-released` 2026-12-02 (the planned tag day); `setup/para_config.txt` `v2.0.1-beta`;
  `service/openapi.json` re-exported (`info.version` only).
* `CONTRIBUTING.md`: the Unreleased row is now v2.0.1-beta, with this PR's changes added.
* **Checks:** the suite (`-m "not slow" --cov`) here without torch: 928 passed, 18 skipped; coverage 68.82 %, under
  the floor only because the torch tests skip (CI on `bbf32a3`, with torch: 1060 passed, 73.05 %); `check_version.py
  --tag v2.0.1-beta --require-tag` OK; the hub's `workflow_lint.py` OK.
* **Not pushed.**

## 2026-12-02 — v2.0.1-beta, round 5: label conflicts refused, failed runs say failed

* **The 2.1.0 work folded into v2.0.1-beta** (decided 12-01): the D13 sweep's page-classification findings (26, 30).
  Implemented by a delegated agent, reviewed here.
* **26:** `service/document_json.record_page_keys` raises `PageLabelConflict` when a page's number is another page's
  label; `/predict_document` answers 422 `page_label_conflict` (after classifying, since a PDF's page count is known
  only then); `run.py` writes no record for that document and exits 1. Only with a record asked for.
* **30:** `run.py` calls `fail()` before `finalize()` on every non-zero exit: failed documents, `--pages` past the
  last page (exit 2) and an uncaught error.
* **Docs (here):** the README says what runs without access to Hugging Face. **CI:** `max-skips: 3`; `security.yml`
  lost its duplicate `push: tags` trigger.
* **Open:** with the opt-in `--chunk` mode, a document whose pages straddle chunks keeps the record an earlier chunk
  wrote when a later chunk finds an unreadable page.
* **Checks:** here without torch, 932 passed, 18 skipped, coverage 68.94 % (under the floor only because the torch
  tests skip; CI installs torch); ruff clean; `service/openapi.json` re-exported (one description).
* **Not pushed.**

* `date-released` is 2026-12-03, the planned tag day (was 2026-12-02).

## 2026-12-03 — atrium-project#84: `--chunk` writes records whole (`v2-beta-d13`)

* **The open item of round 5:** `run.py`'s chunk loop called `_write_records` per chunk, so a straddling document's
  record from an earlier chunk survived a later chunk's unreadable page (exit 1, `failed`, a partial record named as an
  output). The loop now collects each chunk's rows (`record_rows`) and writes the records once after the last chunk,
  as the non-chunk path does. The day's CSV is still appended chunk by chunk.
* **Also fixed by it:** the "no record" skip was logged once per later chunk; `-f big.pdf --chunk` rewrote the record
  from the baseline on each chunk, keeping only the last chunk's categories.
* **Test:** `test_a_document_straddling_chunks_is_written_whole_or_not_at_all` (`chunk_size` patched to 2); it fails on
  v2.0.1-beta.
* **Docs:** `docs/usage.md`, `docs/reference/cli.md`; the CONTRIBUTING row for the next release.
* **Not pushed.**

## 2026-12-04 — atrium-project#77, #83: docs

* **Asked (the user, 12-03):** close what the audit of the open issues found (atrium-project#67 as the umbrella).
* **Changed:** `service/README.md`: a model that cannot be loaded fails a `version=all` request (500), as the
  service does (it said the model was left out); `docs/development.md` and `docs/reference/cli.md`:
  `decide_pages.py` runs from a checkout, not from the images; the vendored `atrium_limits.py`; the CONTRIBUTING
  `v2.0.2-beta` row.
* **Tests:** 933 passed, 18 skipped.
* **Not pushed.**

## 2026-12-04 — v2.0.2-beta prepared

* **Asked (the user, 12-04):** release notes for the tools ready to tag, and the version bump.
* **Merged before it:** #85 and #87 (the `v2-beta-d13` round and the audit round).
* **Changed:** `CITATION.cff` (`2.0.2-beta`, 2026-12-04), `setup/para_config.txt`, `service/openapi.json`
  re-exported (the version only). The CONTRIBUTING `v2.0.2-beta` row: the audit round's text had gone into the
  Status column; it now follows the d13 text in Highlights, and Status is empty, as for a released row.
* **Docs:** `result/README.md` says the paradata of its two demonstration runs were made with v2.0.0-beta.
* **Checks:** `check_version.py --tag v2.0.2-beta --require-tag` passes; the fast suite passes.
* **Not pushed.**

## 2026-12-04 — the research split: experiments leave `test` for the `research` branch

* **Asked (the user, 12-04):** the default branches carry the production tool only; experimental code and docs
  live on a `research` branch in every tool repository (motyc on atrium-keyword-extract#2, `7411504181`; the user,
  `7411736657`). Here: the YOLO models, and with the user's approval of the extras, training and evaluation, the
  decision-model experiment and the research scripts and results.
* **Moved to `research`:** `yolo_classifier.py`; `decide_pages.py`, `decision_client.py`, `decisions/` (#58);
  `data_scripts/` except `pdf_rasteriser_comparison.md` (the converters, `collect_evaluation.py`,
  `compare_pdf_rasterisers.py`, `degrade_pages.py`, `eval_by_document_overlap.py`, `stage_fold_pages.py`);
  `supplementary/` (the scripts, the figures, the SLURM jobs); `result/stats`, `result/plots`, the evaluation tables and
  the ARUB/ARUP examples; `model_accuracies_new.csv`; `docs/training.md`, `docs/data-preparation.md`,
  `docs/evaluation/`; their tests (about 25 files).
* **Stripped from the production code:** `run.py` loses `--train`, `--eval`, `--eval_dir`, `--folds`, `--folds_csv`,
  `--fold_column`, `--average`, `-ap`, `--yolo`, `--yolo_base` and about 400 lines; `classifier.py` keeps inference
  (`train_model`, `push_to_hub`, the splits, averaging and the sampler go); `utils.py` loses `confusion_plot`,
  `collect_images` and `_advise_category_drift`; `model_registry.py` loses `REVISION_BEST_FOLDS`; the paradata lose
  the `yolo` parameter. `setup/config.txt` loses `[TRAIN]`, `[EVAL]`, `[YOLO]`; the requirements lose `evaluate`,
  `matplotlib`, `scikit-learn`, `tensorboard`, `ultralytics`; the images lose `YOLO_AUTOINSTALL` and `libgl1
  libglib2.0-0`; `para_config.txt` loses the dataset, ultralytics and decision-model rows.
* **Stays:** the five-model ensemble, every inference flag, the service, the model registry, the 2026-11-28 demo
  tables, `data_scripts/pdf_rasteriser_comparison.md` (the service README cites it). Three figures the docs show moved
  from `supplementary/figures/` to `docs/figures/`.
* **Docs:** README, usage, configuration, how-it-works, development, `reference/{cli,models,licences,paradata,outputs}`,
  `result/README.md`, `decisions/history.md` (links to `research`), CONTRIBUTING (the `research` row and section; the
  `v2.1.0-beta` row; the documentation table without `docs/evaluation/`); the #58 plan's status.
* **Branch:** `research` is cut from `test` before this pull request merges; afterwards it records the merge with
  `git merge -s ours origin/test`, so later syncs from `test` keep the moved parts. Nothing on `research` is merged
  into `test`.
* **Not pushed.**

## 2026-12-06 — the research split's pull request (#89): the record schema of the hub's `0ba471d`; Pillow in the light lane

* **Found:** #89 moves the hub pin to `0ba471d` and re-vendors `atrium_document.schema.json`, `atrium_rocrate.py` and
  `tests/test_atrium_rocrate.py` (atrium-project#104: the further vocabulary terms of a line,
  `additional_categories` and `additional_category_ids`; atrium-keyword-extract#2), but `service/openapi.json` was not
  re-exported: `build / test` and the API image's smoke failed on the stale spec. The meta-contract lane installs
  `setup/requirements-test.txt` alone, and that lost Pillow with `matplotlib`, so the app did not import there.
* **Changed:** `service/openapi.json` re-exported; `setup/requirements-test.txt` declares `Pillow>=13.0.0`; the
  CONTRIBUTING `v2.1.0-beta` row says the record schema accepts the further terms and that the images drop `libgl1`
  and `libglib2.0-0`.
* **Checks:** the meta-contract lane: 56 passed. The test lane (torch, `setup/requirements.txt`,
  `setup/requirements-test.txt`, `service/requirements.txt`): 660 passed, 3 skipped (`max-skips` 3), coverage 76 %.
* **Not pushed.**

## 2026-12-06 — `research` takes fixes from `test` file by file

* **Found:** after #89, CONTRIBUTING says to bring fixes into `research` with `git merge origin/test`, which replays
  #89 and deletes the 99 moved files there. Recording the split first (`git merge -s ours origin/test`) does not hold
  either: a later `git pull --rebase`, or an IDE update set to rebase, drops that merge and replays #89 the same way
  (reproduced on nlp-enrich's throwaway branch).
* **Changed:** CONTRIBUTING, the `research` section and the branch diagram: fixes are taken from `test` file by file,
  never merged or rebased; the hub's research-branches section gives the commands.
* **Branch:** `research` is still `b5e67f8`, with every file. Its first sync takes the hub pin, the record schema,
  CONTRIBUTING and the logs by name; four workflows get the pin only, and the files #89 stripped keep their `research`
  versions. Checked on a throwaway branch: no file deleted, no old pin left, and a rebase afterwards changes nothing.
* **Not pushed.**

## 2026-12-06 — before 2.1.0-beta: the moved parts named with their links

* **Asked (the user, 12-06):** review `test`, `vit` and `research` and close the gaps before 2.1.0-beta; `research`
  never tracks `test` and takes the files `test` updated by name at each tag release.
* **Found:** #89 merged; `test` = `f8bf6ff` (with the docs commit after it), `vit` = `fa3d408` (the release pull request
  closes the gap); `research` (`7076c1d`) synced from `f8bf6ff` by file, no file lost, no old pin. The `v2.1.0-beta` row
  named the scripts and results only as kinds; `data_scripts/pdf_rasteriser_comparison.md` showed a command of a script
  now on `research`.
* **Docs:** the README's "On the `research` branch" section names every moved part with a link; the `v2.1.0-beta` row
  names the files and links the branch (`result/tables/` stays); the rasteriser page says where its script is;
  CONTRIBUTING's research section says how it is synced.
* **Logs:** Status lines in plan and digest 58.
* **The sync at each tag:** the pull request carries this repository's script, rehearsed with this branch standing in
  for `v2.1.0-beta`.
* **Not pushed.**

## 2026-12-09 — atrium-project#84 Q23: the job crate through the service; `--paradata-dir`
* **Asked (the user, 12-08/09):** the hub's job crate (one block per service; the merge into
  `paradata/<distribution>`) needs every service operation that returns paradata to take and return it.
* **Done (not pushed):**
  * The shared modules are re-vendored from the hub's #84 Q23 commit.
  * `/predict_image` and `/predict_document` take `paradata_job` (a form part, read and checked before any model
    runs) and return it with the call's run in page-classification's block. A part that is not a job crate is refused
    with 422 `invalid_paradata_job`, and a re-run under `ATRIUM_PARADATA_JOB_ON_RERUN=fail` with 409, which both
    operations declare (the hub's follow-up rule). `service/openapi.json` is re-exported.
  * `run.py --paradata-dir`: the flag, else `$PARADATA_DIR`, else `<FOLDER_RESULTS>/paradata` (the E2E needed it).
    With `ATRIUM_PARADATA_JOB` set, a run also joins that job crate.
  * `.env.example` documents `ATRIUM_PARADATA_JOB`, `ATRIUM_PARADATA_JOB_ON_RERUN` and `PARADATA_DIR`.
  * Docs: `service/README.md` (the field, the errors, the setting), `docs/reference/cli.md`,
    `docs/reference/paradata.md`, `docs/usage.md`, and the CONTRIBUTING `v2.1.0-beta` row.
* **Tests:** `TestParadataJob` in `tests/test_service_document_json.py`, and a `--paradata-dir` test in
  `tests/test_run.py`. The fast lane gives 639 passed, 11 skipped. The vendored `test_openapi_contract.py` rule
  passes, and fails on the old routes.
* **Not pushed;** the pins move after the hub merges.

## 2026-12-14 — atrium-project#84: ARÚP's answers of 13 December

* **Answered (motyc, 12-13, [atrium-project#84](https://github.com/ufal/atrium-project/issues/84#issuecomment-7677181580)):**
  2 (a), the evaluation tables' real record ids may stay, labelled as predictions and test results; 5 (a),
  physical page numbers only; 6 (a), the original's name is whatever the workflow passes in; 8 (b) proposed,
  pages with drawings stay in page classification (already so: `forced+figures` takes every figure page).
* **Built (not pushed):**
  * `result/README.md`: the `FILE` ids are real AMČR records, the class and score columns predictions, the `_EVAL`
    tables test results; none of it verified AMČR data. `README.md` points to it.
  * `/predict_image` and `/predict_document` take `original_name`; `distribution` keeps its roles, and `original`
    is named by the passed name (`input_distribution`); 422 `invalid_original_name`. `service/openapi.json`
    re-exported (with the torch stub), `service/README.md`, the CONTRIBUTING row.
  * The tests' born-digital records are numbered `1`…`3` (they were `i`, `ii`, `1`); the label-conflict guard is
    kept, tested on a record that breaks the rule on purpose.
  * The shared modules re-vendored.
* **Checked:** `/predict_document`'s answer gives the stored bytes back (`record_from_answer.py`). The fast lane gives
  656 passed, 12 skipped; ruff is clean.
* **Not pushed;** the pins move after the hub merges.

## 2026-12-14 — v2.1.0-beta prepared (atrium-project#77)

* **Asked (the user, 12-14):** the release check before the pilot handover, and the version bump for the tag.
* **Merged before it:** the research split, the job crate, ARÚP's answers of 13 December (atrium-project#84), all on
  `test` with green checks; the hub's `v1` (`a27c78f`) pinned, the shared modules identical to the hub's.
* **Changed:** `CITATION.cff` (`2.1.0-beta`; `date-released` is the tag day), `setup/para_config.txt`,
  `service/openapi.json` re-exported (the version only). The CONTRIBUTING `v2.1.0-beta` row: Status empty, as for a
  released row.
* **Checks:** `check_version.py --tag v2.1.0-beta --require-tag` passes; the fast suite gives 715 passed, 3 skipped.
* **Not pushed;** the tag waits for motyc's agreement on atrium-project#77.

## 2026-12-14 — the shared modules re-vendored for docproc 1.1 (ARUP-CAS/aiscr-docs-pipeline#21, #22)

* The hub's docproc 1.1 change, copied as it is: `atrium_page_selection.py` reads 1.1's routing (`forced`,
  `atr_pages`, `select_pages(..., assembled=)`); `atrium_paradata.py`/`atrium_rocrate.py` name the ATR's docproc of
  the forced pages `docproc-atr` (not stored); the record schema's and the service's wording of the routing.
  `service/openapi.json` re-exported (descriptions only). No logic of this tool changes.
* **Not pushed;** the hub pins move with the copies once the hub commit exists.

## 2026-12-15 — tool ids of unreleased builds (ARUP-CAS/aiscr-docs-pipeline#13)

* **Re-vendored from the hub:** `atrium_rocrate.py` and `tests/test_atrium_rocrate.py`. A run's tool is its release
  page only for a released version; a build whose version names its commit (`git-<sha>`, `0.1.0.dev0+<sha>`) is
  `<repository>/tree/<sha>`, any other development version its repository. The cluster run of 15 December had named
  the ATR's dev build and the hub's assemble step by release pages that do not exist. No logic of this tool changes.
* **Not pushed;** the hub pins move with the copies once the hub commit exists.

## 2026-12-15 (second round) — before v2.1.0-beta: the ATR's run in the job crate

* **Re-vendored from the hub:** `atrium_paradata.py`, `atrium_rocrate.py` and `tests/test_atrium_rocrate.py`.
  `atrium_rocrate.py --job-add-atr CRATE --atr-output FILE [--atr-stored] [--original-sha512 HEX]` adds the open
  ATR's run to a document's job crate from the ATR's own RO-Crate (`atrium_paradata.atr_run_record`): the ATR and
  its components with their own licences, a dated run, the original by name and SHA-512, and the exact bytes it
  wrote as `atr/docproc-json` (stored) or `docproc-atr` (not stored). The stored docproc's paradata no longer name
  an "unidentified" ATR run (aiscr-docs-pipeline#13).
* **Release row:** `CONTRIBUTING.md`'s `v2.1.0-beta` row names the docproc 1.1 and ATR work.
* **Not pushed;** the hub pins move with the copies once the hub commit exists.

## 2026-12-16 — #101 merged: the spec re-exported for the re-vendored record schema

* **Merged** into `test` and `vit` at 19:46 (`f48415e`): `service/openapi.json` re-exported for #121's record schema
  (the `bbox`, `canvas.unit` and `canvas.user_unit` descriptions and the schema's SHA-256); every check green.

## 2026-12-17 — the round `test-schema-adapt`: the re-vendor; Q4 confirmed

* **Re-vendored:** `atrium_assemble.py` and `tests/test_atrium_assemble.py`, the pipeline's assemble step that AMČR's
  worker imports (ARUP-CAS/aiscr-docs-pipeline#13), registered in `ruff.toml`. Not used by this tool; the test's
  schema check is not defined here (no docproc schema), so no skip is added. The pins move with
  `scripts/pin_hub_reusables.py` once the hub's pull request merges and `v1` moves.
* **Docs:** the README's page selection names vector drawings, confirmed by ARÚP (aiscr-docs-pipeline#22, 12-17).
* **Not pushed.**

## 2026-12-18 — v2.1.1-beta prepared (to tag on 21 December)

* **Why:** the merges since v2.1.0-beta (see the release row) go out as a patch release, so that the chain's proof
  run for atrium-project#84's `doc-schema-v2` runs at a tag; a run from `test` names v2.1.0-beta in its crates.
* **Version:** `CITATION.cff` 2.1.1-beta, released 2026-12-21; `setup/para_config.txt` v2.1.1-beta
  (`check_version.py --tag v2.1.1-beta --require-tag` agrees); `service/openapi.json` re-exported with
  `atrium_openapi.py export` (only `info.version` changes).
* **Workflows:** the hub's reusables pinned to `a3b45c2` (`v1` to move there; `scripts/pin_hub_reusables.py`); the
  shared files are in parity with the hub at that commit (`revendor_shared.sh --check`, 29 files).
* **CONTRIBUTING:** the v2.1.1-beta row.
* **Checked:** the test suite; the hub's `workflow_lint.py --require-sha-pins --event-driven`. **Not pushed.**
