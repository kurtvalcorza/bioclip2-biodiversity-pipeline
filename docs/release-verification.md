# Release verification

`tutorials/bioclip2_biodiversity_colab.ipynb` (`E2E` / `GUIDED`, **standalone** carrier) is a **release candidate**
until the exact notebook revision has executed top-to-bottom, in one pass, in a clean supported runtime. Unit tests,
JSON validation, code-cell compilation, the generator parity checks and `tools/validate_release_assets.py` are
necessary checks but are **not** runtime evidence under DIMER Notebook Specification 2.2 (REL8). This file is the
durable release-gate record.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no persisted outputs or
  execution counts; no unresolved placeholder markers; every code cell is preceded by an explanatory markdown cell;
- the tutorial registry in `tutorials/README.md`; `metadata.dimer` declares the `E2E` profile, spec `2.2`, a §3.3
  pedagogical mode, `standalone: true` and `generated_from` (repository, revision, module SHA-256, generator);
- the standalone carrier (ST1–ST8, PAR1–PAR4): no clone, repository install or repository import on the primary
  path; one cell per carried module (`pipeline.py`, `sample_data.py`, `metrics.py`, `samples.py`,
  `head_selection.py`), each equal to its source after the generator's documented rewrites; the inline `MANIFEST`
  equal to the committed snapshot manifest and the inline `PINS` equal to the `pyproject.toml` runtime pins; the
  notebook byte-identical (on LF) to `tools/build_notebook.py` output for its recorded revision; `NOTEBOOK_SOURCE`
  recorded in exports;
- the isolated runtime (BIO-M1): exactly two `# dimer: kernel cell` cells — the install cell, which verifies the
  pinned `uv` wheel by size and SHA-256, creates a `--managed-python` 3.12.12 environment, refuses a non-Linux-x86_64
  platform and installs the carried hash lock (`tutorials/requirements-colab.lock.txt`, digest-checked) with
  `--require-hashes --only-binary :all:`, and the router that sends every later cell to one persistent worker in that
  environment; the generator checks that the lock pins every `pyproject.toml` pin and hashes every entry;
- `MODEL_ID`/`MODEL_REVISION` bound only in the carried module cell (and repeated in the inline manifest, which the
  notebook asserts against the module before fetching), the revision a 40-hex immutable commit, and the same
  identity string in `README.md`, `MODEL_CARD.md` and `docs/WEIGHTS.md` with no stray revisions;
- the profile-specific public-API calls (`stage_missing_files`, `verify_snapshot`,
  `BioClip2Pipeline.from_pretrained(weights_dir=...)`, `validate_dataset`, `split_dataset`,
  `minimum_records_per_class`, `write_dataset_csv`, `sample_provenance`, `validate_inputs`, `pipe.embed_images` with
  its same-batch and cross-batch assertions, `pipe.zero_shot_evaluate` with `PROMPT_TEMPLATE`, the open-set, blank and
  noise probes, `majority_baseline`, `color_baseline`, `select_head` over `LEARNING_RATES` with the selection and the
  head displacement printed, `pipe.adapt` for the optional unfrozen-block experiment, `pipe.evaluate` on both splits
  with the zero-shot and majority deltas and the agreement with zero-shot, `pipe.classify`, `pipe.save_artifact`,
  `BioClip2Pipeline.from_artifact` and the reload-parity assertion, and the Section 13 `fit_head` activity), the
  BYOD guards (fresh `work/byod`, the extraction root check and symlink refusal, the upload guard, exact prompt keys,
  the per-class minimum, `outputs/byod/`), the seven expected `outputs/` paths, the learner-facing statements (scores
  are not calibrated probabilities, closed-set zero-shot always answers, validation chooses and the test split is
  never looked at, embeddings are representations, no remote code, split by observation, site or photographer, CC0
  provenance, the BYOD minimum, Linux x86_64 only), the guided layer (who this is for, input → model → output, how
  to use, roadmap, predictions, what to notice, worked answers, the Section 13 activity, troubleshooting, glossary,
  conclusion, infrastructure labels), the absence of the stale learner text the review removed, and the gated-off
  BYOD default; forbidden patterns (credential-in-URL, any `git clone` / `github.com` / repository import on the
  primary path, a mutable `revision='main'`, direct `open_clip` / `huggingface_hub` / `safetensors` / training use
  **outside the carried module cells**, `trust_remote_code=True`, `pickle.load`, `torch.load(` without
  `weights_only=True`, `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no document makes an
  unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter (`model_card_spec: "1.1"`), single H1, the 19 required headings in order, and the
  immutable provenance section.

CI also runs `ruff check src tests tools`, `tools/build_notebook.py --check`, `tools/build_biodiversity_capstone.py
--check` and the offline unit suite (injected backends and temporary manifests, no weights and no model library —
only Pillow, because decoding is the image validation; tests that need `torch` skip; the embedded sample's dataset
digest is pinned). `tests/test_bioclip2_biodiversity_colab_review_fixes.py` executes the notebook's Section 4 verbatim
against the BYOD cases of the 2026-10-02 review. These are source/provenance and unit checks. They are **not**
execution evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | Colab Linux x86_64 CPU or GPU runtime | The runtime the tutorial is written for; a clean one-pass top-to-bottom run here is promotion evidence |
| Kaggle CLI kernel or equivalent fresh container | Fresh Linux x86_64 CPU or GPU container; the committed notebook executed verbatim with a `google.colab` shim and **no repository checkout** (the notebook is standalone) | Reproducible clean-room executor of the same class; promotion evidence when it runs in one pass |
| Local harness (pre-flight only) | Workstation, sequential cell executor with a `google.colab` shim, pins pre-installed and the two kernel cells skipped (`DIMER_NOTEBOOK_CI_PREINSTALLED=1`) | Builder pre-flight to catch defects before spending cloud runs; **not** a supported runtime and **not** promotion evidence |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact PR/commit head under review and confirm static CI is green;
2. open that exact notebook revision in a new Linux x86_64 CPU or CUDA runtime (Colab, or a fresh-container executor
   above) with **no repository checkout**, an empty Hugging Face cache, and no pre-staged files under the
   working-directory snapshot `weights/bioclip-2/`; expect the isolated-environment install and a 1.71 GB download;
3. choose **Run all once** without editing implementation cells or restarting (form parameters at their defaults:
   `USE_BYOD = False`, `BYOD_PATH = ''`, `BYOD_CLASS_PROMPTS = '{}'`, `VAL_FRACTION = 0.2`, `TEST_FRACTION = 0.25`,
   `SEED = 42`, `PROMPT_TEMPLATE = 'a photo of {}.'`, `EPOCHS = 20`, `BATCH_SIZE = 8`, `TRAINABLE_BLOCKS = 0`,
   `BLOCK_EPOCHS = 4`, `BLOCK_LEARNING_RATE = 1e-4`, `ACTIVITY_NAMES = 'neutral'`); a run that needs a restart is not a
   one-pass `Run all` and is not promotion evidence;
4. verify that Section 1 reports the isolated Python 3.12.12, that the runtime cell reports
   `NOTEBOOK_SOURCE.repository_revision` equal to the revision recorded in `metadata.dimer.generated_from`, and that
   the imported core package versions equal the inline `PINS` (= `pyproject.toml`): `torch==2.14.0`,
   `torchvision==0.29.0`, `open_clip_torch==3.3.0`, `timm==1.0.29`, `ftfy==6.3.1`, `regex==2026.9.10`,
   `huggingface-hub==1.32.0`, `safetensors==0.8.0`, `pillow==12.3.0`, `numpy==2.5.3`;
5. verify every default-path stage completes:
   - the five carried module cells execute with no import of the repository package;
   - the inline manifest asserted against the module's constants, then `stage_missing_files(..., allow_download=True)`
     reporting the 3 entries fetched from `imageomics/bioclip-2` at the immutable revision, and `verify_snapshot`
     reporting 3 verified files before the model loads;
   - the dataset manifest printed with 48 records, classes `['chipping_sparrow', 'dark_eyed_junco', 'song_sparrow',
     'white_throated_sparrow']`, 12 each, 224×224, the ceilings, the digest `f8fc68cf251e0365…`, the provenance
     summary, the splits 28 / 8 / 12 with the per-class minimum 5, and the contact sheet;
   - three input-validation refusals (garbage bytes, BMP, 16×16) and one acceptance;
   - `pipe.embed_images` reporting 768-dimensional unit vectors, the same batch twice identical and a single-image
     versus in-batch difference below `1e-5`, and writing `outputs/bioclip2_biodiversity_embeddings.csv`;
   - `pipe.zero_shot_evaluate` on the test split (on the sample: accuracy 1.0, n = 12), the common-name variant, the
     open-set probe naming the species, and a confident label on the blank and noise images;
   - both trivial baselines on the test split (majority 0.25 / 0.1; colour 0.25 / 0.1909 in the recorded runs);
   - `select_head` printing one row per learning rate, the selected rate and epoch, `head_equals_zero_shot` and
     `head_change` (local CPU check of this version: 1e-2 at epoch 6, head moved 1.96 %, 0 predictions changed);
   - `pipe.evaluate` reporting validation and test metrics, the agreement with zero-shot, and writing
     `outputs/bioclip2_biodiversity_evaluation_report.json` with the three baselines, the deltas and the adaptation
     record;
   - `pipe.classify` on six held-out test images writing `outputs/bioclip2_biodiversity_predictions.csv`;
   - `pipe.save_artifact` writing `outputs/bioclip2_biodiversity_adapter/{adapter.safetensors,manifest.json}` (2
     tensors, 12,448 bytes), and `BioClip2Pipeline.from_artifact` reloading it with identical labels and a maximum
     absolute score difference below `1e-5`;
   - `outputs/bioclip2_biodiversity_result.json` written with `NOTEBOOK_SOURCE`, the model identity, the dataset
     manifest, the class prompts and template, the evaluation report, the predictions, the artifact manifest and the
     runtime versions;
   - the Section 13 activity printing a run-history row (local CPU check: neutral names 0.33 → 0.92 on the test
     split);
6. exercise the other journeys: a BYOD positive run (a zip of `<label>/<image>` folders, at least 5 photographs per
   class) through Section 13 and at least one clear BYOD rejection (REL12), and the `TRAINABLE_BLOCKS = 1` experiment
   with **Run after** from Section 9;
7. record the notebook Git blob id, commit, runtime (platform, Python, PyTorch, open_clip, device), whether the model
   cache and the weights directory were clean, the outcome, produced outputs and the observed metrics (as
   observations, not a benchmark) in the tables below;
8. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release (REL11).

## Manual clean-runtime evidence

| Notebook | Commit / notebook blob | Date (UTC) | Executor | Outcome |
|---|---|---|---|---|
| `bioclip2_biodiversity_colab.ipynb` | `a43fdf5` / `60e7655f` | 2026-09-18 | Local pre-flight harness (Windows, CPython 3.12.10, CPU, `google.colab` shim, pins pre-installed) | PASS — pre-flight only, **not** promotion evidence |
| `bioclip2_biodiversity_colab.ipynb` | `22f2854` / `60e7655f` | 2026-09-18 | Kaggle fresh GPU container (`gcr.io/kaggle-gpu-images/python@sha256:37c64f7…`, CPython 3.12.13, Tesla T4), strict serial executor v1 | All 15 code cells completed, but only after a **manual interpreter restart** that followed the in-kernel install. **Not a one-pass `Run all` and not promotion evidence** (review finding BIO-M1, 2026-10-02; this row previously read "supported clean-runtime qualification evidence"). Exact commit and fetched Git blob verified; empty Hub cache and no pre-staged snapshot. |

The isolated-runtime notebook at commit `bcce1a8` / notebook blob `5226299a` (the current blob on 2026-10-03; history, REL14) ran in one pass on a fresh Colab Tesla T4 session on 2026-10-03 (default path only); see "Recorded executions".

## Recorded executions

Notebook identity is the Git blob id of `tutorials/bioclip2_biodiversity_colab.ipynb` (verify with
`git rev-parse <commit>:tutorials/bioclip2_biodiversity_colab.ipynb`). Wall times are the sum of per-cell times
reported by the executor and include the model download where it occurred; they are measurements for the stated
runtime, not general estimates.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-12-08 | Capstone `DIMER_Philippine_Biodiversity_Field_Survey_Capstone.ipynb`: `e574fa913d849a9309fc0be514e8aa470b5218c4` (branch `deps/transformers-5.20.2`) / `aef04fc6e84861cfb714f6d22b1ca5e29bec26db` (current blob) | Colab CLI 0.8.0, fresh Colab Tesla T4 (session `suite-bioclip2-e574fa9-0f66`, `colab exec -f`), via the workspace `colab-cli-serial-test-suite` fed the committed bytes (`git cat-file`; its Git-blob check passed); CLI sequential execution, not a browser Run all; order evidenced by `exec.log`; capstone lock with `transformers 5.20.2` and `huggingface-hub 1.32.0` | Default settings only: install → nine stages with ten systems, BYOD off | 323.9 s | **PASSED** — 14/14 code cells, 0 errors, exit 0; the executed notebook's SHA-256 equals `run_summary.json` `executed_sha256`; `verdict` `PASS`, input unchanged, VM released (`stop_verified`). Compared (difflib on normalised printed lines and displayed tables): every validation and test accuracy / macro-F1 of the ten systems, the selected learning rate 0.01, the locked threshold 0.6202107991, the BioCLIP head's 12/12 test labels, the reload check (max absolute error 0.0) and the 45-member `results.zip` are equal to the 2026-10-13 run of `aa23446f`; the refusal-probe probabilities differ in the third or fourth significant digit (for example the BioCLIP head on the snail probe 0.9954 → 0.9946) with every predicted label equal, and `results.zip` is 70,475 → 70,462 bytes. New lines under 5.20.2 / hub 1.32: 2 Hub unauthenticated-request warnings, 2 `[transformers] Model config: bos_token_id/eos_token_id must be None or an integer within the vocabulary` warnings, a `Loading weights` bar; the `Using a slow image processor` notice is gone. See "Colab CLI execution of revision `e574fa9`" below. Not exercised: threshold activity, BYOD, forms and uploads |
| 2026-10-26 | `efedcab9ff8305867b0b15171101f4131bfdf2a4` (PR #14 head) / `bioclip2_biodiversity_colab.ipynb` blob `1f412af600d90bfcdab1242712edee6b26572337` (the current blob on 2026-10-26; history since the 2026-11 lock upgrades) | Google Colab CLI sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-bioclip2-efedcab-4b68`): every code cell run in order in one kernel; not a browser `Run all`, and the CLI records no execution counts, so order is evidenced by `exec.log` (cells 1–19 in order); kernel Python 3.13.16, isolated CPython 3.12.12 (50 locked packages, 56 s); the committed blob fetched at the 40-character SHA and Git-blob verified, input unchanged | Default path only, form fields at their defaults, no overrides | 161.7 s | **PASSED** — one pass, no restart, 0 errors; 19/19 code cells; VM released (`stop_verified`); the executed notebook's SHA-256 equals `run_summary.json` `executed_sha256`. 3 of 3 snapshot entries (1,710,538,981 bytes) verified, `cuda:0`; 48 records, splits 28 / 8 / 12; 768-d unit embeddings, same batch twice identical, single vs batch max diff 1.3783574104309082e-07, within-species cosine 0.9122 vs between 0.8234; zero-shot test accuracy / macro-F1 / AUROC 1.0 (n = 12); blank grey image labelled with score 0.5276, uniform noise 0.8531; majority 0.25 / 0.1; colour 0.25 / 0.1909; selected learning rate 0.01 at epoch 6 (val loss 0.011564 vs 0.020261 at epoch 0), relative weight change 0.019578448530465864; validation and test accuracy / macro-F1 / AUROC 1.0, delta vs zero-shot 0.0, vs majority 0.75 / 0.9; 12,448-byte adapter (2 tensors), `reload_parity` `PASS`, `max_abs_score_diff` 0.0; Section 13 activity at its default (`neutral` names): zero-shot test accuracy 0.3333 → adapted 0.9167 (rate 0.01, epoch 20, 17 of 36 predictions changed). The metrics equal the 2026-10-25 run of blob `eb865f8f`. Evidence `docs/execution-evidence/2026-10-26-colab-t4/`: SHA-256 captured → committed: `bioclip2_biodiversity_colab_efedcab_colab-cli-t4_default.ipynb` `6dac30b0818c5e54b602119af64a39b3eb05cc7d51624ddee1edd0e88d98d117` → unchanged (no local path); `bioclip2_biodiversity_colab_efedcab_colab-cli-t4_default_exec.log` `3ccade0cf1b8dda472cd3aa0f08d18cf057e541f35c4db8175ee6275fa00d330` → `5fc88e068b1cba4286b7d90ae74ef2f48eb399d77283a3efe1bcc524bbde60b9` (2 local-path replacements); `bioclip2_biodiversity_colab_efedcab_colab-cli-t4_default_run_summary.json` `90fc3691004e20c1444b079bda0e80ccd347536b57376cb33ff3feb42dd98129` → unchanged (no local path). Not exercised: an accepted BYOD input, optional switches off their defaults, and the form widgets |
| 2026-10-26 | same | same, fresh VM (session `suite-bioclip2-efedcab-4b68`) | Scripted DAT20 refusal: `USE_BYOD = True`; `BYOD_PATH = '/content/sample_data/california_housing_test.csv'` (set by `--set` on a copy; the run copy differs from the blob in exactly those 2 source lines), and the run copy cut right after the refusing cell `bioclip2_biodiversity-21`, dropping 19 cells (9 code cells), which reproduces `Run all` stopping at the first error | 111.8 s | **PASSED (refused as designed)** — 10/10 code cells of the cut copy. The 9 earlier code cells completed without an error; the refusing cell printed exactly one `Refused:` line, with no traceback: `Refused: california_housing_test.csv: CSV header ['longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms', 'population', 'households', 'median_income', 'median_house_value'] is missing required column(s) ['id', 'image', 'label']. Fix the file, then select this cell and choose Runtime → Run after.`. The suite recorded the halting error as `IsolatedCellRefusal`. `verdict` `PASS`, input unchanged, VM released. Cut copy `run_copy.ipynb` SHA-256 `8e6aa5dba18e24ef06da87a4da54b084b72d83df068fb7a394e87833a6012d69` (Git blob `6cd4bdc8`), equal to the summary's `run_copy_sha256`. This run says nothing about the 19 cut cells, which did not run in it. Evidence `docs/execution-evidence/2026-10-26-colab-t4/`: SHA-256 captured → committed: `bioclip2_biodiversity_colab_efedcab_colab-cli-t4_refusal.ipynb` `55a48beaca837e6b9225df66ea7adec24683009a4088960150c92ccb33f002c1` → unchanged (no local path); `bioclip2_biodiversity_colab_efedcab_colab-cli-t4_refusal_exec.log` `bdb3930b7cf610615ce819c9ae552a7c8d587ca1fa9b62b209715447a512ea62` → `bae89499c22ffa51d710800024773cc18b8b3b3c9e2d916cad8d389014eb72fa` (2 local-path replacements); `bioclip2_biodiversity_colab_efedcab_colab-cli-t4_refusal_run_summary.json` `567a3e8e79ca1c518b39d829d35d1d9156517cd14997be03e7d9158e9f75b727` → unchanged (no local path); `bioclip2_biodiversity_colab_efedcab_colab-cli-t4_refusal_run_copy.ipynb` `8e6aa5dba18e24ef06da87a4da54b084b72d83df068fb7a394e87833a6012d69` → unchanged (no local path) |
| 2026-09-18 | `a43fdf5` / `60e7655f` | Local pre-flight harness (Windows, CPython 3.12.10, CPU float32, `open_clip 3.3.0`) | Default sample path (validate → split → reject probes → embed + reproducibility → zero-shot + probes → baselines → adapt → evaluate → classify → export → reload); weights pre-staged, so `stage_missing_files` fetched 0 of 3 entries and `verify_snapshot` verified all 3 | 49.2 s | **PASSED** — 15/15 code cells; zero-shot 12/12; head-only adaptation 3,076 params in 15.9 s; test accuracy/macro-F1/AUROC 1.0 (n=12) against majority 0.25/0.1 and colour 0.25/0.1909; delta vs zero-shot 0.0; 6/6 held-out; reload parity 0.0. Pre-flight; hosted clean-runtime run still required. The head was later shown not to move at its single rate of 1e-4 (BIO-M2) |
| 2026-09-18 | `22f2854` / `60e7655f` | Kaggle fresh GPU container, CPython 3.12.13, Tesla T4, `torch 2.14.0+cu130`, CUDA 13.0, `open_clip 3.3.0`; exact fetched blob verified; empty Hub cache | Default standalone path from an empty snapshot (install → **manual restart** → fetch and digest-verify → validate → split → reject probes → embed + reproducibility → zero-shot + probes → baselines → adapt → evaluate → classify → export → reload) | 265.3 s | Completed 15/15 code cells **after one manual restart**: not a one-pass `Run all`, not promotion evidence (BIO-M1). All 3 snapshot entries verified (1.71 GB staged); zero-shot 12/12; majority 0.25/0.1; colour 0.25/0.1909; head-only adaptation of 3,076 params in 3.18 s; test accuracy/macro-F1/AUROC 1.0 (n=12), delta vs zero-shot 0.0; 6/6 held-out; adapter reload parity 0.0 |
| 2026-10-03 | review-fix head of PR #10 (see below) | **Local check only** (Windows, CPython 3.12.12, `torch 2.11.0+cpu` — not the pinned 2.14.0 — `open_clip 3.3.0`, CPU float32, real weights pre-staged by hard link; the two kernel cells skipped with `DIMER_NOTEBOOK_CI_PREINSTALLED=1`; learner cells executed verbatim from the notebook JSON; fake `google.colab` upload) | Default path; `TRAINABLE_BLOCKS = 1` re-run from Section 9; BYOD folder zip 4 × 7 (camera file names) re-run from Section 4; the BYOD contract matrix in Section 4 | 71 s (default learner cells) | Default 17/17 learner cells: zero-shot 12/12; majority 0.25 / 0.1; colour 0.25 / 0.1909; `select_head` chose 1e-2 at epoch 6 (val cross-entropy 0.0116 vs 0.0203 at epoch 0), head moved 1.96 %, 0 of 36 predictions changed; test accuracy / macro-F1 / AUROC 1.0, 12/12 equal to zero-shot, delta 0.0; 12,448-byte adapter, reload parity 0.0; Section 13 neutral names 0.33 → 0.92. `TRAINABLE_BLOCKS = 1`: test 0.9167 / 0.9143, val 1.0 → 0.875, 14 tensors, 50.4 MB, parity 0.0. BYOD 4 × 7 zip: Sections 4–13 ran, splits 16 / 4 / 8, selection kept epoch 0 (head equals zero-shot), test 1.0, parity 0.0, 28 files in `outputs/byod/images/`, the BYOD CSV reloads. BYOD refusals in Section 4: 4 × 3, 4 × 4, 2 × 6 (per-class minimum named), extra prompt keys, MPO, `../` escape (nothing written), symlink member, cancelled upload, no Colab and no path; accepted: 4 × 5, 2 × 7, one enclosing folder, a second upload (its own classes), `BYOD_PATH` folder without Colab. **Not hosted evidence** |
| 2026-10-03 | `bcce1a8` / `5226299a` | Google Colab CLI sequential execution, fresh VM, Tesla T4 (`colab exec -f`; not a browser Run all; the CLI records no execution counts, so order is evidenced by `exec.log`, cells 1–19 in order); kernel Python 3.13.15, isolated CPython 3.12.12 (50 locked packages), `torch 2.14.0+cu130`, `open_clip 3.3.0`, `cuda:0`; empty snapshot | Default settings only: install → isolated router → carried modules → fetch 3 of 3 entries (1,710,538,981 bytes) and digest-verify → validate → split → reject probes → embed + reproducibility → zero-shot + probes → baselines → `select_head` → evaluate → classify → export → reload → Section 13 activity | 133.4 s | **One pass, no restart, 0 errors** — 19/19 code cells (cells 4–8, the carried module definitions, have no output by design). Splits 28 / 8 / 12, per-class minimum 5; 768-d unit embeddings, same batch twice identical, single vs batch max diff 1.38e-7; zero-shot test accuracy / macro-F1 / AUROC 1.0 (n = 12), common names 1.0; open-set probe names the species (1.0); blank 0.5276 and noise 0.8531 confident labels; majority 0.25 / 0.1; colour 0.25 / 0.1909; `select_head` chose 1e-2 at epoch 6 (val loss 0.011564 vs 0.020261 at epoch 0), head moved 1.96 %, 0 of 36 predictions changed; validation and test accuracy / macro-F1 / AUROC 1.0, 12/12 equal to zero-shot, delta vs zero-shot 0.0, vs majority +0.75 / +0.9; 6/6 held-out; 12,448-byte adapter (2 tensors), reload parity PASS, max score diff 0.0; Section 13 neutral names 0.3333 → 0.9167 (1e-2, epoch 20, 17 of 36 changed). Evidence in `docs/execution-evidence/2026-10-03-colab-t4/`: executed notebook SHA-256 `e7229b109c1fa9f84432e061a31206029cbc0a719da5f7d7af5fd829863d49a0`, `run_summary.json` `b1744937b6413d5309c3463090127969f11b606b56a8eae7982b7712af425fa6`, `exec.log` `340018bd4355e9b93082318c659d848f3954860db350bbc6332829316269762c`; every code cell equals the `bcce1a8` notebook. Not exercised: BYOD (positive and rejection), the `TRAINABLE_BLOCKS = 1` Run-after experiment, the Section 13 activity with other names, and a Kaggle run |
| 2026-10-25 | `b03f054` (PR #13 head) / `eb865f8f` | Google Colab CLI sequential execution, fresh VM, Tesla T4 (`colab exec -f`; not a browser Run all; the CLI records no execution counts, so order is evidenced by `exec.log`, cells 1–19 in order); kernel Python 3.13.16, isolated CPython 3.12.12 (50 locked packages, 67 s), `cuda:0`; empty snapshot; blob verified at the PR head, input unchanged, no overrides | Default settings only, the same stages as the 2026-10-03 row, including the Section 13 activity | 161.5 s | **One pass, no restart, 0 errors** — 19/19 code cells (cells 4–8, the carried module definitions, have no output by design). 3 of 3 snapshot entries (1,710,538,981 bytes) fetched and verified; 48 records, splits 28 / 8 / 12; 768-d unit embeddings, same batch twice identical, single vs batch max diff 1.38e-7, within-species cosine 0.9122 vs between 0.8234; zero-shot test accuracy / macro-F1 / AUROC 1.0 (n = 12); blank-image probe a confident label (0.5276); majority 0.25 / 0.1; colour 0.25 / 0.1909; `select_head` chose 1e-2 at epoch 6 (val loss 0.011564 vs 0.020261 at epoch 0), head moved 1.96 %; validation and test accuracy / macro-F1 / AUROC 1.0, delta vs zero-shot 0.0, vs majority +0.75 / +0.9; 12,448-byte adapter (2 tensors), reload parity PASS, max score diff 0.0; Section 13 neutral names 0.3333 → 0.9167 (1e-2, epoch 20, 17 of 36 changed). Every metric equals the 2026-10-03 run of `5226299a`, and every number the notebook's prose quotes from a recorded run equals this run's output. Evidence in `docs/execution-evidence/2026-10-25-colab-t4/`: executed notebook `bioclip2_biodiversity_colab_b03f054_colab-cli-t4_default.ipynb` SHA-256 `3b2a5cf2f290eb8c12b467edeae3dd7181e766912417ffeb35a92d380a7bbb11` (= `executed_sha256`, unchanged), `run_summary.json` `dcea08e85902b2a0e5ecb78196200d366af8d21996386a32f247179c87936d0a` (unchanged), `exec.log` captured `05af384cdf0f36e66d103923f1108e5f6eeaec01ac17fadc3ee37d7595ee34cb`, committed `7c81e13fc8e65ba008e0bc97eda37f35d1e4c45819d5ce06047b4d4312dfb2af` (2 local run-directory paths redacted to `<local-run-dir>`). Not exercised: BYOD, `TRAINABLE_BLOCKS = 1`, forms and uploads |
| 2026-10-12 | Capstone `DIMER_Philippine_Biodiversity_Field_Survey_Capstone.ipynb`: `37005ff` / `752bfa8f` | Colab CLI 0.7.4, fresh Colab Tesla T4 (`colab exec -f`; CLI sequential execution, not a browser Run all; order evidenced by `Executing cell k/14`) | Default settings only: install → nine stages (prepare → zero-shot → representations → adapt-head → evaluate → triage → reload → report), BYOD off | 333.6 s (notebook clock 295.0 s) | **PASSED** — 14/14 code cells, 0 errors; every existing metric equals the 2026-10-03 run of `5c316dc`; see "Colab CLI execution of revision `37005ff`" below. Not exercised: threshold activity, BYOD, forms and uploads |
| 2026-10-13 | Capstone `DIMER_Philippine_Biodiversity_Field_Survey_Capstone.ipynb`: `9b65b0c` / `aa23446f` | Colab CLI 0.7.4, fresh Colab Tesla T4 (`colab exec -f`; CLI sequential execution, not a browser Run all; order evidenced by `Executing cell k/14`) | Default settings only: install → nine stages with ten systems (SigLIP 2 base and the capacity-matched large checkpoint), BYOD off | 336.0 s (notebook clock 322.0 s) | **PASSED** — 14/14 code cells, 0 errors; both `siglip_large_*` systems ran and are scored; every other system's metric equals the 2026-10-12 run of `37005ff`; see "Colab CLI execution of revision `9b65b0c`" below. Not exercised: threshold activity, BYOD (including the inference-only notice), forms and uploads |

### Hosted Colab T4 runs of blob `2a6e68a3` (2026-11-02)

These runs executed `main` at `12ef835433dbbff5d70a62b268baf5da0599e2dc`, notebook `tutorials/bioclip2_biodiversity_colab.ipynb` blob `2a6e68a34fc65613ae9f55947d1e80e2a9bc1fb0`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-11-02 15:00:38 UTC start). Default settings, no overrides; session `suite-bioclip2-12ef835-4b68`; wall 185.6 s (`wall_s`); `code_cells` 19, all logged in order by `exec.log` (`executed_cells` 14: the cells that printed output); 0 errors. Retained evidence: [`execution-evidence/2026-11-02-12ef835/`](execution-evidence/2026-11-02-12ef835/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'id': 'chipping_sparrow_08', 'predicted': 'chipping_sparrow', 'score': 0.6812, 'true_label': 'chipping_sparrow'}
{'id': 'chipping_sparrow_02', 'predicted': 'chipping_sparrow', 'score': 0.9998, 'true_label': 'chipping_sparrow'}
{'id': 'white_throated_sparrow_10', 'predicted': 'white_throated_sparrow', 'score': 0.9995, 'true_label': 'white_throated_sparrow'}
{'matches': 6, 'of': 6, 'note': 'sanity check on held-out images, not an evaluation'}
{'format': 'org.valcorza.bioclip2-biodiversity.adapter.v1', 'base_model': {'model_id': 'imageomics/bioclip-2', 'model_revision': '2957b322090f9cb17ae72c71981c7218a28d81e0', 'license': 'mit'}, 'requires_remote_code': False, 'n_tensors': 2, 'tensors': ['head.bias', 'head.weight'], 'files': [{'path': 'adapter.safetensors', 'bytes': 12448, 'sha256': '73873e0b70efcd25da5ffc1e1b5aa1eca67fc3fe19bd2994f9da7c349b25deee'}]}
{'reload_parity': 'PASS', 'labels_equal': True, 'max_abs_score_diff': 0.0}
{'activity_prompts': {'chipping_sparrow': 'species 0', 'dark_eyed_junco': 'species 1', 'song_sparrow': 'species 2', 'white_throated_sparrow': 'species 3'}}
{'names': 'neutral', 'zero_shot_test_accuracy': 0.3333, 'adapted_test_accuracy': 0.9167, 'selected_rate': 0.01, 'selected_epoch': 20, 'relative_weight_change': 0.0772, 'predictions_changed_vs_zero_shot': 17, 'of': 36}
```

**Refused as designed** (DAT20 refusal record, 2026-11-02 15:04:41 UTC start, blob `2a6e68a3`). Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data/california_housing_test.csv'`. The suite cut the run copy right after the refusing cell `bioclip2_biodiversity-21`, dropping 19 cells (9 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `f22008e1d9e124e8d6c58f6f2ece18eba5150ac60dc9bfacab4db2724e80c657` (Git blob `4118d4c1`), equal to the summary's `run_copy_sha256`. Its 10 code cells were logged in order by `exec.log`; the earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no Python stack trace (its traceback is the single refusal line), and its output holds exactly one `Refused:` line:

```text
Refused: california_housing_test.csv: CSV header ['longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms', 'population', 'households', 'median_income', 'median_house_value'] is missing required column(s) ['id', 'image', 'label']. Fix the file, then select this cell and choose Runtime → Run after.
```

This run says nothing about the 19 cut cells, which did not run in it. Session `suite-bioclip2-12ef835-4b68`, wall 146 s. Retained evidence: [`execution-evidence/2026-11-02-12ef835-refusal/`](execution-evidence/2026-11-02-12ef835-refusal/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`, where present) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-11-02-12ef835/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `bioclip2_biodiversity_colab_12ef835_colab-cli-t4_default.ipynb` | `9dfdde12f748dedbed428370d0f41b7c580597e267cdbbda05682e50c781dd67` | `9dfdde12f748dedbed428370d0f41b7c580597e267cdbbda05682e50c781dd67` (unchanged, no local path) |
| `exec.log` | `7de6c7eaa71a484aac9bb1da8685bb1dffb3090cd38187fcb37792c94d09dcff` | `d6b44d552c69dc27fa34786ed52da96335134becd6b6f65c4d98f8cbc8fe572e` (2 local-path replacements) |
| `run_summary.json` | `e176696c68275693b352473ae8d91bc28636e5f3df54bdfd532cecbbd475046f` | `e176696c68275693b352473ae8d91bc28636e5f3df54bdfd532cecbbd475046f` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-11-02-12ef835-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `bioclip2_biodiversity_colab_12ef835_colab-cli-t4_refusal.ipynb` | `2a28fd5eab516acb5185cabb6c4ed44723bff4141f074e6caa29b229272c222d` | `2a28fd5eab516acb5185cabb6c4ed44723bff4141f074e6caa29b229272c222d` (unchanged, no local path) |
| `exec.log` | `a8cf1ada1e0d45b9c37c1d90668bfaefe367e558e28ae568cb521632fae55453` | `a3986163decca27e612f0435f61ee2d531db2d62eb933035804c535a608ee7de` (2 local-path replacements) |
| `run_summary.json` | `2ca7ef5a5f7f38256b82fc1a67c3bd423e8f6984f421e23ea4749c5397fb507e` | `2ca7ef5a5f7f38256b82fc1a67c3bd423e8f6984f421e23ea4749c5397fb507e` (unchanged, no local path) |
| `run_copy.ipynb` | `f22008e1d9e124e8d6c58f6f2ece18eba5150ac60dc9bfacab4db2724e80c657` | `f22008e1d9e124e8d6c58f6f2ece18eba5150ac60dc9bfacab4db2724e80c657` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

## Review fixes — `bioclip2_biodiversity_colab.ipynb` (review 2026-10-02, PR #10)

The review (`docs/reviews/2026-10-02-notebook-review/bioclip2_biodiversity_colab_Review.md`) found 5 Major and 6
Minor findings. All are fixed in the generator, the template and the package; the notebook is regenerated. Tests:
`tests/test_bioclip2_biodiversity_colab_review_fixes.py`.

| Finding | Fix | Evidence |
|---|---|---|
| BIO-M1 restart after the in-kernel install; two-pass run recorded as a `Run all` PASS | `tools/build_notebook.py` /2.1 with the fleet uv isolated runtime (pinned uv 0.12.15 wheel by size and SHA-256, managed CPython 3.12.12, hash lock `tutorials/requirements-colab.lock.txt` compiled from `pyproject.toml`, `--require-hashes --only-binary :all:`, one persistent worker); records above corrected; Linux x86_64 only | Validator and tests; the Linux install path was not executed locally — a one-pass hosted run is still required |
| BIO-M2 the head could not move at 1e-4 | `head_selection.py` (`select_head`, `fit_head`, `head_change`): the capstone's BC-M1 procedure — grid 1e-4 / 1e-3 / 1e-2, 20 epochs, validation cross-entropy selects (rate, epoch), epoch 0 eligible, displacement and agreement reported; lessons that relied on the immobile head rewritten. `pipeline.py` is unchanged because the capstone carries it byte for byte | Local real-weights check above; synthetic `fit_head` test (torch) |
| BIO-M3 folder BYOD joined the relative root twice | `load_byod_dataset` stores paths relative to the label root | Relative-directory test (fails on `2def984`); local BYOD 4 × 7 run |
| BIO-M4 stated BYOD limits differed from enforced ones; stale second upload; extra prompt keys; MPO; enclosing folder; cancelled upload | `split_dataset` refuses a class that leaves < 3 training records and names `minimum_records_per_class`; `work/byod` emptied per upload; exact prompt keys; MPO refused with the conversion; one enclosing folder accepted; upload guards | Section 4 executed verbatim in tests and in the local matrix above |
| BIO-M5 guided layer absent; infrastructure unlabelled | Audience, input → model → output, how to use, roadmap, observable objectives, predictions, what to notice, worked answers, Section 13 activity, troubleshooting, glossary, conclusion; Sections 1–3 labelled, carried code collapsed | Validator guided-layer markers |
| BIO-m1 string-prefix zip guard | Root check with `is_relative_to`, symlink refusal, 20,000-member / 2 GB cap, all before writing | Tests and local matrix |
| BIO-m2 user photos in a "sample" CSV, overwritten camera names, EXIF | BYOD data to `outputs/byod/` (replaced per upload), collision-safe names, EXIF GPS warning | Tests; local BYOD run (28 files, CSV reloads). EXIF orientation is not applied (`pipeline.py` unchanged) |
| BIO-m3 experiments without rerun ranges; stale sample prose | Each experiment names its field and **Run after** range; `PROMPT_TEMPLATE` field; result-dependent prose phrased as the default sample run | Validator stale-text list |
| BIO-m4 timings without an environment | Every figure names its environment or is labelled an estimate | Source inspection |
| BIO-m5 doubled braces | Single braces | Validator |
| BIO-m6 Colab-only BYOD; prompts not a field | `BYOD_PATH` field (zip, folder or table) without `google.colab`; `BYOD_CLASS_PROMPTS` JSON string field | Tests |

Suggestions BIO-S1..S4 are not addressed as such; S1 (spec 2.2) came with the generator update.


## Philippine biodiversity capstone — review fixes, hosted-run fixes and hosted default-path run, revisions 0.2.0- to 0.2.2-candidate (2026-09-28)

Scope: `tutorials/DIMER_Philippine_Biodiversity_Field_Survey_Capstone.ipynb`, a separate notebook
with its own evidence; nothing in this section changes the original tutorial's record above.
The review of PR head `771551b` (notebook blob `355f4e3f`) was a source inspection of an
unexecuted notebook. It is archived with its probes and a per-finding fix report in
`reviews/2026-09-28-notebook-review/`.

| Finding | Severity | Fix | Regression test (`tests/test_capstone_review_fixes.py`) |
|---|---|---|---|
| BC-M1 head effectively equals zero-shot (lr 1e-4 × 80 steps on scale-100 weights) | Major | Predeclared grid 1e-4/1e-3/1e-2; validation selects rate and epoch; displacement and zero-shot agreement exported and shown | `test_head_learning_rate_grid_is_predeclared`, `test_head_can_leave_zero_shot_when_validation_supports_it`, `test_adapt_head_reports_selection_and_distance_from_zero_shot`, `test_notebook_explains_rate_selection_and_shows_head_record` |
| BC-M2 SigLIP 2 text not lowercased, not padded to 64 tokens | Major | Documented convention applied and asserted; `siglip_preprocessing.json` | `test_siglip_stage_uses_documented_lowercase_64_token_text` |
| BC-M3 macro-F1 bootstrap counts an absent species as F1 = 0 | Major | Species-stratified record bootstrap; observer-cluster interval removed | `test_perfect_classifier_has_degenerate_macro_f1_interval`, `test_exported_intervals_are_species_stratified` |
| BC-m1 runtime/resources hidden, total understated | Minor | Bootstrap timings, dataset download, `runtime_summary.csv` displayed | `test_runtime_summary_reports_bootstrap_downloads_and_stages`, `test_notebook_records_bootstrap_timing_and_renders_runtime` |
| BC-m2 archive checks missing from the record | Minor | `verify_archive` (CRC, digests, paths, exclusions, metric recomputation) shown in §11 | `test_archive_verification_is_real_and_displayed` |
| BC-m3 parity across different batch compositions | Minor | Same-batch repeat; reload probe embedded as one batch; cross-batch difference recorded | `test_repeat_and_reload_probe_use_matching_batches`, `test_reload_expectation_comes_from_the_matched_batch` |
| BC-m4 threshold activity offsets ±0.1, 4-decimal display | Minor | Adjacent validation candidates; 10-significant-digit thresholds; accepted counts | `test_activity_uses_adjacent_validation_candidates` |
| BC-m5 error-panel categories unlabelled, dropped silently | Minor | Named categories, fallback selection, `error_panel.csv` | `test_error_panel_names_categories_and_falls_back`, `test_error_panel_annotations_and_csv` |
| BC-m6 observer concentration undisclosed | Minor | `observer_roles.csv`; manifest-computed prose | `test_observer_concentration_and_audit_from_frozen_manifest`, `test_learner_text_discloses_concentration_taxonomy_and_location_limits` |
| BC-m7 audit display incomplete; crop not shown | Minor | `dataset_audit.csv`, crop boxes on the contact sheet, crop limitations surfaced | same two tests as BC-m6 |
| BC-m8 §16 statements; subspecies record undisclosed in the notebook | Minor | Location, reconstruction and counting statements; subspecies disclosure | `test_learner_text_discloses_concentration_taxonomy_and_location_limits` |
| BC-m9 probes shown for the head only | Minor | All eight systems listed per probe | `test_probes_listed_for_every_system` |
| BC-m10 `FileLink` downloads | Minor | Files-panel paths; optional `DOWNLOAD_RESULTS` | `test_no_filelink_objectives_listed_and_revision_consistent` |
| BC-m11 majority top-2 is a tie-break artefact | Minor | Reported as undefined; parity check updated | `test_majority_top2_is_undefined_and_parity_still_holds` |
| BC-m12 risk plot doubles back; `tab10` palette | Minor | Sorted rows, separate canonical marker, Okabe-Ito palette | `test_risk_rows_sorted_and_palette_colour_blind_safe` |
| BC-m13 objectives not listed; head config not shown | Minor | Nine objectives in §1; `head_training.json` shown | `test_no_filelink_objectives_listed_and_revision_consistent`, `test_notebook_explains_rate_selection_and_shows_head_record` |
| BC-m14 specification drift | Minor | Disk and BYOD-group deviations were already recorded in `biodiversity-capstone.md`; folder-map and learning-rate deviations added | documentation only |
| BC-m15 BYOD re-download, enclosing folder, bad CSV | Minor | Snapshot hard links; enclosing folder accepted; actionable CSV/layout errors | `test_byod_accepts_one_enclosing_folder_and_explains_bad_csv` |

Suggestions: BC-S1 (post-release subset) is implemented as a descriptive audit row, and BC-S3
(network hosts) in §2. BC-S2 (verify the synthetic blank by decoded pixels) and BC-S4 (branch
Colab badge) are not implemented: the blank's byte digest is part of the frozen manifest, and
the badge must point at `main` once merged.

Offline evidence for this revision (2026-09-28, Windows, CPython 3.12.14, CPU torch 2.13.0,
numpy 2.5.3, Pillow 12.3.0): 99 tests pass; with PyTorch hidden, as in CI, 94 pass and 5 skip;
the 22 new tests all fail on `771551b`. Ruff, `validate_release_assets.py` and both generator
parity checks pass. No model weights, SigLIP tokenizer or iNaturalist photograph was loaded,
so none of the fixes has been observed with real models. The learning-rate grid in
particular has been exercised only on synthetic features.

### Maintainer-supplied Colab execution of revision 0.2.0-candidate — 2026-09-28

| Item | Value |
|---|---|
| File | `execution-evidence/2026-09-28/DIMER_Philippine_Biodiversity_Field_Survey_Capstone_0.2.0-candidate.ipynb`, copied byte for byte |
| SHA-256 | `3189f3e009a419ca06c629cd7786265b4f838de16e8082b9162e8d34b2d1d081` (454,876 bytes) |
| Source match | All 36 cells have the same ids and sources as notebook blob `9774379b` at `5131aa2`; no form parameter was changed |
| Runtime | Google Colab, Tesla T4 (printed by the preflight cell); notebook metadata `accelerator: GPU`, `gpuType: T4` |
| Executed | Code cells 1–4 in order (execution counts 1–4): preflight, carrier verification ("Embedded implementation, dependencies and manifests verified."), environment bootstrap, then §3 |
| Result | **FAILED in the first stage.** `run_stage('prepare')` exited 1 because `import matplotlib` raised `ValueError: Key backend: 'module://matplotlib_inline.backend_inline' is not a valid value`. The remaining 10 code cells did not run; no metrics were produced. |
| Cause | Colab exports `MPLBACKEND=module://matplotlib_inline.backend_inline`; the bootstrap copied the kernel environment into every stage process, and the isolated environment has no matplotlib-inline. The same code is present at `771551b`, so the defect predates the review fixes. |
| Positive evidence | The bootstrap cell completed without error, and its `check=True` probe (`assert torch.cuda.is_available()` inside the isolated environment) passed. The locked CUDA 13 torch wheels therefore installed and saw the T4 on this Colab image. Versions were not captured, because the probe's output went to the process stream, not the notebook. |
| Evidence boundary | Saved outputs were inspected; execution was not independently repeated. |
| Fixed in | revision 0.2.1-candidate: stage processes force `MPLBACKEND=Agg` (in the bootstrap environment and in `capstone.py` before `import matplotlib`) and drop `PYTHONPATH`, `PYTHONHOME` and `PYTHONSTARTUP`. The bootstrap now prints progress and the Python, torch, CUDA and GPU it verified. Tests: `tests/test_capstone_hosted_run_fixes.py` (4 tests; the two behavioural ones fail on `5131aa2`). |
| Open | Everything from §3 onward, i.e. the whole evidence list below. |

### Maintainer-supplied Colab execution of revision 0.2.1-candidate — 2026-09-28

| Item | Value |
|---|---|
| File | `execution-evidence/2026-09-28/DIMER_Philippine_Biodiversity_Field_Survey_Capstone_0.2.1-candidate.ipynb`, copied byte for byte |
| SHA-256 | `92fcfab72b5a609d84b2570a64af62d0b8e41d1532e26675a96e0eb0917d792e` (457,070 bytes) |
| Source match | All 36 cells have the same ids and sources as notebook blob `26f290f3` at `ebaed9e`; no form parameter was changed |
| Runtime | Google Colab, Tesla T4. The bootstrap printed: Python 3.12.12, torch 2.11.0+cu130, CUDA 13.0, GPU Tesla T4. Environment ready in 69 s (uv 1 s, venv 2 s, install 63 s). |
| Executed | Code cells 1–4 in order (execution counts 1–4) |
| Result | **FAILED in `prepare`** with `ValueError: Photo size/hash mismatch: blank-control`. The remaining 10 code cells did not run; no metrics were produced. |
| What passed first | The 0.2.1 environment fix worked: `capstone.py` imported, and `prepare` validated the manifest and exclusions. `validate_images` checks records before probes, and the blank control is the last probe, so all 60 iNaturalist photographs (56 canonical, 4 probes) were downloaded and passed the size, SHA-256, decode, dimension, GPS-EXIF, duplicate-pixel and dHash checks on Colab before the failure. |
| Cause | The synthetic blank control is generated at runtime by encoding a constant 224 × 224 PNG. Its manifest byte digest came from the freezing machine's encoder (reproducible there with zlib-ng at level 6), and the Pillow wheel on Colab encoded different bytes. The 2026-09-28 review had flagged this as suggestion BC-S2. |
| Evidence boundary | Saved outputs were inspected; execution was not independently repeated. |
| Fixed in | revision 0.2.2-candidate: synthetic probes are verified by the SHA-256 of their decoded pixels (`verify_cached`), and later stages re-verify the cache the same way. Photographs keep byte-exact verification. The frozen manifest is unchanged. Tests: three added to `tests/test_capstone_hosted_run_fixes.py`. |

Offline check of the full stage chain for 0.2.2-candidate (not hosted evidence): the carried
`capstone.py` ran all nine stages, the threshold activity at `lower` and `higher`, the
fresh-process reload and the report. Each stage ran in its own process with Colab's
`MPLBACKEND` set. The inputs were a synthetic photo cache (random images with the manifest's
dimensions; record digests rewritten) and deterministic stub encoders in place of BioCLIP and
SigLIP. The head fit, selection, evaluation, triage, reload parity (max error 0.0) and archive
verification ran unmodified. This is software evidence only.

### Maintainer-supplied Colab execution of revision 0.2.2-candidate — 2026-09-28

| Item | Value |
|---|---|
| File | `execution-evidence/2026-09-28/DIMER_Philippine_Biodiversity_Field_Survey_Capstone_0.2.2-candidate.ipynb`, copied byte for byte |
| SHA-256 | `bfecf50b8db3ae5c5158afdea64448cc5594c7b886ed63037865d0e6eee98398` (9,018,568 bytes) |
| Source match | All 36 cell ids are in order and all sources are identical to notebook blob `fd96c48d` at `f8fc8e3`, except one line Colab inserted at the top of the collapsed carrier cell `code-04`: the comment `# @title`, which adds no code. No form parameter was changed. |
| Runtime | Google Colab, Tesla T4. Isolated Python 3.12.12, torch 2.11.0+cu130, CUDA 13.0. Environment ready in 57 s (install 54 s). Wall clock from the first cell to the report: 287 s. |
| Executed | **All 14 code cells, execution counts 1–14 in order, no errors** (a single Run all). All nine stages completed with receipts. |
| Downloads | 60 photographs (23,918,875 bytes) in 97 s, including validation; SigLIP 2 1,539,456,760 bytes in 21 s; BioCLIP 2 1,710,538,981 bytes in 16 s. The synthetic blank was generated and passed decoded-pixel verification. |
| Peak VRAM / host RAM | SigLIP stage 1.58 GB / 2.49 GB; BioCLIP stage 1.83 GB / 4.27 GB; reload 1.75 GB / 4.25 GB; the head fit ran on CPU (0.70 GB host RAM). |
| Preprocessing | SigLIP labels lowercased, padded to 64 tokens (the stage asserts N × 64 input ids). |
| Head selection (validation only) | lr 0.01 and epoch 20 selected, both the largest values in the grid and the schedule. Validation cross-entropy 0.018 against 0.235 at epoch 0. `head_equals_zero_shot` False. Maximum logit change 3.48; 2 of 44 train and validation predictions differ from zero-shot. |
| Referral policy | The locked threshold of 0.6202 (the smallest validation margin) gives 100% validation coverage at 100% selective accuracy. On test: 12/12 accepted, 0 incorrect accepted. |
| Reload and archive | Fresh process (PID 2790 → 2839); max absolute error 0.0; identical labels and referrals. `results.zip`: 44 members, 65,619 bytes; CRC, digests, paths, exclusions and 8-system metric recomputation all passed. |
| Evidence boundary | Saved outputs were inspected; execution was not independently repeated. |

Held-out test results, 12 photographs from 4 photographers (species-stratified bootstrap, 2,000 draws):

| System | Accuracy | Macro-F1 | Macro-F1 95% interval | Top-2 | Paired difference vs BioCLIP scientific |
|---|---:|---:|---|---:|---:|
| majority | 0.250 | 0.100 | 0.100–0.100 | undefined | −0.750 |
| colour | 0.500 | 0.439 | 0.259–0.617 | 0.917 | −0.500 |
| SigLIP 2, common names | 0.500 | 0.364 | 0.338–0.402 | 0.667 | −0.500 |
| SigLIP 2, scientific names | 0.333 | 0.270 | 0.188–0.351 | 0.500 | −0.667 |
| BioCLIP 2, common names | 0.917 | 0.914 | 0.667–1.000 | 1.000 | −0.083 |
| BioCLIP 2, scientific names (canonical zero-shot) | 1.000 | 1.000 | 1.000–1.000 | 1.000 | 0.000 |
| BioCLIP 2 5-NN | 1.000 | 1.000 | 1.000–1.000 | 1.000 | 0.000 |
| **BioCLIP 2 head (primary)** | **1.000** | **1.000** | 1.000–1.000 | 1.000 | 0.000 |

Validation (12 photographs): SigLIP common 0.750 / 0.652, SigLIP scientific 0.500 / 0.375, BioCLIP
common 1.000 / 1.000, BioCLIP scientific 0.917 / 0.914, 5-NN 1.000 / 1.000, colour 0.417 / 0.411,
majority 0.250 / 0.100 (accuracy / macro-F1). Closed-set probes: the head named Philippine
Pied-Fantail for all five probes. It accepted the flowerpecker (margin 0.911), the butterfly (0.997)
and the snail (0.995), and referred the sparrow (0.195) and the blank control (0.526).

Journeys:

| Journey | Verdict |
|---|---|
| Clean default (Run all, defaults) | **PASS** on this runtime |
| Threshold activity at `lower` / `higher` | Not assessed in this run: only `canonical` was executed. The recorded neighbours are 0 (lower) and 0.999889 (higher). Assessed in the two follow-up runs below. |
| §11 re-run after the activity | Not assessed in this run; assessed below |
| BYOD (grouped or inference-only) | Not assessed in this run (default off) |

Observations for the maintainer, none of which blocks the default path:

1. Test performance is at ceiling for three BioCLIP systems (1.0 with degenerate intervals). This run therefore cannot distinguish the head from zero-shot on test; the head changed only 2 train and validation predictions.
2. The selected learning rate and epoch are the largest in the grid and the schedule, and validation loss was still falling at epoch 20.
3. One creator's name, 呂一起 (Lyu yi-chi), is rendered with missing glyphs in the photo panels (Matplotlib's DejaVu Sans lacks CJK). The romanised name and the licence remain legible, and `attribution.csv` is exact.
4. Each check above applies to this run only; the tiny sample means small changes can move these numbers.

Evidence still required before this capstone can leave Candidate:

1. a fresh Colab T4 **Run all** of the exact 0.2.2-candidate (or later) commit with default settings, recording the notebook
   blob, all 14 code cells, runtime, peak RAM/VRAM and the observed metrics;
2. confirmation in that run that the SigLIP text is 64 tokens, that the selected learning rate
   and epoch and `head_equals_zero_shot` are reported, and that reload parity passes;
3. the threshold activity run at `lower` and `higher` followed by the §11 cell, and at least
   one BYOD run (grouped or inference-only);
4. the maintainer's review of photo attribution and use.

Capstone executions so far: the 0.2.0- and 0.2.1-candidate runs failed in `prepare`, and the 0.2.2-candidate run passed the clean default path. Items 1 and 2 of the list above are met for notebook blob `fd96c48d`. Items 3 and 4 remained open after that run; see the follow-up runs below.

### Maintainer-supplied Colab executions of 0.2.2-candidate at `THRESHOLD_VIEW = lower` and `higher` — 2026-09-28

| Item | `lower` run | `higher` run |
|---|---|---|
| File | `execution-evidence/2026-09-28/DIMER_Philippine_Biodiversity_Field_Survey_Capstone_0.2.2-candidate_threshold-lower.ipynb`, byte for byte | `…_0.2.2-candidate_threshold-higher.ipynb`, byte for byte |
| SHA-256 | `3f8ac6285d6de1dd3601a5ecedfefc8fd573cc32bfa2e52b1e6d966a2ae2a8cb` (9,014,662 bytes) | `bcd545e838d910983bc92f3245c7e2f3729e8b09c837d2a469d2fae016bace29` (10,356,135 bytes) |
| Source match | All 36 cell ids and sources identical to blob `fd96c48d` except Colab's `# @title` line in `code-04` and the single form value in `code-26` | same |
| Form change | `THRESHOLD_VIEW = 'lower'` | `THRESHOLD_VIEW = 'higher'` |
| Executed | All 14 code cells, execution counts 1–14, no errors; §11 (`code-32`) ran after the activity | same |
| Environment | Fresh install: ready after uv 1 s, venv 2 s, install 59 s | Warm runtime: the existing isolated environment was reused (venv 0 s, install 8 s) and verified, so a repeated Run all in a used runtime also passes |
| Activity | Display threshold 0: 12/12 accepted, selective accuracy 1.000, 0 incorrect accepted (same as the locked 0.6202) | Display threshold 0.999889479: 7/12 accepted, selective accuracy 1.000, 5 referred, 0 incorrect accepted |
| Activity is display-only | `display only` True; locked threshold reported as 0.6202107991 in both | same |
| Unchanged results | Every model output is identical to the canonical run: after normalising the run directory and timings, the outputs of cells `code-07` to `code-25` and `code-29` match the canonical run exactly; adapter SHA-256 `3cd707f4…46dd` in all three runs | same |
| §11 after the activity | Fresh-process reload (PID 2036 → 2084) max error 0.0, identical labels and referrals; `results.zip` 44 members, 65,581 bytes, all checks including 8-system metric recomputation passed | Reload PID 3634 → 3683, max error 0.0; `results.zip` 44 members, 65,613 bytes, all checks passed |
| Evidence boundary | Saved outputs were inspected; execution was not independently repeated | same |

The archive sizes differ from the canonical run's 65,619 bytes only because `activity.json` records
the display view. In the `higher` run the activity figure shows referred photographs, and Matplotlib
warned about the three missing CJK glyphs (observation 3 above).

Journeys after these runs:

| Journey | Verdict |
|---|---|
| Clean default (Run all, defaults) | **PASS** (canonical run) |
| Threshold activity at `lower` / `higher` | **PASS**: display-only, official metrics unchanged |
| §11 after the activity | **PASS** in both runs (as part of Run all, after `code-26`) |
| Repeated Run all in a used runtime | **PASS** (`higher` run reused the environment) |
| BYOD (grouped or inference-only) | Not assessed (optional, default off) |

Items 1–3 of the evidence list above are met for blob `fd96c48d`, except the BYOD part of item 3.
Open before the capstone can leave Candidate: one BYOD run and the maintainer's attribution
review (item 4).

### Notebook source layout change (2026-10-02)

The carrier cell `code-04` held all carried files on one 374,826-character line, which can make the Colab editor
unresponsive. The generator now writes each carried string as short concatenated string pieces (longest notebook
line 1,176 characters). Python joins the pieces into the same text, so every carried implementation, dependency and
manifest file is unchanged byte for byte. The only carried value that changes is `source.json`, whose
`generator_sha256` records the edited generator. The notebook blob changes from `fd96c48d` to `9d0097fb`. The hosted
runs above executed blob `fd96c48d`; blob `9d0097fb` was re-run on 2026-10-03 (below).

### Colab CLI execution of revision `5c316dc` (blob `9d0097fb`) — 2026-10-03

| Item | Record |
| --- | --- |
| File | [`execution-evidence/2026-10-03/DIMER_Philippine_Biodiversity_Field_Survey_Capstone_5c316dc_colab-cli-t4.ipynb`](execution-evidence/2026-10-03/DIMER_Philippine_Biodiversity_Field_Survey_Capstone_5c316dc_colab-cli-t4.ipynb), SHA-256 `e24c7137641d8cc559ba2f0ee172ec1543ff4f2b06f0bcf43089423774ca0b28`, byte-for-byte copy of the CLI's output notebook |
| Executor | Google Colab CLI 0.7.4 on a fresh Colab Tesla T4 session, driven by the workspace `colab-cli-serial-test-suite` (`colab new --gpu T4`, `colab exec -f`, `colab stop`). Every code cell ran in order in one kernel; this is not a browser Run all. The CLI does not record `execution_count`, so order is evidenced by its `Executing cell k/14` log |
| Source match | Downloaded from GitHub at `5c316dc`; git blob `9d0097fbe07e` checked before the session was created; every cell equals the PR head |
| Result | **PASSED**: 14/14 code cells, no error output; wall 236.6 s (notebook clock 226.3 s; stages 152.1 s) |
| Equivalence | Compared with the 2026-09-28 default run of blob `fd96c48d` (`0.2.2-candidate`): 12 of 14 code-cell outputs are identical after removing paths and timings; the other two differ only in timings, process ids and the results bundle size (65,612 vs 65,619 bytes). The carrier split changed no runtime behaviour |
| Boundary | Saved outputs were inspected. The threshold activity variants, BYOD and the Files-panel download were not exercised. Status remains **Candidate** |

### Colab CLI execution of revision `37005ff` (blob `752bfa8f`) — 2026-10-12

| Item | Record |
| --- | --- |
| File | [`execution-evidence/2026-10-12/DIMER_Philippine_Biodiversity_Field_Survey_Capstone_37005ff_colab-cli-t4.ipynb`](execution-evidence/2026-10-12/DIMER_Philippine_Biodiversity_Field_Survey_Capstone_37005ff_colab-cli-t4.ipynb), SHA-256 `5e29aaa07ecfb127632862c0fd86df51f398120bde31457ea500857d5e39c20e` (9,126,185 bytes), byte-for-byte copy of the CLI's output notebook |
| Executor | Colab CLI 0.7.4, fresh Colab Tesla T4 session (`suite-bioclip2-37005ff-0f66`), driven by the workspace `colab-cli-serial-test-suite` (`colab new --gpu T4`, `colab exec -f`, `colab stop`; session stopped after the run). Every code cell ran in order in one kernel; this is CLI sequential execution, not a browser Run all. The CLI records no `execution_count`, so order is evidenced by its `Executing cell k/14` log |
| Source match | Downloaded from GitHub at `37005ff`; git blob `752bfa8f149a` checked before the session was created; all 36 cell ids and sources equal the PR head |
| Result | **PASSED**: 14/14 code cells, no error output; wall 333.6 s (notebook clock 295.0 s; stages 225.9 s; the dataset download took 95.8 s against 32.9 s on 2026-10-03). All nine stages report `complete`; selected learning rate 0.01 at epoch 20, head not equal to zero-shot; BioCLIP head test accuracy and macro-F1 1.000 (n = 12); reload max absolute error 0.0, prediction and metric parity True, adapter SHA-256 `3cd707f4…46dd` as in every earlier run; `results.zip` 44 members, 66,299 bytes |
| Equivalence | Compared with the 2026-10-03 run of `5c316dc` (blob `9d0097fb`) after removing the run directory, timings and process ids: 11 of 14 code-cell outputs are identical. In `code-22` the metrics table gains the bootstrap-degenerate flags and Wilson interval columns; every existing column is equal. In `code-32` the conclusion is now prefilled from this run's values and `results.zip` grows from 65,612 to 66,299 bytes. `code-07` differs only in a timing. The §6 PCA figure was not compared (it now plots only train and validation points). Every difference is one the 2026-10-12 fixes introduce |
| Boundary | Saved outputs were inspected. The threshold activity variants, BYOD, forms, uploads and the Files-panel download were not exercised. Status remains **Candidate** |
| Scope | **This run covers the previous design only.** After it, the owner decided BIO-M2 = B (a capacity-matched general comparator, `google/siglip2-large-patch16-256` at revision `787800c8`, Apache-2.0, added as `siglip_large_common` / `siglip_large_scientific`) and BIO-m2/CX8 = B (no per-class minimum for inference-only BYOD, with a no-performance-claims notice). Those changes alter the notebook blob, the system count, the downloads and the disk requirement, so the next revision needs its own hosted run; this record is not evidence for it |

### Colab CLI execution of revision `9b65b0c` (blob `aa23446f`) — 2026-10-13

| Item | Record |
| --- | --- |
| File | [`execution-evidence/2026-10-13/DIMER_Philippine_Biodiversity_Field_Survey_Capstone_9b65b0c_colab-cli-t4.ipynb`](execution-evidence/2026-10-13/DIMER_Philippine_Biodiversity_Field_Survey_Capstone_9b65b0c_colab-cli-t4.ipynb), SHA-256 `f8feb97d5ef3b17fa6e41ac4dbf150315f39f2606060b4ae8f14b74dd3a4da14` (9,302,293 bytes), byte-for-byte copy of the CLI's output notebook |
| Executor | Colab CLI 0.7.4, fresh Colab Tesla T4 session (`suite-bioclip2-9b65b0c-0f66`, started 2026-10-13 14:38:46 UTC), driven by the workspace `colab-cli-serial-test-suite` (`colab new --gpu T4`, `colab exec -f`, `colab stop`; session stopped after the run). Every code cell ran in order in one kernel; this is CLI sequential execution, not a browser Run all. The CLI records no `execution_count`, so order is evidenced by its `Executing cell k/14` log. An earlier attempt the same day lost its connection before any cell ran and is not evidence |
| Source match | Downloaded from GitHub at `9b65b0c`; git blob `aa23446f7e8f` checked before the session was created; all 36 cell ids and sources equal the PR head |
| Result | **PASSED**: 14/14 code cells, no error output; wall 336.0 s (notebook clock 322.0 s; stages 236.9 s). All nine stages report `complete` (`siglip-zero-shot` 5 products, `evaluate` 18). The SigLIP 2 large checkpoint was downloaded on the fresh VM (3,564,860,511 bytes, 36.7 s) and scored: validation accuracy / macro-F1 `siglip_large_common` 0.9167 / 0.9143, `siglip_large_scientific` 0.7500 / 0.7375; test 0.6667 / 0.6310 and 0.6667 / 0.6500 (n = 12, paired difference vs `bioclip_scientific` −0.3333 each). The report recomputed 10 systems. Selected learning rate 0.01 at epoch 20, head not equal to zero-shot; BioCLIP head test accuracy and macro-F1 1.000; locked threshold 0.6202107991; reload max absolute error 0.0, identical labels and referrals; `results.zip` 45 members, 70,475 bytes |
| Equivalence | Compared with the 2026-10-12 run of `37005ff` (blob `752bfa8f`) after removing the run directory, timings and process ids: 9 of 14 code-cell outputs are identical, and every value of the eight earlier systems is equal. The differences are the added `siglip_large_common` / `siglip_large_scientific` rows (validation, test, per-class, confusion figures, probe predictions), the stage product counts (4 → 5, 16 → 18), the report's system count (8 → 10), the `siglip_large` download row, the results bundle (44 → 45 members, 66,299 → 70,475 bytes) and the conclusion wording that names the capacity-matched checkpoint. Each follows from the owner decision BIO-M2 = B in `9b65b0c` |
| Boundary | Saved outputs were inspected. The threshold activity variants, BYOD (so the BIO-m2/CX8 inference-only notice), forms, uploads and the Files-panel download were not exercised. Status remains **Candidate** |

### Colab CLI execution of revision `e574fa9` (blob `aef04fc6`) — 2026-12-08

| Item | Record |
| --- | --- |
| Files | `docs/execution-evidence/2026-12-08-e574fa9/`, SHA-256 captured → committed: `DIMER_Philippine_Biodiversity_Field_Survey_Capstone_e574fa9_colab-cli-t4.ipynb` `59d19ec1bdc4ebc2f1c8512cd984ecbed786e37efcd68b1695706c72f0676e78` → unchanged (no local path; equal to `run_summary.json` `executed_sha256`); `exec.log` `b59f1a6c7bed497ad3658a72bc0adb726db1910e6ebd829f893d313c230bb1a4` → `0249659ba0765aa4e86b1d1ca8def961392ace96dc31c9dda41ad69c0b3dd67a` (2 local-path replacements); `run_summary.json` `0a6f595d548739d5ee111dab49053242f5eec87347aa3be3e0f4e8a5603aeb30` → unchanged (no local path) |
| Executor | Colab CLI 0.8.0, fresh Colab Tesla T4 session (`suite-bioclip2-e574fa9-0f66`, started 2026-12-08 06:20:07 UTC), driven by the workspace `colab-cli-serial-test-suite`; the branch was unpushed, so the suite was fed the committed bytes from `git cat-file` and its Git-blob check passed. CLI sequential execution in one kernel, not a browser Run all; the CLI records no `execution_count`, so order is evidenced by `exec.log` (14/14, sequential and complete); VM released |
| Revision | `e574fa913d849a9309fc0be514e8aa470b5218c4` on branch `deps/transformers-5.20.2` (not yet on `main`): the capstone lock moved to transformers 5.20.2 and huggingface-hub 1.32.0 (`6757271`) and the notebook was regenerated (`e574fa9`); notebook blob `aef04fc6e84861cfb714f6d22b1ca5e29bec26db` |
| Result | **PASSED**: 14/14 code cells, no error output, exit 0, 323.9 s; all nine stages report `complete` |
| Equivalence | Compared with the 2026-10-13 run of `9b65b0c` (blob `aa23446f`), difflib on normalised printed lines (run directory, timings and process ids removed) and on the displayed tables: every validation and test accuracy / macro-F1 of the ten systems, the selected learning rate 0.01, the locked threshold 0.6202107991, the BioCLIP head's 12/12 test labels, the reload check (max absolute error 0.0) and the 45-member `results.zip` are equal to the 2026-10-13 run of `aa23446f`; the refusal-probe probabilities differ in the third or fourth significant digit (for example the BioCLIP head on the snail probe 0.9954 → 0.9946) with every predicted label equal, and `results.zip` is 70,475 → 70,462 bytes. The blob `e9a3e55b` (`main` at `12ef835`) between the two has no hosted run |
| Boundary | The threshold activity variants, BYOD (so the BIO-m2/CX8 inference-only notice), forms, uploads and the Files-panel download were not exercised. Status remains **Candidate** |

## Current status

The current blob `2a6e68a3` (`main` at `12ef835`, after the 2026-11 lock upgrades) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-02; 19 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-02; `USE_BYOD=True;BYOD_PATH=/content/sample_data/california_housing_test.csv`: exactly one `Refused:` line at cell `bioclip2_biodiversity-21`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `1f412af6`, are history for it (REL14). Remaining gates for this blob: REL12 (a hosted BYOD run with one accepted and one refused input), REL2 (a browser run of the interactive journeys), the `TRAINABLE_BLOCKS = 1` experiment on a hosted runtime and an explicit maintainer decision. The transformers 5.20.2 rollout did not change this notebook: its blob `2a6e68a3` is the same on `deps/transformers-5.20.2` (`e574fa9`) and its lock `tutorials/requirements-colab.lock.txt` has no transformers pin, so it was not run again.

Capstone: the current blob of `tutorials/DIMER_Philippine_Biodiversity_Field_Survey_Capstone.ipynb` is `aef04fc6` (`e574fa9` on branch `deps/transformers-5.20.2`, the capstone lock with transformers 5.20.2 and huggingface-hub 1.32.0; not yet on `main`). Its default path passed on a hosted Colab Tesla T4 on 2026-12-08 (Colab CLI 0.8.0 `colab exec -f`, not a browser `Run all`; 14/14 code cells, 0 errors, 323.9 s), with every metric equal to the 2026-10-13 run of `aa23446f`. The `main` blob `e9a3e55b` has no hosted run, and the capstone runs of earlier blobs, the latest being `aa23446f` on 2026-10-13, are history (REL14). One BYOD run and the maintainer's attribution review stay open for the capstone. History (REL14): on 2026-11-02 the current capstone blob was `e9a3e55b` (`main` at `12ef835`, after the 2026-11 lock upgrades), with no hosted run.

**History (REL14). Tier C wording revision (2026-10-25, PR #13 head `b03f054`).** The generator now adds the pretraining-overlap statement (DAT9), a narrower Interpretation claim, run-labelled numbers (REL13), the use notice, `notebook_kind`, IEEE references and the DIMER Notebook Specification 2.5 declaration. Default-path code is unchanged; the notebook blob of that revision is `eb865f8f` (`eb865f8fe9a9be626069aec9ba89edc393ef29de`). It completed the default path in **one pass, with no restart and 0 errors**, on a fresh Colab Tesla T4 session on 2026-10-25 (Colab CLI sequential execution, 19/19 code cells, 161.5 s; evidence in `docs/execution-evidence/2026-10-25-colab-t4/`), with every metric equal to the 2026-10-03 run. That run covers the default path (with the Section 13 activity at its default) only. The DAT20 refusal fix (2026-10-26, code commit `d83e12e`) produced the blob `1f412af6` (the current blob on 2026-10-26; history since the 2026-11 lock upgrades): the runs of `eb865f8f` are history for it (REL14), and on 2026-10-26 its default path (19/19 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/content/sample_data/california_housing_test.csv'`: exactly one `Refused:` line at cell `bioclip2_biodiversity-21`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI sequential execution, not a browser `Run all`; see "Recorded executions" in `docs/release-verification.md`). Remaining gates then were REL12 (a hosted BYOD run with one accepted and one refused input) and REL2 (a browser run of the interactive journeys). Still open then as well: the `TRAINABLE_BLOCKS = 1` experiment on a hosted runtime and an explicit maintainer decision. The runs described next are of earlier blobs and are history (REL14).

`tutorials/bioclip2_biodiversity_colab.ipynb` at commit `bcce1a8` / notebook blob `5226299a` passed static checks
(generator `--check` OK) and completed the default path in **one pass, with no restart and 0 errors**, on a fresh
Colab Tesla T4 session on 2026-10-03 (Colab CLI sequential execution; evidence in
`docs/execution-evidence/2026-10-03-colab-t4/`). The 2026-09-18 Kaggle run of `22f2854` / `60e7655f` needed a manual
restart and is not promotion evidence (BIO-M1). The repository remains **Candidate**. Still open before promotion:
step 6 of the procedure (a BYOD positive run, at least one BYOD rejection, and the `TRAINABLE_BLOCKS = 1` experiment
on a hosted runtime) and an explicit maintainer decision; a later code or notebook change requires qualification of
the new exact revision.
