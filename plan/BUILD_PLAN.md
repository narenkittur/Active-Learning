# BUILD PLAN — Failure-Mode-Aware Active Learning (Advanced Algorithms)

> Build **one module at a time**, in order. Each module lists its goal, dependencies, files, spec, tasks, tests and a "Done when" check. Finish the check, run `pytest`, tick the module off in the [status table](#module-status), and only then start the next module.
> Do not start the full experiment grid until Module 8.

---

## Part A — Project-wide context

### A.1 Summary

We formalise active-learning batch selection as **budgeted monotone submodular maximisation** and solve it with greedy algorithms that have provable guarantees. The objective rewards images that are (a) uncertain and (b) cover the *failure patterns* of the model, meaning images whose predictions become unstable under brightness, blur and occlusion perturbations. We prove a (1 − 1/e) guarantee, implement naive, lazy and stochastic greedy, and measure their empirical approximation ratio against the exact optimum and their runtime scaling. We then test the method in an active-learning loop on PlantVillage tomato leaf-disease images against five baselines.

**The algorithm is the subject; agricultural active learning is the application.**

### A.2 Hypothesis (state this in the report)

At an equal labelling budget, the full method achieves a higher area under the learning curve (accuracy on the `test_mixed` set) than random, random + corruption augmentation, uncertainty, core-set and instability top-k, averaged over 3 seeds. A negative result, reported clearly, is still a valid result.

### A.3 Repository layout

```
repo/
  CLAUDE.md
  plan/BUILD_PLAN.md
  requirements.txt
  configs/default.yaml
  configs/tiny.yaml       # local end-to-end checks (Module 4)
  src/
    utils/
      config.py           # YAML loader, resolves alpha: auto
      seed.py             # seeded rng / torch generator helpers
    data/
      prepare.py          # download → filter tomato → resize → splits → save npy + manifest
      corruptions.py      # deterministic corruption functions (seeded)
      datasets.py         # torch Dataset that applies corruptions from the manifest on load
      oracle.py           # holds pool labels; the ONLY way to read them
    model/
      net.py              # ResNet18 builder (freeze policy)
      train.py            # train/eval functions
    scoring/
      scores.py           # probs, entropy U(x), instability w(x), embeddings e(x)
    selection/
      objective.py        # facility-location objective + marginal gains
      greedy.py           # naive, lazy, stochastic greedy
      exact.py            # brute-force optimum (small instances)
      baselines.py        # random, uncertainty, instability top-k, core-set
    al_loop.py            # one (strategy, seed) active-learning run, resumable
    exp_approx.py         # greedy vs optimum experiment (CPU)
    exp_runtime.py        # runtime scaling experiment (CPU)
    analyze.py            # plots + tables from results CSVs
  tests/
    test_corruptions.py
    test_oracle.py
    test_objective.py
    test_greedy.py
    test_baselines.py
  notebooks/
    colab_runner.ipynb    # thin: clone, pip install, copy data, call scripts
  data/                   # gitignored
  results/                # gitignored; on Colab this points to Drive
```

`requirements.txt` (pin exact versions once it works): `torch torchvision numpy scipy scikit-learn pandas matplotlib pyyaml tqdm pillow opencv-python-headless pytest`

### A.4 Default config (`configs/default.yaml`)

```yaml
data:
  crop: tomato
  img_size: 224
  initial_per_class: 10
  pool_size: 3000
  test_size: 1000
  corrupt_fraction: 0.4
  split_seed: 0
model:
  arch: resnet18
  freeze: layer4        # 'all' for laptop debugging
  epochs: 15
  batch_size: 64
  lr_fc: 1.0e-3
  lr_layer4: 1.0e-4
  weight_decay: 1.0e-4
  corruption_aug_p: 0.5
  min_steps: 150        # minimum optimiser steps per round; fixed by Colab calibration (Module 8)
al:
  rounds: 5
  budget_per_round: 100
  seeds: [0, 1, 2]
  pool_limit: null      # fixed random pool subset (tiny config only)
eval:
  test_limit: null      # fixed random test subset (tiny config only)
selection:
  alpha: equal_potential  # per-round rule (Module 5 decision); 'inv_budget' = 1/B as originally planned
  center: true          # centre embeddings before similarity (Module 5 decision)
  beta: 1.0
  greedy: lazy
  stochastic_eps: 0.1
paths:
  data_dir: data
  results_dir: results
```

### A.5 Coding rules (apply to every module)

- Write the tests for a module alongside its code and run `pytest` before moving on.
- Selection code (`src/selection/`) is pure NumPy. Arrays go in and indices come out, with no torch, no labels and no file I/O.
- Every randomised function takes an explicit `seed` or `rng` argument. No global random state.
- Never run the full grid locally. Use the tiny config (Module 4) for local end-to-end checks.
- Do not change splits, corruption parameters or training hyperparameters per strategy.
- Use `pathlib` so the code runs on both Windows (laptop) and Linux (Colab).

### A.6 Strategies compared in the active-learning loop

| # | Strategy | Selector | Corruption aug | Built in |
|---|---|---|---|---|
| 1 | `random` | A7 | no | Module 4 |
| 2 | `random_aug` | A7 | **yes** | Module 4 |
| 3 | `uncertainty` | A6 (U only; = the α-only ablation) | no | Module 4 |
| 4 | `coreset` | A5 | no | Module 4 |
| 5 | `instability_topk` | A6 (w only; no coverage term) | no | Module 4 |
| 6 | `full` | A2 lazy greedy on f | no | Module 6 |
| P1 | `full_aug` | A2 on f | **yes**: tests "selection helps on top of augmentation" | Module 10 |
| P1 | `coverage_only` | A2 with α = 0 | no | Module 10 |

The demo shows 1, 2, 5 and 6. The report shows all of them.

### A.7 Cut list (drop in this order if short on time)

1. β/α sweep and ILP cross-check
2. `coverage_only`
3. `full_aug`
4. `test_motion` (keep `test_noise`)
5. Stochastic greedy (keep naive + lazy)

**Never cut:** the brute-force optimum comparison, `instability_topk` vs `full`, `random_aug`, the proofs.

### A.8 Key references

- Nemhauser, Wolsey & Fisher (1978): greedy (1 − 1/e) for monotone submodular maximisation.
- Minoux (1978): accelerated (lazy) greedy.
- Mirzasoleiman et al. (2015): "Lazier than lazy greedy" (stochastic greedy).
- Feige (1998): threshold of ln n for set cover / hardness of max coverage.
- Sener & Savarese (2018): core-set approach to active learning.
- Hendrycks & Dietterich (2019): ImageNet-C corruption benchmark (inspiration for the corruption design).

---

## Part B — Modules

### Module status

| # | Module | Depends on | Runs on | Status |
|---|---|---|---|---|
| 0 | Foundations | — | laptop | ☑ |
| 1 | Data pipeline | 0 | laptop | ☑ |
| 2 | Model and training | 1 | laptop | ☑ |
| 3 | Scoring | 2 | laptop | ☑ |
| 4 | Baselines and active-learning loop | 3 | laptop | ☑ |
| 5 | Objective and naive greedy | 0 | laptop | ☑ |
| 6 | Lazy greedy, stochastic greedy, exact optimum | 5 | laptop | ☑ |
| 7 | Algorithm experiments | 6 (+ 3 for real scores) | laptop | ☑ |
| 8 | Colab experiment grid | 4, 6, 7 | Colab T4 | ☐ |
| 9 | Analysis and figures | 7, 8 | laptop | ☐ |
| 10 | P1 extras | 8 | Colab + laptop | skipped (time) |
| 11 | Theory and report | 5 (can run alongside 6–10) | — | ☐ |
| 12 | Live demo (Streamlit) | 6, 9 | laptop | ☐ |

Modules 5–6 do not depend on the data or model, so they can be built before Modules 1–4 if that is more convenient.

---

### Module 0 — Foundations

**Goal:** an empty but working project skeleton.

**Files:** `requirements.txt`, `.gitignore`, `configs/default.yaml`, `src/__init__.py` (and one in each subpackage), `src/utils/config.py`, `src/utils/seed.py`, `tests/__init__.py`, `tests/conftest.py`.

**Tasks**
- [x] `git init`; `.gitignore` covers `data/`, `results/`, `__pycache__/`, `.ipynb_checkpoints/`, virtual environments.
- [x] `requirements.txt` with the packages from A.3 (unpinned for now).
- [x] `configs/default.yaml` exactly as in A.4.
- [x] `config.py`: load YAML into a nested dict or dataclass; resolve `alpha: auto` to `1 / budget_per_round`; allow CLI overrides such as `--set model.freeze=all`.
- [x] `seed.py`: `make_rng(seed) -> np.random.Generator`, `torch_generator(seed)`, and `seed_everything(seed)` for torch/cuDNN determinism used only by the training entry point.
- [x] Create every package directory from A.3 so imports resolve.

**Done when:** `pytest` runs (even with 0 tests) and `python -c "from src.utils.config import load_config; print(load_config('configs/default.yaml'))"` prints the config with α = 0.01.

---

### Module 1 — Data pipeline

**Goal:** clean images on disk, fixed splits, deterministic corruptions, a manifest, a Dataset that corrupts on load, and an oracle.

**Files:** `src/data/prepare.py`, `src/data/corruptions.py`, `src/data/datasets.py`, `src/data/oracle.py`, `tests/test_corruptions.py`, `tests/test_oracle.py`.

#### Spec

**Source**
- PlantVillage, **original colour, non-augmented release** (for example the TFDS `plant_village` dataset, or the "color" folder of the original release). **Do not** use the "New Plant Diseases Dataset (Augmented)" version: it contains augmented copies of the same images, which leak between pool and test.
- Keep **tomato classes only** (10 classes: 9 diseases + healthy).

**Preprocessing**
- Resize to 256, centre-crop 224, and store as `uint8` RGB arrays in `data/images.npy` (shape `[M, 224, 224, 3]`), with labels in `data/labels.npy`.
- ImageNet normalisation is applied at load time, **after** corruption.

**Splits** (`data/splits.json`, created once with seed 0, stratified)

| Split | Size |
|---|---|
| `initial_labeled` | 10 per class = 100 |
| `pool` (unlabelled) | 3,000 |
| `test` | 1,000 |

If a class has too few images, reduce the pool proportionally and keep the splits stratified.

**Corruptions** (`corruptions.py`). Every function takes `(img_uint8, severity, rng)` and is **deterministic given the rng seed**.

| Type | Sev 1 | Sev 2 | Sev 3 | Held-out sev 4 |
|---|---|---|---|---|
| Brightness (random direction: darken or brighten) | ×0.6 / ×1.4 | ×0.4 / ×1.7 | ×0.25 / ×2.0 | ×0.15 / ×2.4 |
| Gaussian blur (σ px) | 1 | 2 | 3 | 4 |
| Occlusion (grey rectangle, random position, % area) | 10% | 20% | 30% | 40% |

Never used for probing (unseen-corruption tests):
- Motion blur: kernel 9, random angle
- Gaussian noise: std 0.08 (on the [0, 1] scale)

**Realistic pool (manifest)**
- `data/manifest.json` assigns each pool image and each `test_mixed` image either `clean` (60%) or a random `(type ∈ {brightness, blur, occlusion}, severity ∈ {1, 2, 3}, seed)` (40%).
- Corruptions are applied on load from the manifest, so storage holds clean images only (about 4,100 × 150 KB ≈ 620 MB).
- The "clean" image the model sees for a pool item is the manifest version, which may already be corrupted. That is intentional: it simulates field data.

**Evaluation sets** (all built from the 1,000 test images)

| Name | Contents | Purpose |
|---|---|---|
| `test_clean` | no corruption | standard accuracy |
| `test_mixed` | same 60/40 distribution as the pool | **primary metric** |
| `test_brightness` | all images, brightness sev 2 | per-condition |
| `test_blur` | all images, blur sev 2 | per-condition |
| `test_occlusion` | all images, occlusion sev 2 | per-condition |
| `test_sev4` | random type at held-out sev 4 | held-out severity |
| `test_motion` | motion blur | unseen corruption |
| `test_noise` | Gaussian noise | unseen corruption |

**Oracle** (`oracle.py`)
- The only object that holds pool labels. `oracle.reveal(indices) -> labels` logs every query.
- Strategies receive **only** images, scores and embeddings, never labels.

#### Tasks
- [x] `prepare.py`: download, filter tomato, resize/crop, save `images.npy` + `labels.npy`, build stratified splits, build the manifest (pool + every test set's per-image corruption spec with seeds), and print split sizes and per-class counts.
- [x] `corruptions.py`: `brightness`, `gaussian_blur`, `occlusion`, `motion_blur`, `gaussian_noise`, plus `apply(img, spec)` where `spec = {type, severity, seed}` or `clean`. Expose `PROBING` (3 types × sev 1–3) and `HELD_OUT` lists.
- [x] `datasets.py`: `ImageSet(indices, specs, transform)`: load uint8, apply the corruption spec, then train-time transforms (if any), then ImageNet normalisation. Supports an optional on-the-fly corruption-augmentation hook (used in Module 2).
- [x] `oracle.py`: `Oracle(labels_for_pool)`, `reveal(indices)`, a query log, and no other public access to the labels.
- [x] A script or function that saves an image grid of every corruption × severity to `results/figures/corruption_grid.png`.

#### Tests
- `test_corruptions.py`: same seed gives an identical output; a different seed gives a different output (for the randomised types); shape and dtype are preserved; outputs stay in [0, 255]; occlusion area is within ±2% of its target.
- `test_oracle.py`: `reveal` returns the correct labels and logs the query; no module in `src/selection/` imports the oracle, `labels.npy` or anything that touches labels (static check of imports and source text).

**Done when:** the corruption grid looks right by eye; split sizes and class counts are printed and stratified; `test_corruptions` and `test_oracle` pass.

---

### Module 2 — Model and training

**Goal:** a ResNet18 that can be retrained from pretrained weights on any labelled set and evaluated on every test set.

**Files:** `src/model/net.py`, `src/model/train.py`.

#### Spec
- `torchvision.models.resnet18(weights=IMAGENET1K_V1)` with the final layer replaced for 10 classes.
- **Freeze policy** (config `model.freeze`):
  - `all`: backbone frozen, train fc only. For debugging on the laptop.
  - `layer4` (**default for final runs**): conv1–layer3 frozen; train layer4 + fc.
- **Retrain from the pretrained weights every round** (reset layer4 + fc). This avoids path dependence between strategies.
- Optimiser: AdamW, lr 1e-3 for fc and 1e-4 for layer4, weight decay 1e-4, 15 epochs, batch size 64, cosine schedule. No early stopping and no per-strategy tuning.
- **Base augmentation (all strategies):** random horizontal flip, RandomResizedCrop(224, scale = 0.8–1.0).
- **Corruption augmentation (only `*_aug` strategies):** with p = 0.5, apply a random probing corruption (type ∈ {brightness, blur, occlusion}, sev ∈ {1, 2, 3}).
- **Reference ceiling (run once per seed):** train on initial + entire pool with true labels. Plotted as a dashed line.

#### Tasks
- [x] `net.py`: `build_model(freeze, num_classes=10)` that always starts from fresh pretrained weights.
- [x] `train.py`: `train(model, dataset, cfg, seed, aug: bool) -> model, train_time_s`; `evaluate(model, dataset) -> {accuracy, macro_f1}`; a helper to evaluate on all 8 test sets.
- [x] Seeded data loader shuffling and augmentation (rng passed in; DataLoader workers seeded).
- [x] Device handling: CUDA if available, else CPU.

**Done when:** `freeze=all` on the 100 initial labels trains on the laptop CPU in a few minutes, and accuracy on `test_clean` is well above 10% (chance).

---

### Module 3 — Scoring

**Goal:** the per-image scores the selection algorithms consume, with caching.

**Files:** `src/scoring/scores.py`, `src/scoring/diagnose.py` (dev-only diagnostic), `tests/test_scores.py`.

#### Spec
Computed on the whole (remaining) pool after each round's training, with the model in eval mode.
- `probs[x]`: softmax on the (manifest) image. Shape `[N, C]`.
- **Uncertainty** `U(x) = H(probs[x]) / log C`, in [0, 1].
- **Instability** `w(x)` = mean over the 9 probing perturbations p (3 types × sev 1–3) of `KL(probs[x] ‖ probs_p[x])`, then divided by `max_x w(x)` to lie in [0, 1]. Probing perturbations use fixed per-(image, perturbation) seeds. Cost is about N × 10 forward passes per round (≈ 30k), a few minutes on a T4.
- **Embedding** `e(x)`: 512-d penultimate features, L2-normalised.
- Also compute embeddings for the currently labelled images (needed by core-set and by the conditional objective).
- Cache everything per (strategy, seed, round) as `results/scores/{strategy}_s{seed}_r{round}.npz`, so selection can be rerun and debugged without the GPU.

#### Tasks
- [x] `compute_scores(model, pool_indices, labeled_indices, manifest, cfg) -> dict(probs, U, w, emb_pool, emb_labeled, pool_indices)`.
- [x] Clip probabilities with a small ε before log/KL; guard `max w = 0` (set w = 0).
- [x] Probing seeds are a deterministic function of (image index, perturbation id), independent of strategy and round.
- [x] `save_scores` / `load_scores` for the `.npz` cache; skip recomputation when the cache exists.
- [x] `save_model` / `load_model` in `train.py` for reusing a trained model during development (the AL loop always trains fresh).

#### Tests
- On a tiny random model: U ∈ [0, 1], w ∈ [0, 1], embedding norms = 1 (±1e-5), shapes consistent; loading from cache returns identical arrays.

**Done when:** the checks above pass on real data, and, with a reasonably trained model, **w is higher on pool images the model gets wrong than on those it gets right** (AUROC of w for "wrong" > 0.5). Pool labels for this check come from the Oracle and are used only for the diagnostic, never in selection.

> **Revised sanity check (2026-11-29).** The original check was "mean w is higher for manifest-corrupted pool images than for clean ones". It failed, and the diagnostic (`python -m src.scoring.diagnose`) showed why, so it was replaced by the fragility check above. See the findings below.

#### Findings from the Module 3 diagnostic (keep for the report)
Same 300 pool images, round-0 models trained on the initial 100 with `freeze=all`:

| | Plan recipe (15 epochs, lr_fc 1e-3) | Better-fitted (60 epochs, lr_fc 1e-2; diagnostic only) |
|---|---|---|
| `test_clean` accuracy | 0.439 | 0.732 |
| Mean top-1 probability | 0.19 | 0.71 |
| Mean w, corrupted vs clean | 0.345 vs 0.441 | 0.236 vs 0.254 |
| Mean w, wrong vs right | 0.392 vs 0.422 | 0.283 vs 0.225 |
| AUROC for "wrong": w / U | 0.46 / 0.63 | 0.60 / 0.80 |

1. **The plan's training recipe undertrains at small set sizes.** 100 images ÷ batch 64 = 2 steps per epoch, so 15 epochs is only 30 weight updates. With that model w carries no signal (AUROC 0.46). With a fitted model it does (AUROC 0.60, about 3 standard errors above chance). → The recipe is revisited before the Colab grid (Module 8, calibration task), identically for every strategy.
2. **Headroom effect for blur.** Probing perturbations are applied on top of the field image. An already-blurred image changes little under more blur, so it looks stable: raw instability of blurred pool images 0.40 vs 0.65 for their own clean originals (better model). Brightness (0.69 vs 0.58) and occlusion (0.78 vs 0.79) do not show this. This is why "corrupted > clean" is the wrong test for w. Report it as a limitation of the instability definition.
3. **w predicts errors less well than U** (AUROC 0.60 vs 0.80). The `full` objective uses U directly and w only weights the coverage term, so the method still stands. But `instability_topk` may well lose to `uncertainty`; if so, that is a valid result to report.
4. The definition of w is kept unchanged. Revisit only if `full` clearly underperforms.

---

### Module 4 — Baselines and active-learning loop

**Goal:** a resumable loop that runs any strategy end to end; every baseline working.

**Files:** `src/selection/baselines.py`, `src/al_loop.py`, `configs/tiny.yaml`, `tests/test_baselines.py`.

#### Spec — baseline selectors
| # | Algorithm | Notes | Complexity |
|---|---|---|---|
| A5 | **k-center greedy / core-set** (Sener & Savarese, 2018; Gonzalez 1985) | Repeatedly pick the pool point farthest (cosine distance) from L ∪ S; maintain a min-distance vector. 2-approximation for k-center. | O(B · N) |
| A6 | **Top-k baselines** | `uncertainty`: top-B by U. `instability_topk`: top-B by w. | O(N log N) |
| A7 | **Random** | Uniform without replacement, seeded. | O(B) |

#### Spec — loop
```
for (strategy, seed):
    labeled = initial_labeled (100)
    for round r = 0..R:                       # R = 5, B = 100 → 100 … 600 labels
        if results exist for (strategy, seed, r): load & continue   # resumable
        model = train(labeled, aug = strategy.aug, seed)
        evaluate on all 8 test sets → append rows to results/metrics.csv
        if r == R: break
        scores = compute_scores(model, pool \ labeled)   # Module 3, cached
        t0; S = strategy.select(scores, B, seed); t_select = now − t0
        labels = oracle.reveal(S); labeled += S
        save results/selected/{strategy}_s{seed}_r{r}.json
```
- Seeds: {0, 1, 2}. The seed controls training randomness and random selection, not the splits (the splits are fixed).
- CLI: `python -m src.al_loop --strategy full --seed 0 --config configs/default.yaml`
- `results/metrics.csv` schema: `strategy, seed, round, n_labeled, test_set, accuracy, macro_f1, train_time_s, select_time_s, score_time_s, gain_evals`
- `configs/tiny.yaml`: pool 300, B = 20, R = 2, `freeze=all`, 200-image test subset (`eval.test_limit`), results in `results/tiny/`.

#### Tasks
- [x] `baselines.py`: `random_select`, `topk_select`, `coreset_select`; each takes arrays (+ seed) and returns pool-relative indices.
- [x] Strategy registry in `al_loop.py`: name → (selector, aug flag). `full` is registered as "not yet available" until Module 6.
- [x] Resumability: rebuild the labelled set from saved `selected/*.json`; skip rounds whose metrics rows already exist; write files atomically (temp file + rename) so a crash never leaves a half-written row or JSON.
- [x] `--ceiling` mode: train on initial + full pool, evaluate, write rows with `strategy = ceiling`.
- [x] Use a per-round seed derived from (seed, round) for selection randomness.
- [x] Add `model.min_steps` (minimum optimiser steps per round; default off = the plan's 15-epoch recipe) so the recipe can be fixed later with a one-line config change (see Module 3 findings).

#### Tests (`test_baselines.py`)
- Core-set: each pick equals the argmax of the min distance at that step (compared with a slow reference implementation).
- All selectors return B unique indices within the pool range and are deterministic for a fixed seed.

**Done when:** the tiny config runs `random` end to end on CPU and writes a valid CSV; killing the run mid-way and restarting resumes correctly without duplicate rows.

#### Implementation notes (differences from the spec above)
- **Metrics files:** each run writes `results/metrics/{strategy}_s{seed}.csv`, and `merge_metrics()` (called at the end of every `al_loop` command) combines them into `results/metrics.csv`. Reason: parallel Colab sessions would otherwise write to the same file on Drive.
- **Order within a round:** train, evaluate, (score,) select, write `selected/*.json`, then write the round's metrics rows, so `select_time_s` and `score_time_s` sit in the same row as the round's accuracy. A round counts as complete once its metrics rows exist.
- **Scoring is skipped for `random` and `random_aug`**, which do not use scores (saves ~30k forward passes per round). `score_time_s` is empty for them.
- **Selected labels are not stored** in `selected/*.json`. On resume they are revealed again through the oracle.
- **Seeds:** training in round r uses `derive_seed(seed, r)`; selection uses `derive_seed(seed, r, 1)`.
- **Tiny-config subsets:** `al.pool_limit` and `eval.test_limit` pick fixed random subsets (seeded by `split_seed`), the same for every strategy and seed. Both are off (`null`) in the default config.
- **Laptop timing (tiny config, `random`):** ~70–85 s training per round, ~1.5 min evaluation per round, ~12 min in total. Resume after a simulated crash in round 2 reproduced identical accuracy and F1.

---

### Module 5 — Objective and naive greedy

**Goal:** the facility-location objective, its marginal gains, and the reference greedy.

**Files:** `src/selection/objective.py`, `src/selection/greedy.py` (naive part), `tests/test_objective.py`.

#### Spec
Given pool V (|V| = N), already labelled set L and budget B, choose S ⊆ V with |S| ≤ B to maximise

```
f(S) = α · Σ_{x∈S} U(x)  +  β · F(S)

F(S) = (1 / Σ_y w(y)) · Σ_{y∈V} w(y) · max_{s ∈ S ∪ L} sim(y, s)      (with max over ∅ := 0)

sim(y, s) = (1 + cos(e'_y, e'_s)) / 2    ∈ [0, 1]   ← must be non-negative
e' = normalise(e − μ),  μ = mean embedding of the candidate pool   (centring; see the decision below)
```
- Including L inside the max means images similar to already-labelled ones contribute little: coverage is *conditional on what we already know*.
- F is normalised to [0, 1], so it does not scale with |V|; the U term is summed over at most B items. The plan's original default α = 1/B, β = 1 turned out to let U dominate; the **default is now β = 1 and the equal-potential α rule** (decision below). α = 1/B remains available as `alpha: inv_budget`.

**Marginal gain** (shared by all greedy variants). Maintain `cur[y] = max_{s ∈ S ∪ L} sim(y, s)`, initialised from L.
```
gain(x) = α·U(x) + β/W · Σ_y w(y) · max(0, sim(y, x) − cur[y])     (W = Σ_y w(y))
after picking x:  cur = max(cur, sim(:, x))
```

**A1 Naive greedy:** precompute the sim matrix (N × N, float32; 3,000² ≈ 36 MB). Each step: vectorised gains for all candidates. O(B · N²) time, O(N²) memory.

#### Tasks
- [x] `objective.py`: `similarity(emb_a, emb_b)`; `Objective(U, w, emb_pool, emb_labeled, alpha, beta)` with `value(S)`, `init_cur()`, `gains(cur, candidates)`, `update(cur, x)`. Handle `L = ∅` (cur = 0) and `W = 0`.
- [x] `greedy.py`: `naive_greedy(obj, B) -> (indices, value, gain_evals)`.
- [x] Centring option in the objective; `equal_potential_alpha`, `resolve_alpha` and `select_full` (the `full` entry point Module 6 plugs into the loop).

#### Tests (`test_objective.py`)
- `f` is **monotone** and **submodular** on random instances (spot-check 1,000 random A ⊆ B, x).
- `sim` ∈ [0, 1]; incremental gains equal `f(S ∪ {x}) − f(S)` computed from scratch.
- Naive greedy returns B unique indices.

**Done when:** monotonicity and submodularity tests pass.

#### Finding from Module 5
Naive greedy on real cached scores (300 pool images, better-fitted round-0 model, B = 100, α = 1/B, β = 1):
- ResNet features come after a ReLU, so every embedding entry is ≥ 0 and pairwise cosine lies in [0.46, 0.95]. With `sim = (1 + cos)/2` the similarity only spans **[0.73, 0.97]**, and the labelled set alone already gives f(∅) = F(L) = 0.93.
- The coverage term then contributes only **4.9 %** of greedy's gain, and greedy's 100 picks overlap **99/100** with the top-100 by uncertainty. In other words, with the plan's defaults `full` ≈ `uncertainty`.
- Centring the embeddings (subtract the pool mean, then re-normalise) widens the similarity to [0.26, 0.90] and raises the coverage share to 19.4 %, but the overlap is still 94/100: the α = 1/B, β = 1 balance lets the U term dominate.
- The maths is unaffected (any similarity in [0, 1] keeps f monotone and submodular); this is about whether the coverage term has any real influence.

#### Decision (2026-11-29): centring + equal-potential α
Both rules are fixed in advance, use no labels and no test results, and keep f monotone and submodular (similarity stays in [0, 1]; α is constant within a round), so the (1 − 1/e) guarantee is unchanged.
1. **Centre the embeddings** each round: μ = mean of the candidate-pool embeddings; e' = normalise(e − μ) for pool and labelled images. (`selection.center: true`)
2. **Equal-potential α** each round: α = β · G_cov / Σ(top-B U), where G_cov is the gain of coverage-only greedy (α = 0) with B picks. The best total the uncertainty term alone could reach then equals what the coverage term alone reaches. Falls back to 1/B if either is zero. (`selection.alpha: equal_potential`)

Effect on the same cached scores:

| Setting | B | α | Coverage share of gain | Overlap with top-B by U | Overlap with top-B by w |
|---|---|---|---|---|---|
| Plan (raw, α = 1/B) | 20 | 0.050 | 1.1 % | 20/20 | 2/20 |
| Centred + equal-potential | 20 | 0.0040 | 49.7 % | 11/20 | 7/20 |
| Plan (raw, α = 1/B) | 100 | 0.010 | 4.9 % | 99/100 | 49/100 |
| Centred + equal-potential | 100 | 0.0029 | 50.6 % | 75/100 | 72/100 |

For the report: state both rules as part of the method; show `alpha: inv_budget` (the original α) as an ablation; the β/α sweep (Module 10) is the sensitivity analysis around this default. Do **not** pick α or the similarity by comparing test accuracy between strategies.

---

### Module 6 — Lazy greedy, stochastic greedy, exact optimum

**Goal:** the efficient variants and the brute-force optimum, plus the `full` strategy in the loop.

**Files:** `src/selection/greedy.py` (lazy + stochastic), `src/selection/exact.py`, `tests/test_greedy.py`.

#### Spec
| # | Algorithm | Notes | Complexity |
|---|---|---|---|
| A2 | **Lazy greedy** (Minoux 1978) | Max-heap of stale upper bounds; re-evaluate the top and accept it if it is still on top. Must return the **same objective value** as A1. Count gain evaluations. | Same worst case; far fewer evaluations in practice |
| A3 | **Stochastic greedy** (Mirzasoleiman et al., 2015) | Each step: sample R = ⌈(N/B) · ln(1/ε)⌉ candidates and pick the best among them. ε = 0.1 by default. Guarantee (1 − 1/e − ε) in expectation. | O(N · ln(1/ε)) gain evaluations in total |
| A4 | **Exact optimum** | Brute force over all C(N, B) subsets, vectorised in chunks. Small instances only: N ∈ {20, 30, 40}, B ∈ {3, 4, 5}. | O(C(N, B) · N) |

For large N (Module 7 runtime experiment), A2/A3 compute similarity rows on demand instead of the full matrix: support both a precomputed-matrix mode and an on-demand mode.

#### Tasks
- [x] `lazy_greedy(obj, B)` with `heapq` (negated keys), deterministic tie-breaking by index.
- [x] `stochastic_greedy(obj, B, eps, seed)`.
- [x] `exact.py`: `brute_force_opt(obj, B, chunk=...) -> (indices, value)`.
- [x] Register `full` in the loop: lazy greedy on f with α, β from config; log `gain_evals`.
- [x] Run `full` on the tiny config end to end.

#### Tests (`test_greedy.py`) — everything in this list must pass before Module 8
- Lazy greedy objective value == naive greedy objective value (tolerance 1e-6) on 20 random instances.
- Greedy gain ≥ (1 − 1/e) × optimal gain on all small brute-force instances.
- Stochastic greedy ≥ (1 − 1/e − ε) × optimum on average across 20 runs.
- Lazy uses no more gain evaluations than naive.
- All selectors return B unique indices within the pool range and are deterministic for a fixed seed.

**Done when:** all tests from Modules 1, 4, 5 and 6 pass, and `full` runs on the tiny config.

#### Implementation notes
- `full`, `full_aug` and `coverage_only` (α = 0) are live in the loop and use `selection.greedy` (default `lazy`). The α rule's coverage-only greedy always uses lazy greedy (deterministic, identical to naive).
- Each round's `selected/*.json` stores `diagnostics`: α, β, greedy variant, f(∅), f(S), coverage share of the gain, overlap with top-B by uncertainty, and the overlap expected by chance (B²/N). Check these in the first Colab gate run.
- Tiny-config run of `full` (seed 0, laptop): coverage share 51.3 % / 51.1 % in rounds 0 / 1; lazy greedy used 406 / 320 gain evaluations (naive would need ~5,800 / ~5,400); selection took 25 / 14 ms. `test_mixed`: 36.5 % → 47.5 % → 48.0 % (`random`: 36.5 % → 52.0 % → 52.5 %; tiny, single seed, undertrained recipe, so not evidence either way).
- Overlap with top-B uncertainty was 0/20 in the tiny run because the undertrained model gives every image U ≈ 0.95, so U barely separates images and coverage drives the picks. Expect this to change once the recipe is calibrated.

---

### Module 7 — Algorithm experiments (laptop CPU)

**Goal:** the two algorithm-focused results of the project.

**Files:** `src/exp_approx.py`, `src/exp_runtime.py`.

#### Spec
**Approximation quality** (`exp_approx.py`)
- Instances: 50 random subsets of the real pool scores from one round (N ∈ {20, 30, 40}, B ∈ {3, 4, 5}), plus 50 synthetic instances.
- For each: OPT (A4), naive greedy (A1), lazy (A2), stochastic (A3, 10 runs averaged), random (A7, 100 runs averaged).
- Report the ratio `(f(S) − f(∅)) / (OPT − f(∅))` as a box plot per method, with a horizontal line at 1 − 1/e ≈ 0.632.

**Runtime scaling** (`exp_runtime.py`)
- Synthetic L2-normalised 512-d embeddings; random U and w in [0, 1].
- N ∈ {1k, 2k, 5k, 10k, 20k}, B = 100. Naive only up to 10k (memory); lazy and stochastic up to 20k.
- Record wall time and number of gain evaluations. Plot log-log with fitted slopes in the legend.

#### Tasks
- [x] Write raw results to `results/exp_approx.csv` and `results/exp_runtime.csv`, then plot from the CSVs.
- [x] Seed every instance; repeat runtime timings (e.g. 3×) and take the median.
- [x] If no real scores exist yet, run with synthetic instances only and add the real-score instances after Module 3/4 output exists.

**Done when:** both plots are produced; the greedy ratio is ≥ 0.632 everywhere; lazy uses fewer evaluations than naive.

#### Results (laptop, 2026-11-29)
**Approximation** (`results/exp_approx.csv`, `results/figures/approx_ratio.png`; 13 s). Real instances use the cached scores of the better-fitted round-0 diagnostic model (`results/scores/diag_better_s0_n300.npz`); rerun with `--scores` on a Colab round's scores for the final report. Settings: centred embeddings, β = 1, equal-potential α.

| Method | Real: min / median | Synthetic: min / median |
|---|---|---|
| Naive greedy | 1.000 / 1.000 | 0.984 / 1.000 |
| Lazy greedy | 1.000 / 1.000 | 0.984 / 1.000 |
| Stochastic (mean of 10) | 0.965 / 0.990 | 0.956 / 0.988 |
| Random (mean of 100) | 0.404 / 0.545 | 0.550 / 0.642 |

Greedy found the exact optimum on all 50 real instances; its worst ratio overall is 0.984 (bound 0.632). Lazy used fewer gain evaluations than naive on 100 % of instances (35.9 vs 113.1 on average).

**Runtime** (`results/exp_runtime.csv`, `results/figures/runtime_scaling.png`; B = 100, 512-d, median of 3):

| N | Naive | Lazy | Stochastic | Gain evals naive / lazy / stochastic |
|---|---|---|---|---|
| 1,000 | 0.80 s | 0.05 s | 0.05 s | 95,050 / 1,232 / 2,400 |
| 5,000 | 33.0 s | 0.55 s | 1.08 s | 495,050 / 5,453 / 11,600 |
| 10,000 | 268 s | 2.07 s | 4.02 s | 995,050 / 10,753 / 23,100 |
| 20,000 | — | 7.82 s | 13.56 s | — / 21,083 / 46,100 |

Fitted log-log slopes, time: naive 2.49, lazy 1.69, stochastic 1.82; gain evaluations: 1.02 / 0.95 / 0.99. Lazy == naive objective value at every N.
- Lazy greedy needs barely more than N gain evaluations (the initial pass plus a few hundred re-checks), so it is >100× faster than naive at N = 10k.
- **Stochastic greedy is slower than lazy on this objective** (~2.2× more evaluations): it always evaluates ⌈(N/B)·ln(1/ε)⌉ ≈ 2.3·N/B candidates per step, while lazy's stale bounds almost never need refreshing here. Report this as a finding.
- Each on-demand gain evaluation costs O(N·d), so time grows ~N² even when evaluations grow ~N.
- Caveat: naive at N = 10k is memory-bound on the laptop (400 MB similarity matrix with ~2 GB free RAM); its three repeats took 148 s, 268 s and 927 s (swapping). The figure uses the median.

---

### Module 8 — Colab experiment grid

**Goal:** the complete `metrics.csv` for the main comparison.

**Files:** `notebooks/colab_runner.ipynb`.

#### Spec — Colab workflow
- Code lives in GitHub; data and results live on Google Drive.
- `colab_runner.ipynb` cells:
  1. Mount Drive; `git clone` (or `git pull`) the repo; `pip install -r requirements.txt`.
  2. Copy `Drive/aal/data.zip` to `/content/data` and unzip. **Never train reading from Drive directly.**
  3. Symlink `results/` to `Drive/aal/results/`.
  4. `!python -m src.al_loop --strategy <s> --seed <k>`: one strategy per session.
- Each (strategy, seed) run is about 5 rounds × (1–2 min training + about 2 min scoring) ≈ 15–20 min on a T4. The full grid is ≈ 5–6 GPU hours, spread over sessions.

#### Tasks
- [ ] Pin exact versions in `requirements.txt`; push to GitHub; zip `data/` to Drive.
- [x] **Recipe calibration (before anything else):** with `freeze=layer4`, train at round-0 size (100) and round-5 size (600) with 2–3 recipe candidates (e.g. the plan's 15 epochs, a `min_steps` floor, a higher `lr_fc`). Pick the one that fits properly, freeze it in `configs/default.yaml`, record the choice and reason here. Same recipe for every strategy.
- [ ] **Gate:** run seed 0 × {`random`, `full`} on Colab first and check the CSV before launching anything else.

#### Recipe calibration result (Colab T4, 2026-11-30)
`python -m src.calibrate` with `freeze=layer4`, seed 0; size 600 = initial + 500 random pool images. Rule fixed in advance (`src/calibrate.py`): fewest steps at size 100 among candidates whose final training loss is ≤ 0.10 at both sizes; test accuracy shown for information only.

| Candidate | n | Steps | Train loss | Train acc | test_clean | test_mixed | Time |
|---|---|---|---|---|---|---|---|
| plan_15_epochs | 100 | 30 | 0.182 | 1.000 | 0.743 | 0.672 | 8 s |
| plan_15_epochs | 600 | 150 | 0.054 | 0.995 | 0.891 | 0.872 | 29 s |
| **min_steps_150** | 100 | 150 | 0.006 | 1.000 | 0.795 | 0.737 | 22 s |
| **min_steps_150** | 600 | 150 | 0.054 | 0.995 | 0.891 | 0.872 | 29 s |
| min_steps_300 | 100 | 300 | 0.002 | 1.000 | 0.802 | 0.742 | 45 s |
| min_steps_300 | 600 | 300 | 0.011 | 1.000 | 0.917 | 0.889 | 59 s |
| min_steps_300_lr_fc_3e-3 | 100 | 300 | 0.001 | 1.000 | 0.798 | 0.747 | 46 s |
| min_steps_300_lr_fc_3e-3 | 600 | 300 | 0.006 | 1.000 | 0.914 | 0.891 | 61 s |

**Chosen: `model.min_steps: 150`** (now in `configs/default.yaml`), for every strategy. The plan's recipe misses the loss target at 100 images (0.182), confirming the Module 3 finding; at 600 images the floor changes nothing (15 epochs already = 150 steps). The 300-step candidates score slightly higher on the test sets, but the rule ignores test accuracy by design, so they were not chosen. `configs/tiny.yaml` keeps `min_steps: null` (laptop smoke test only).
- [ ] Run 6 strategies × 3 seeds with `freeze=layer4`, plus the ceiling for each seed.
- [ ] A small completeness checker that lists missing (strategy, seed, round, test_set) rows.

**Done when:** `metrics.csv` is complete on Drive with no missing (strategy, seed, round) rows.

> **Decision (time and GPU limits):** the report and presentation use seeds 0 and 1. These are complete: 72 strategy-seed-rounds plus ceilings.
> - Seed 2 is optional: it is added only if the Colab GPU frees up in time, followed by a re-run of `python -m src.analyze`.
> - The limitations section states "2 seeds due to compute limits".
> - With 2 seeds, per-seed values (or the range) and win counts are reported rather than leaning on a 2-sample std.

---

### Module 9 — Analysis and figures

**Goal:** every figure and table for the report and demo.

**Files:** `src/analyze.py`.

#### Spec — outputs (saved to `results/figures/`)
1. Learning curves: accuracy vs number of labels on `test_mixed` (mean ± std over seeds), with the reference ceiling as a dashed line. Demo version: strategies 1, 2, 5, 6 only.
2. AULC table: every strategy × every test set (mean ± std).
3. Per-condition bar chart at the final round (brightness, blur, occlusion, sev4, motion, noise).
4. Approximation-ratio box plot (Module 7).
5. Runtime log-log plot (Module 7).
6. Selection-time table per strategy.
7. Diagnostic: share of selected images that were corrupted in the manifest, per strategy and round. This is a sanity check that the method finds failure cases, **not** evidence of superiority.
8. Qualitative: a grid of 16 images selected by `full` vs `uncertainty` in round 1.

#### Tasks
- [x] AULC computed with the trapezoid rule over `n_labeled`, normalised by the label range.
- [x] Tables exported as both CSV and LaTeX/Markdown.
- [x] Runs entirely from the CSVs and saved selections, no GPU needed.
- [ ] Re-run `python -m src.analyze` once seed 2 is on the laptop (final 3-seed figures).

**Done when:** all 8 outputs are saved in `results/figures/`.

#### Implementation notes
- `python -m src.analyze` writes all 8 outputs. Runs with missing rounds are left out of AULC and listed.
- Extra tables answer hypothesis A.2 directly: `paired_diff` (AULC of `full` minus each baseline, per seed: mean ± std, and how many seeds `full` wins) and `final_round` (last-round accuracy, with the ceiling).
- Output 3 is a dot-and-whisker chart rather than bars: the accuracies sit between 60 and 95 %, and a bar must start at zero, which would hide the differences.
- `random` and `random_aug` draw identical batches (same selection seed), so their corrupted-share lines overlap. This is expected: only training differs.
- The qualitative grid uses the first batch (`selected/*_r0.json`): both strategies score it with the same round-0 model, so only the selection rule differs. Class names come through the oracle.

#### Interim results (seeds 0 and 1, `test_mixed` AULC, %)
With 2 seeds the tables give the mean followed by both seed values; a std from two numbers is unreliable. With 3 or more seeds they switch to mean ± std automatically (`MIN_SEEDS_FOR_STD` in `src/analyze.py`).

| Strategy | AULC: mean (seed values) | full − strategy (pts) | full wins |
|---|---|---|---|
| Full (ours) | 86.2 (85.9, 86.6) | — | — |
| Uncertainty | 85.6 (85.5, 85.8) | 0.62 (0.15, 1.10) | 2/2 |
| Random + aug | 85.4 (85.0, 85.9) | 0.81 (0.01, 1.62) | 2/2 |
| Core-set | 84.9 (84.8, 85.0) | 1.34 (0.86, 1.81) | 2/2 |
| Random | 83.2 (83.2, 83.2) | 3.01 (2.66, 3.36) | 2/2 |
| Instability top-k | 81.2 (81.0, 81.5) | 5.01 (4.87, 5.14) | 2/2 |

The per-test-set AULC table also shows that `random_aug` is the best strategy on blur, occlusion, sev4 and motion. This is expected, because corruption augmentation trains directly for these conditions, and it should be discussed in the report.

Ceiling (all 3,100 labels): 96.0 % on `test_mixed`. On the held-out `noise` test set, `full` is the lowest at the final round (63 %), level with `random`: a limitation to report.

---

### Module 10 — P1 extras (if time allows)

**Goal:** extra ablations and cross-checks. Follow the cut list (A.7) if time is short.

> **Decision: skipped for lack of time.** None of these extras is on the never-cut list (A.7). The code for `full_aug` and `coverage_only` remains in `src/al_loop.py` but is not run. For the report:
> - list these as future work;
> - present α through the equal-potential rule and the Module 5 decision table, with no sensitivity sweep;
> - the brute-force comparison (Module 7) is the only check of the optimum.

#### Tasks
- [ ] `full_aug`: A2 on f with corruption augmentation.
- [ ] `coverage_only`: A2 with α = 0.
- [ ] β/α sweep on one seed.
- [ ] ILP via PuLP as a cross-check of the brute-force optimum.
- [ ] Add the new strategies to the Module 9 figures.

**Done when:** each extra that was attempted has its rows in `metrics.csv` and appears in the analysis.

---

### Module 11 — Theory and report

**Goal:** the written part of the project. Can be drafted any time after Module 5.

#### Spec — theory section (about 2 pages)
1. **Hardness:** max-coverage reduces to facility location (set sim(y, s) ∈ {0, 1} by set membership), so the problem is NP-hard. Cite Feige (1998) for inapproximability beyond 1 − 1/e for max coverage.
2. **Monotone:** adding s can only increase each max, so F is non-decreasing; the modular term has U ≥ 0.
3. **Submodular:** for A ⊆ B and x ∉ B, the gain of x for each y is `max(0, sim(y,x) − cur_A(y)) ≥ max(0, sim(y,x) − cur_B(y))`, since `cur_A(y) ≤ cur_B(y)`. A sum with non-negative weights preserves this; adding a modular term preserves it.
4. **Guarantee:** greedy under a cardinality constraint achieves f(S_greedy) ≥ (1 − 1/e) · OPT (Nemhauser, Wolsey & Fisher, 1978). Since f(∅) = F(L), state the bound on the *gain* f(S) − f(∅), which is the precise form.

#### Report outline
Problem → Hardness → Algorithm and proofs → Efficient variants and complexity → Approximation and runtime experiments → Active-learning application → Limitations (synthetic corruptions, lab images, single crop, 3 seeds).

**Done when:** the proofs are written, every figure from Module 9 is placed, and the hypothesis (A.2) is answered, whether the result is positive or negative.

---

### Module 12 — Live demo (Streamlit)

**Goal:** a browser app for the presentation that shows the algorithm working live on real Colab scores, and the final results. Laptop only, CPU only. Nothing is trained live.

**Decision:** Streamlit, chosen over a Jupyter notebook because it looks like an app to a mixed audience and has built-in sliders and buttons.

**Presented from the development laptop**, which already has `data/` and `results/`; neither is in the repo.

**Order:** Module 12 is built before Module 11, by the user's choice, because the report uses screenshots and results from the demo.

> **Revision after user review (supersedes "Screens" and "UI template" below where they differ).**
> - **Dark theme.** Colours are the dataviz palette's dark-mode steps, validated on the `#0f1115` surface.
> - **4 screens, not 6:**
>   1. **Pool:** metric tiles; a corruption showcase (one clean leaf × brightness darker/brighter, blur and occlusion at severity 1-4, plus the unseen motion blur and noise); then the random sample and the pool contents.
>   2. **Map:** controls in one row (strategy, α, colour by), with a large full-width map below.
>   3. **Algorithm:** the speed race, then greedy vs the exact optimum. The old scores and guarantee screens are removed; the guarantee is merged here.
>   4. **Results:** learning curves for all 6 strategies as the main chart, with a "Training runs" selector; tabs for per-corruption accuracy (interactive) and the Full vs Uncertainty picks.
> - **Removed:**
>   - the question lines, takeaway boxes, presenter mode and "How it works"
>   - the metric tiles on the map, algorithm and results screens
>   - the side tables, the AULC table, and the static Module 7 figures
> - "Full (ours)" is shown as "Full".
> - **Testing:** each page is run as its own script, because `AppTest.switch_page` cannot match pages with a custom `url_path`.

**Files:**
- `src/demo_core.py`: pure logic, tested; no Streamlit import.
- `src/demo_app.py`: a thin Streamlit layer.
- `tests/test_demo_core.py`.
- Run with: `streamlit run src/demo_app.py`

#### Inputs (all already on the laptop)
- `results/scores/full_s{seed}_r0.npz`: U, w and embeddings for the 3,000 pool images; the round-0 model is the same for every strategy.
- `results/selected/*.json`, `results/metrics/*.csv`, `results/figures/*`
- `data/images.npy`, `data/manifest.json`

#### Screens
1. **The pool.**
   - Shows: about 12 random pool images with corruption tags; counts of clean and corrupted images; the budget (100).
   - Control: a shuffle button.
2. **The scores.**
   - Shows: the 5 most uncertain images (U) and the 5 most fragile images (w), with scores; histograms of U and w; a plain-words meaning for each.
3. **The map** (the key screen).
   - Shows:
     - a 2-D t-SNE of the embeddings, computed once and cached to `results/demo/`
     - labelled images in black
     - the selected strategy's 100 picks highlighted
   - Controls:
     - strategy selector: random, uncertainty, instability top-k, core-set, full
     - α slider from 0 (coverage only) to large (uncertainty only); the default is the equal-potential α; lazy greedy re-runs live on each change
   - Side table: F(S), ΣU and f(S) for each strategy.
4. **Speed race.**
   - Control: a Run button.
   - Shows: naive, lazy and stochastic greedy on the full pool; a time / gain-evaluations / objective-value table and bar chart; the Module 7 runtime figure.
5. **Guarantee.**
   - Control: a "New instance" button.
   - Shows: a random 30-image sub-instance with B = 5; the brute-force optimum; the ratio for greedy, stochastic and random against the 1 − 1/e line; the Module 7 box plot.
6. **Results.**
   - Shows: the learning curves (demo strategies), the AULC table, the per-corruption chart and the qualitative grid.
   - Control: a selector for one seed or all seeds (mean ± std).
   - Also states the answer to the hypothesis, including the weak spot on `noise`.

#### UI template

**Layout:**
- `st.set_page_config(layout="wide")`.
- Sidebar:
  - app title
  - seed selector (applies to every page)
  - numbered page links 1–6 (`st.navigation` / `st.Page`)
  - a "Presenter mode" toggle
  - footer showing pool size and budget

**Every page has the same five parts, in order:**
1. A title and a one-line question, e.g. "Which 100 images does each strategy pick?"
2. A key-numbers row of 3–4 `st.metric` tiles.
3. **One** main visual.
4. A takeaway box (`st.info`): the single sentence to remember.
5. A "How it works" `st.expander`, collapsed by default, holding the formula and details. Presenter mode hides it and enlarges fonts.

**Look:**
- Theme in `.streamlit/config.toml`:
  - `base = "light"`
  - `primaryColor = "#257de0"` (full's blue)
  - `backgroundColor = "#ffffff"`
  - `secondaryBackgroundColor = "#f4f6f9"`
  - `textColor = "#191919"`
  - `font = "sans serif"`
- Charts use Plotly, with hover. A hovered map dot shows: class (display only) · corruption · U · w.
- Strategy colours are the same as in the report figures (`analyze.strategy_colors()`): one colour per strategy everywhere.

**Showcase pages:**
- **Map:**
  - Controls: strategy radio; α slider (coverage only ↔ uncertainty only) with a "reset to equal-potential" button; colour-by radio (corruption type | disease, display only).
  - Layout: the map on the left (3,000 grey dots, 100 large highlighted picks), and an f(S) / F(S) / ΣU table for each strategy on the right.
- **Speed race:**
  - Control: one Run button.
  - Output: horizontal bars for time, with gain evaluations and f(S) shown next to each; lazy is marked "✓ same value as naive".

**Files:**
- `src/demo_app.py`: entry point; page config, sidebar, navigation.
- `src/demo_pages/p1_pool.py` … `p6_results.py`: one file per screen.
- `src/demo_ui.py`: shared helpers `header()`, `metric_row()`, `takeaway()` and colours.
- `src/demo_core.py`: the logic (tested; imports no Streamlit).
- `.streamlit/config.toml`: the theme.

**On stage:**
- Launch the app before presenting: the first start computes the t-SNE (about 1 minute), and pages switch instantly after that.

#### Rules
- The selection code is reused unchanged (`src/selection/`, which is still pure NumPy).
- Labels come only through the oracle:
  - the map's "colour by disease" option is **display only**, and the app says so;
  - the default colouring is by corruption type, taken from the manifest.
- Every random choice in the app (shuffle, sub-instance) uses an explicit `rng`. The buttons advance a seed counter.
- Heavy steps are cached (`st.cache_data`): image loading, the t-SNE, the strategy picks at the default α. Only naive greedy is slow on stage (about 10 s), and it shows a spinner.
- Backup: screenshots of every screen and a short screen recording, made before the presentation.

#### Tasks
- [x] `demo_core`: load the instance, the t-SNE projection (cached), picks for each strategy, the F / ΣU / f table, the speed race, the small brute-force instance.
- [x] Tests for `demo_core`, using a small synthetic instance.
- [x] `demo_app` + `demo_pages/` + `demo_ui`: the six screens built on the UI template, with sidebar navigation, a seed selector and presenter mode.
- [x] `.streamlit/config.toml` theme.
- [x] Add `streamlit` and `plotly` to `requirements.txt`.
- [x] Rehearsal: every screen responds in about 1 s or less, except the naive run (12-17 s, with a spinner).
- [x] Backup screenshots of the 4 screens (`results/demo/screenshots/`).
- [ ] Backup screen recording (the user records it).

**Done when:** `streamlit run src/demo_app.py` opens all six screens without errors on the laptop, `pytest` passes, and the backup exists.

#### Implementation notes
- **Every pick reproduces Colab exactly.** For both seeds, all five strategies pick the same 100 images as the saved `selected/*_r0.json`, and the equal-potential α matches Colab to every digit. The map screen says so, and `tests/test_demo_core.py` checks it.
- **The objective at round 0, seed 0** (gain ×100; equal-potential α):

  | Strategy | f gain | coverage gain | ΣU |
  |---|---|---|---|
  | Full | 8.16 | 4.00 | 71.3 |
  | Uncertainty | 6.95 | 2.02 | 84.6 |
  | Core-set | 6.19 | 2.28 | 67.1 |
  | Instability top-k | 4.99 | 3.17 | 31.1 |
  | Random | 4.97 | 2.90 | 35.5 |

- **Speed race on the laptop** (3,000 candidates, B = 100):
  - naive: 12-17 s, 295,050 gain evaluations
  - lazy: about 0.7 s, 5,355 evaluations, identical value
  - stochastic: about 0.4 s, 7,000 evaluations, 96-97 % of naive's gain
- **Guarantee screen:** brute force over C(30, 5) = 142,506 subsets takes about 0.2 s; greedy reaches 100 % on most draws.
- **t-SNE:** PCA to 50 dimensions, then t-SNE with a fixed seed. It takes about 25 s per seed and is cached in `results/demo/tsne_s{seed}_r0_n3000.npy`.
- **Clean URLs:** `/pool`, `/scores`, `/map`, `/speed`, `/guarantee`, `/results`. The Deploy button is hidden (`toolbarMode = "minimal"`).

