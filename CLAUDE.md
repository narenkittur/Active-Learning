# CLAUDE.md

Failure-mode-aware active learning: batch selection as **budgeted monotone submodular maximisation**, solved with naive / lazy / stochastic greedy (with a (1 − 1/e) guarantee), applied to PlantVillage tomato leaf-disease images. **The algorithm is the subject; agricultural active learning is the application.**

`plan/BUILD_PLAN.md` is the full spec, divided into Modules 0–12. When anything here seems ambiguous, follow `plan/BUILD_PLAN.md`. If the two conflict, stop and ask.

## How to work

- Build **one module at a time**, in order (plan/BUILD_PLAN.md Part B). Finish its "Done when" check, run `pytest`, then report and wait before starting the next one.
- Write the tests for a module alongside its code, not afterwards.
- When a module is finished, tick it off both in the **Module status** list below and in the status table in plan/BUILD_PLAN.md.
- Do not start the full experiment grid (Module 8) until Modules 0–7 are done and all Module 6 tests pass.
- Before the Module 8 grid, get one seed × {`random`, `full`} working on Colab.

## Hard rules (do not break)

1. **Labels are only read through the oracle.** `src/data/oracle.py` is the only place that holds pool labels (`oracle.reveal(indices)` logs every query). Selection code never imports or touches labels; `tests/test_oracle.py` checks this.
2. **`src/selection/` is pure NumPy.** Arrays go in and indices come out. No torch, no labels, no file I/O.
3. **No global random state.** Every randomised function takes an explicit `seed` or `rng` (`np.random.Generator`). Do not use `np.random.seed`, bare `random.*` or unseeded torch calls.
4. **The same settings for every strategy** (training recipe: 15 epochs with a 150-step minimum per round, fixed by the Module 8 calibration). Splits, corruption parameters and training hyperparameters never change per strategy. No early stopping and no per-strategy tuning.
5. **Splits are fixed.** `data/splits.json` is created once with `split_seed: 0` and never regenerated. The run seed controls training and random selection only.
6. **Retrain from pretrained weights every round** (reset layer4 + fc). Do not fine-tune from the previous round's model.
7. **Similarity must be non-negative:** `sim(y, s) = (1 + cos(e'_y, e'_s)) / 2` on centred embeddings. Monotonicity and submodularity depend on this.
8. **Corrupt before normalising.** Corruptions run on `uint8` images; ImageNet normalisation happens after.
9. **Probing corruptions** (brightness, blur, occlusion at sev 1–3) are separate from **held-out** ones (sev 4, motion blur, Gaussian noise). The held-out ones are never used for scoring or augmentation.
10. **Use the non-augmented PlantVillage release** (e.g. TFDS `plant_village`). Never use "New Plant Diseases Dataset (Augmented)", because it leaks copies between the pool and the test set.
11. **Never run the full grid locally.** Local end-to-end checks use the tiny config (pool 300, B = 20, R = 2, `freeze=all`).

## Core algorithm (quick reference, details in plan/BUILD_PLAN.md Modules 5–6)

```
f(S) = α·Σ_{x∈S} U(x) + β·F(S)
F(S) = (1/W)·Σ_{y∈V} w(y)·max_{s∈S∪L} sim(y,s),   W = Σ w(y),  max over ∅ := 0
gain(x) = α·U(x) + (β/W)·Σ_y w(y)·max(0, sim(y,x) − cur[y]);   then cur = max(cur, sim(:,x))
```
Defaults: β = 1; embeddings centred on the pool mean before similarity; α from the **equal-potential rule** each round (α·Σ top-B U = β·gain of coverage-only greedy). The original α = 1/B is `alpha: inv_budget`. See the Module 5 decision in the plan; never choose α by test accuracy. `cur` starts from L, so f(∅) = F(L) and guarantees are stated on the **gain** f(S) − f(∅).

- Lazy greedy must return the **same objective value** as naive greedy (within 1e-6). Count gain evaluations.
- Stochastic greedy: R = ⌈(N/B)·ln(1/ε)⌉ samples per step, ε = 0.1.
- For large N in the runtime experiment, compute similarity rows on demand instead of building the N × N matrix.

## Layout

```
configs/default.yaml        all hyperparameters (plan/BUILD_PLAN.md A.4)
src/data/                   prepare, corruptions, datasets (corrupt on load from manifest), oracle
src/model/                  net (ResNet18, freeze = all | layer4), train
src/scoring/scores.py       probs, U, w (instability), embeddings; cached to results/scores/
src/selection/              objective, greedy (naive/lazy/stochastic), exact, baselines
src/al_loop.py              one (strategy, seed) run, resumable
src/exp_approx.py           greedy vs brute-force optimum (CPU)
src/exp_runtime.py          runtime scaling (CPU)
src/analyze.py              figures and tables to results/figures/
src/demo_app.py, demo_pages/, demo_ui.py, demo_core.py   live Streamlit demo (Module 12)
configs/tiny.yaml           local end-to-end checks
src/utils/                  config loader, seed helpers
tests/                      pytest
plan/BUILD_PLAN.md          full spec, Modules 0–12
notebooks/colab_runner.ipynb   thin: clone, install, copy data, call scripts
data/, results/             gitignored
```

## Commands

```bash
pytest                                                  # all tests
pytest tests/test_greedy.py -q                          # one file
python -m src.data.prepare --config configs/default.yaml
python -m src.al_loop --strategy full --seed 0 --config configs/default.yaml
python -m src.exp_approx
python -m src.exp_runtime
python -m src.analyze
streamlit run src/demo_app.py                           # live demo (Module 12)
```

Strategies: `random`, `random_aug`, `uncertainty`, `coreset`, `instability_topk`, `full` (P1: `full_aug`, `coverage_only`).

## Environment

- **Laptop:** Windows 11, CPU only. Used for development, tests, tiny-config runs, the algorithm experiments (`exp_approx`, `exp_runtime`) and analysis. Use forward-slash / `pathlib` paths in code so it runs on both Windows and Linux.
- **Colab (T4):** used for the Module 8 grid. The code comes from GitHub, and data and results live on Google Drive. Copy `data.zip` to `/content` before training (never train while reading from Drive). `results/` is a symlink to Drive. Run one strategy per session.
- Pin exact versions in `requirements.txt` once everything works.

## Outputs

- Each run writes `results/metrics/{strategy}_s{seed}.csv`; `merge_metrics()` combines them into `results/metrics.csv`, whose columns are: `strategy, seed, round, n_labeled, test_set, accuracy, macro_f1, train_time_s, select_time_s, score_time_s, gain_evals`
- `results/scores/{strategy}_s{seed}_r{round}.npz` and `results/selected/{strategy}_s{seed}_r{round}.json`
- The primary metric is accuracy on `test_mixed`, summarised as AULC (mean ± std over seeds 0, 1, 2).

## If time runs short

Cut in this order: β/α sweep and ILP check → `coverage_only` → `full_aug` → `test_motion` → stochastic greedy.
**Never cut:** the brute-force optimum comparison, `instability_topk` vs `full`, `random_aug`, the proofs.

## Module status

- [x] 0 Foundations
- [x] 1 Data pipeline
- [x] 2 Model and training
- [x] 3 Scoring
- [x] 4 Baselines and active-learning loop
- [x] 5 Objective and naive greedy
- [x] 6 Lazy greedy, stochastic greedy, exact optimum
- [x] 7 Algorithm experiments
- [ ] 8 Colab experiment grid
- [ ] 9 Analysis and figures
- [ ] 10 P1 extras — skipped (time; see plan Module 10)
- [ ] 11 Theory and report
- [ ] 12 Live demo (Streamlit)
