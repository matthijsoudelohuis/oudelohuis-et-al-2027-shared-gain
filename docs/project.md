# SharedGain: project overview

The science behind the code: model, core claims, datasets and terminology. Read this before
[to_do.md](to_do.md) (what still needs doing, per analysis step) and [figures.md](figures.md)
(what goes in which figure). How to work in the repo (code conventions, paths, print spec) is in
[../CLAUDE.md](../CLAUDE.md).

| Document | Owns |
|---|---|
| `manuscript/<date>_ms.docx` | The story, the text, which result goes in which figure |
| `docs/project.md` | Model definition, core claims, datasets, glossary |
| `docs/to_do.md` | Open work per `1_scripts` step, with issue IDs (full plan up to 2026-12-30: `git show f4b7943:docs/to_do.md`) |
| `docs/figures.md` | Per panel: claim, plot function, script, pipeline output, status |

---

## Model (one definition used everywhere)

For neuron *i*, stimulus *k*, trial/time *t*:

```
u_i(k,t) = θ_i(k) + γ_i · P_{-i}(t) + b_i          # input: tuned drive + additive shared input + bias
r_i(k,t) = f_i(u_i(k,t)) + ε_i(k,t)                 # f_i: nonlinear transfer function (TF)
```

- `θ_i(k)`: tuned sensory drive (tuning curve at the input level). The manuscript writes `s_n(θ)`.
- `P_{-i}(t)`: population rate, the mean of z-scored activity of all other neurons (always exclude neuron *i* itself).
- `γ_i` ("input coupling", *g* in the text): how strongly neuron *i*'s excitability co-fluctuates with the
  population at the **input** level. It is inferred by fitting the TF.
- **PC_out** (population coupling at the output level): the usual measure, e.g. the correlation or regression
  of the neuron's activity with `P_{-i}` (`celldata['popcoupling']`). It depends on the operating point, so it
  is *not* the same as `γ_i`.
- TF families compared: linear, power law (`f(u)=[u]_+^p`), exponential, sigmoid/saturating, softplus/threshold-linear.
- Linearization used in many predictions: `δr_i(k) ≈ f_i'(u_i(k)) · γ_i · δP`.

Competing models in the manuscript (§2.1):

| Model | Form | |
|---|---|---|
| A (preferred) | `u = s(θ) + γ·P + b`, `r = f(u)` | additive input, nonlinear TF |
| B | `u = g(P)·s(θ) + b`, `r = u` | multiplicative drive |
| C | `r = (s(θ) + b)^p(P)` | population-dependent exponent |

## Core conclusions the paper wants to establish

1. Population rate is the key gain variable, and a better proxy than locomotion.
2. Shared input is **additive** at the input level. A nonlinear TF turns it into additive-like or
   multiplicative-like modulation at the output. Modulation type is not a fixed neuron property. It is set
   jointly by tuning, coupling and operating point.
3. The same mechanism explains overdispersion, tuning-dependent noise correlations, cone geometry, and the
   information boost.
4. These effects are shared across areas, states and species.

## Datasets

Built once by `1_scripts/00_datasets/00a_create_datasets.py` into
`2_pipeline/00a_create_datasets/store/dataset_<X>_<n>_<name>.npz` (neurons are noise-filtered there, once).

| ID | Data | Variants |
|---|---|---|
| A | Mouse 2p calcium (GCaMP, deconv), gratings (GR); V1, PM, AL, RSP | `A_1_exampleses`, `A_2_V1only`, `A_3_all` |
| B | Macaque V1–V2 spiking, Utah arrays (Zandvakili & Kohn), 5 sessions in 3 monkeys; `respmat × 899` gives spike counts | `B_1_exampleses`, `B_2_all` |
| C | Mouse 2p calcium, natural images (IM; ~4000 unique + 100 × 10 repeats) | `C_1_exampleses`, `C_2_allV1neural`, `C_3_repeatsV1neural` |
| D | Macaque V1 gratings (Smith & Kohn, CRCNS pvc-11); respmat is spike counts | `D_1_exampleses`, `D_2_all` |
| E | Mouse Neuropixels (Allen Visual Coding, Functional Connectivity; drifting gratings, 75 repeats) | `E_1_exampleses` |

Mouse analyses mostly use `A_2_V1only` (within-V1, steps 03/05) or `A_3_all` (multi-area). Spiking datasets
(B, D, E) are needed wherever absolute Fano factors or Poisson statistics matter, because the calcium
mean–variance exponent is ≈ 2 (issue 03-01 in to_do.md).

Session-level raw data (protocols `GR`, `GN`, `IM`, `SP`, `RF`, ...) is loaded through `Session`; see CLAUDE.md.

## Glossary

- **Chorister / soloist**: strongly / weakly population-coupled neuron (Okun et al. 2015).
- **Population rate (P, poprate)**: mean z-scored activity of the other neurons on a trial.
- **Population coupling (PC_out, popcoupling)**: correlation of a neuron with P (output level).
- **Input coupling (γ)**: coupling at the TF input, from the TF fit.
- **α / β**: multiplicative / additive gain from the affine fit `Y = α·R·F + β·R + c`.
- **Operating point**: where on its TF a neuron sits for a given stimulus; sets `f'`.
- **Cone**: gain-scaled stimulus manifold in PCA space; "warped cone/bullet" under a saturating TF.
- **FF**: Fano factor (variance/mean); conditional FF = FF within P bins.
- **ε (info-limiting)**: intercept of 1/FI vs 1/N (differential correlations; Moreno-Bote 2014).
- Protocol codes: `GR` gratings, `GN` gratings with noise, `IM` natural images, `SP` spontaneous,
  `RF` receptive-field mapping, `VR/DM/DN/DP` virtual-reality task protocols.

## Planning and infrastructure principles (from the original plan)

- **Population-rate module**: compute `P_{-i}(t)`; options for z-scoring, binning, and quantile binning of P
  (default 5 quantiles; configurable).
- **TF-fitting module** (`sharedgain/utils/nonlin_lib.py`): fits `θ_i(k), γ_i, b_i` and TF shape parameters per
  neuron, with cross-validation, held-out variance explained, parameter uncertainty and a "not estimable" flag.
- **Neuron classification**: tuned vs untuned (OSI + significance test), coupled vs uncoupled (PC_out), with
  consistent, configurable thresholds across all analyses.
- **Plot defaults**: one style (`sharedgain/utils/plot_lib.py`), colour-coding by population coupling where the
  text says so.
- **Reproducibility**: fixed seeds, saved intermediate results in `2_pipeline/<script>/store`.
