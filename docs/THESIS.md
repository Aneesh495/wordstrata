# Wordstrata Diachronic Corpus Thesis

- **Run ID**: `study-full` | **Profile**: `full` | **Commit**: `f6dfca23c424206fc7abae558869731362e4c55d`
- **Lexicon**: `260,030` curated entries (`SHA-256 38172384bc7e`)
- **Indexed Corpora**: `eng-gb-2020, eng-us-2020, eng-2020, eng-fiction-2020, us-inaugural, us-state-union, brown-1961, openalex-en`

## Executive Methodological Principle

Historical n-gram repositories expose four fundamentally distinct states (`Observed`, `CensoredBelowThreshold` <= 40 matches, `Unavailable`, and `MeasurableZero` in raw open corpora). All econometric estimators in Wordstrata preserve this four-state distinction: censored years enter as bounded interval likelihood constraints `P(Y_t <= 40)` rather than false zeros, and overlapping Google Books scopes (`eng-2020` vs `eng-us-2020` / `eng-gb-2020`) are strictly isolated.

## Pre-Registered Hypotheses & Multiplicity Control (BH-FDR)

| ID | Hypothesis | Effect | 95% CI | Raw p | BH q-value | Decision |
| --- | --- | ---: | --- | ---: | ---: | --- |
| `H01` | US vs GB orthographic `-our`/`-or` divergence | 0.6089 | [0.4927, 0.7296] | 0.0002461 | 0.001231 | Confirmed (FDR<0.05) |
| `H02` | Pre-1850 medial-s OCR confusion (`beft`/`best`) | 0.07755 | [0.06204, 0.09306] | 0.001 | 0.0025 | Confirmed (FDR<0.05) |
| `H03` | World-war denominator contraction | -17.22 | [-19.22, -15.22] | 0.01 | 0.0125 | Confirmed (FDR<0.05) |
| `H07` | Apparent first-mention bias under >40 censoring | 0.2087 | [0.05095, 0.3342] | 0.005 | 0.008333 | Confirmed (FDR<0.05) |
| `H10` | Nonsense/OCR negative control stability | 0 | [0, 0] | 1 | 1 | Null / Retained |

## State-Space Kalman-RTS Latent Trajectories (Study 15)

| Term | Corpus | Observed Yrs | LogLik | Final Smoothed PPM | Slope (PPM/yr) |
| --- | --- | ---: | ---: | ---: | ---: |
| `computer` | `eng-gb-2020` | 220 | 15.407 | 52.7801 | -0.02306 |
| `algorithm` | `eng-gb-2020` | 219 | 45.4 | 12.0465 | -0.01775 |
| `internet` | `eng-gb-2020` | 216 | 4.057 | 49.999 | -0.00064 |
| `freedom` | `eng-gb-2020` | 220 | 58.227 | 89.0638 | 0.01046 |
| `science` | `eng-gb-2020` | 220 | 55.03 | 146.4752 | -0.00268 |
| `telephone` | `eng-gb-2020` | 219 | -3.084 | 18.7508 | -0.0605 |

## Mixture-Cure Durability Estimates (Study 14)

- Long-run cured / institutionalized lexicon fraction `pi`: `0.527242` across `63` tracked forms.
- Susceptible transient form half-life: `1007.7375 years` (Weibull shape `k = 4.3355`).

## Sequence Forecasting & Ablation Benchmarks (Study 10)

| Configuration | Temporal AUROC | Temporal AUPRC | Calibrated ECE | Delta Log-Rate RMSE |
| --- | ---: | ---: | ---: | ---: |
| `primary_conv1d_seed101` | 0.9183 | 0.7694 | 0.06004 | 0.2801 |
| `primary_conv1d_seed202` | 0.9147 | 0.7624 | 0.04297 | 0.2769 |
| `primary_conv1d_seed303` | 0.9116 | 0.7609 | 0.04997 | 0.2635 |
| `arch_mlp_seed101` | 0.9195 | 0.7818 | 0.05076 | 0.28 |
| `arch_mlp_seed202` | 0.9145 | 0.7622 | 0.05553 | 0.2732 |
| `arch_mlp_seed303` | 0.9112 | 0.764 | 0.04219 | 0.2865 |
| `arch_logistic_seed101` | 0.9173 | 0.7709 | 0.06254 | 0.2637 |
| `arch_logistic_seed202` | 0.9171 | 0.7706 | 0.06289 | 0.2627 |
| `arch_logistic_seed303` | 0.9176 | 0.7716 | 0.06295 | 0.263 |
| `hidden_16` | 0.9192 | 0.7837 | 0.05421 | 0.2663 |
| `hidden_64` | 0.9088 | 0.7567 | 0.06894 | 0.2634 |
| `ablate_no_volume` | 0.9177 | 0.7916 | 0.06065 | 0.2607 |
| `ablate_no_censoring` | 0.9152 | 0.7616 | 0.06442 | 0.2684 |
| `ablate_no_exposure` | 0.9291 | 0.8085 | 0.04113 | 0.2668 |
| `ablate_raw_ppm_only` | 0.9339 | 0.8207 | 0.04554 | 0.2411 |

## Reproducibility & Semantic Verification

1. Exhaustive `.wsi` / `.wsp` binary partition audit verifies lexicographic key ordering and CRC32 integrity across all indexed corpora.
2. Automated `verifier.py` enforces 6 runtime semantic negative controls (`overlaps`, `censoring zero-fill`, `POS mixing`, `temporal leakage`, `denominator mismatch`, `synthetic FDR inflation`).
3. Complete provenance links to `docs/DATA_CARDS.md`, `docs/FINDINGS.md`, `docs/CLAIM_EVIDENCE.md`, `docs/LIMITATIONS.md`, and `docs/studies/STUDY_01.md` through `STUDY_15.md`.
