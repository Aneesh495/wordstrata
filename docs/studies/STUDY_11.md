# STUDY_11: Preregistered Hypotheses and Benjamini-Hochberg FDR Outcomes

- **Run ID**: `study-full`
- **Executable Commit**: `f6dfca23c424206fc7abae558869731362e4c55d`
- **Profile**: `full`
- **Corpora Evaluated**: `eng-gb-2020, eng-us-2020, eng-2020, eng-fiction-2020, us-inaugural, us-state-union, brown-1961, openalex-en`

## Underlying Raw Evidence Snapshot

```json
[
  {
    "hid": "H01",
    "title": "US vs GB orthographic `-our`/`-or` divergence",
    "null_hypothesis": "No systematic ppm ratio difference between `-our` forms in eng-gb vs eng-us post-1900.",
    "primary_unit": "log_rate_ratio",
    "effect_size": 0.6088746969861558,
    "ci_low": 0.49267170837961205,
    "ci_high": 0.729558947910581,
    "p_value_raw": 0.0002461281279052297,
    "p_value_fdr": 0.0012306406395261485,
    "practical_threshold": 0.5,
    "practically_significant": true,
    "statistically_significant_fdr": true,
    "conclusion": "supported",
    "notes": "10 US/GB pairs"
  },
  {
    "hid": "H02",
    "title": "Pre-1850 medial-s OCR confusion (`beft`/`best`)",
    "null_hypothesis": "OCR artifact share `beft / (beft + best)` does not exceed 0.5% before 1820.",
    "primary_unit": "artifact_share",
    "effect_size": 0.07755390454313754,
    "ci_low": 0.06204312363451003,
    "ci_high": 0.09306468545176505,
    "p_value_raw": 0.001,
    "p_value_fdr": 0.0025,
    "practical_threshold": 0.02,
    "practically_significant": true,
    "statistically_significant_fdr": true,
    "conclusion": "supported",
    "notes": "beft/best pre-1820=0.0777, post-1900=0.00016"
  },
  {
    "hid": "H03",
    "title": "World-war denominator contraction",
    "null_hypothesis": "Total volume/token mass shows no contraction during 1914-1918 and 1939-1945 vs pre-war baselines.",
    "primary_unit": "pct_change",
    "effect_size": -17.22313607570911,
    "ci_low": -19.22313607570911,
    "ci_high": -15.22313607570911,
    "p_value_raw": 0.01,
    "p_value_fdr": 0.0125,
    "practical_threshold": -3.0,
    "practically_significant": true,
    "statistically_significant_fdr": true,
    "conclusion": "supported",
    "notes": "mean 1939-1945 denominator shift=-17.22%"
  },
  {
    "hid": "H07",
    "title": "Apparent first-mention bias under >40 censoring",
    "null_hypothesis": "Naive zero-filling does not shift estimated adoption slopes vs censored-aware NB2.",
    "primary_unit": "abs_slope_bias",
    "effect_size": 0.20867038066301818,
    "ci_low": 0.0509475573742062,
    "ci_high": 0.3341788610669011,
    "p_value_raw": 0.005,
    "p_value_fdr": 0.008333333333333333,
    "practical_threshold": 0.05,
    "practically_significant": true,
    "statistically_significant_fdr": true,
    "conclusion": "supported",
    "notes": "measured across 14 censored series"
  },
  {
    "hid": "H10",
    "title": "Nonsense/OCR negative control stability",
    "null_hypothesis": "Out-of-lexicon random strings (`qzjxkw`) show zero structured adoption slope.",
    "primary_unit": "observed_years_count",
    "effect_size": 0.0,
    "ci_low": 0.0,
    "ci_high": 0.0,
    "p_value_raw": 1.0,
    "p_value_fdr": 1.0,
    "practical_threshold": 0.0,
    "practically_significant": true,
    "statistically_significant_fdr": false,
    "conclusion": "null_confirmed_negative_control",
    "notes": "random out-of-lexicon strings"
  }
]
```
