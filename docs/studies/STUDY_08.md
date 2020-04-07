# STUDY_08: Event Associations and Penalized BIC Change-Point Recovery

- **Run ID**: `study-full`
- **Executable Commit**: `f6dfca23c424206fc7abae558869731362e4c55d`
- **Profile**: `full`
- **Corpora Evaluated**: `eng-gb-2020, eng-us-2020, eng-2020, eng-fiction-2020, us-inaugural, us-state-union, brown-1961, openalex-en`

## Underlying Raw Evidence Snapshot

```json
[
  {
    "term": "pandemic",
    "corpus": "eng-gb-2020",
    "change_points": [
      1946,
      2004
    ],
    "segment_slopes_per_decade": [
      0.35217705116999204,
      0.44098326277416194,
      -0.2787688650559419
    ],
    "null_bic": 54029.992027151144,
    "segmented_bic": 18673.173317643443,
    "delta_bic": 35356.8187095077,
    "bootstrap_cp_iqr_years": 0.0,
    "is_significant": true
  },
  {
    "term": "pandemic",
    "corpus": "eng-us-2020",
    "change_points": [
      1981,
      2005
    ],
    "segment_slopes_per_decade": [
      0.07101066301370894,
      0.9155388397452207,
      -0.3090656345812815
    ],
    "null_bic": 328779.95006962423,
    "segmented_bic": 62050.13973161513,
    "delta_bic": 266729.8103380091,
    "bootstrap_cp_iqr_years": 0.0,
    "is_significant": true
  },
  {
    "term": "influenza",
    "corpus": "eng-gb-2020",
    "change_points": [
      1890,
      1918
    ],
    "segment_slopes_per_decade": [
      0.06110365633131327,
      -0.3747808519952492,
      -0.08291129092858672
    ],
    "null_bic": 409065.0204553799,
    "segmented_bic": 150723.42885943397,
    "delta_bic": 258341.59159594594,
    "bootstrap_cp_iqr_years": 0.0,
    "is_significant": true
  },
  {
    "term": "influenza",
    "corpus": "eng-us-2020",
    "change_points": [
      1916,
      1924
    ],
    "segment_slopes_per_decade": [
      0.20166106612863988,
      0.5632438859541585,
      0.04099009086758291
    ],
    "null_bic": 1782412.1949269332,
    "segmented_bic": 810378.2568090442,
    "delta_bic": 972033.938117889,
    "bootstrap_cp_iqr_years": 0.0,
    "is_significant": true
  },
  {
    "term": "computer",
    "corpus": "eng-gb-2020",
    "change_points": [
      1956,
      1984
    ],
    "segment_slopes_per_decade": [
      0.3189236524918568,
      0.5834650671267548,
      -0.3421694602578361
    ],
    "null_bic": 7215860.982421669,
    "segmented_bic": 329344.197717979,
    "delta_bic": 6886516.784703691,
    "bootstrap_cp_iqr_years": 0.0,
    "is_significant": true
  },
  {
    "term": "computer",
    "corpus": "eng-us-2020",
    "change_points": [
      1959,
      1985
    ],
    "segment_slopes_per_decade": [
      0.6983718713787905,
      0.5628348428442993,
      -0.32205227274401893
    ],
    "null_bic": 44535500.96317544,
    "segmented_bic": 1581775.0612304513,
    "delta_bic": 42953725.90194499,
    "bootstrap_cp_iqr_years": 0.0,
    "is_significant": true
  },
  {
    "term": "radio",
    "corpus": "eng-gb-2020",
    "change_points": [
      1900,
      1950
    ],
    "segment_slopes_per_decade": [
      0.15356448430994782,
      0.6041311332001382,
      -0.09082888097305229
    ],
    "null_bic": 4554640.850305003,
    "segmented_bic": 221505.45978628736,
    "delta_bic": 4333135.390518716,
    "bootstrap_cp_iqr_years": 0.0,
    "is_significant": true
  },
  {
    "term": "radio",
    "corpus": "eng-us-2020",
    "change_points": [
      1921,
      1935
    ],
    "segment_slopes_per_decade": [
      0.8543175205049578,
      0.5901246630809737,
      -0.10697306317264524
    ],
    "null_bic": 25655840.203762464,
    "segmented_bic": 1448391.672371256,
    "delta_bic": 24207448.531391207,
    "bootstrap_cp_iqr_years": 0.0,
    "is_significant": true
  },
  {
    "term": "television",
    "corpus": "eng-gb-2020",
    "change_points": [
      1957,
      2005
    ],
    "segment_slopes_per_decade": [
      1.081527178614346,
      0.0724980970830323,
      -0.36802296462842254
    ],
    "null_bic": 3236912.9142536363,
    "segmented_bic": 194035.02014945488,
    "delta_bic": 3042877.8941041813,
    "bootstrap_cp_iqr_years": 0.0,
    "is_significant": true
  },
  {
    "term": "television",
    "corpus": "eng-us-2020",
    "change_points": [
      1954,
      2008
    ],
    "segment_slopes_per_decade": [
      1.303497834589172,
      0.02903256601603296,
      -0.38896649430871144
    ],
    "null_bic": 12720179.702933181,
    "segmented_bic": 609341.0811819498,
    "delta_bic": 12110838.621751232,
    "bootstrap_cp_iqr_years": 0.0,
    "is_significant": true
  }
]
```
