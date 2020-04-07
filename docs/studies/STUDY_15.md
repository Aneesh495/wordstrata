# STUDY_15: Kalman State-Space Trends, Synthetic Controls, and Interrupted Time Series

- Run ID: `study-full`
- Profile: `full`
- Lexicon Hash: `38172384bc7e368ff1676225231f554660d821fc5ffeeca7c7efbacb84d9a3bb`

## Quantitative Results

```json
{
  "state_space_trends": [
    {
      "term": "computer",
      "corpus": "eng-gb-2020",
      "observed_years": 220,
      "log_likelihood": 15.407,
      "sigma_obs": 0.2,
      "sigma_level": 0.1095,
      "sigma_slope": 0.0283,
      "final_smoothed_ppm": 52.7801,
      "final_slope_ppm_per_yr": -0.02306
    },
    {
      "term": "algorithm",
      "corpus": "eng-gb-2020",
      "observed_years": 219,
      "log_likelihood": 45.4,
      "sigma_obs": 0.2,
      "sigma_level": 0.1095,
      "sigma_slope": 0.0283,
      "final_smoothed_ppm": 12.0465,
      "final_slope_ppm_per_yr": -0.01775
    },
    {
      "term": "internet",
      "corpus": "eng-gb-2020",
      "observed_years": 216,
      "log_likelihood": 4.057,
      "sigma_obs": 0.2,
      "sigma_level": 0.1095,
      "sigma_slope": 0.0283,
      "final_smoothed_ppm": 49.999,
      "final_slope_ppm_per_yr": -0.00064
    },
    {
      "term": "freedom",
      "corpus": "eng-gb-2020",
      "observed_years": 220,
      "log_likelihood": 58.227,
      "sigma_obs": 0.2,
      "sigma_level": 0.1095,
      "sigma_slope": 0.0283,
      "final_smoothed_ppm": 89.0638,
      "final_slope_ppm_per_yr": 0.01046
    },
    {
      "term": "science",
      "corpus": "eng-gb-2020",
      "observed_years": 220,
      "log_likelihood": 55.03,
      "sigma_obs": 0.2,
      "sigma_level": 0.1095,
      "sigma_slope": 0.0283,
      "final_smoothed_ppm": 146.4752,
      "final_slope_ppm_per_yr": -0.00268
    },
    {
      "term": "telephone",
      "corpus": "eng-gb-2020",
      "observed_years": 219,
      "log_likelihood": -3.084,
      "sigma_obs": 0.2,
      "sigma_level": 0.1095,
      "sigma_slope": 0.0283,
      "final_smoothed_ppm": 18.7508,
      "final_slope_ppm_per_yr": -0.0605
    }
  ],
  "synthetic_control_internet": {},
  "interrupted_time_series_1990": [
    {
      "term": "computer",
      "intervention_year": 1990,
      "n_obs": 220,
      "pre_trend_slope_per_dec": 4.256560795854935,
      "level_shift_beta2": 76.94668971557023,
      "se_level_hac": 14.860376912583996,
      "p_value_level": 2.2430488810905074e-07,
      "slope_change_beta3_per_dec": -35.2309949326391,
      "se_slope_change_hac": 2.368374716421795,
      "p_value_slope_change": 4.747101332831656e-50,
      "counterfactual_at_end": 68.67216594436647,
      "observed_at_end": 55.288036196477094,
      "cumulative_excess": 775.8524118973038,
      "placebo_false_positive_rate": 1.0
    },
    {
      "term": "algorithm",
      "intervention_year": 1990,
      "n_obs": 219,
      "pre_trend_slope_per_dec": 0.32072510258167847,
      "level_shift_beta2": 15.087892995175347,
      "se_level_hac": 1.6720201946994366,
      "p_value_level": 1.817577285839518e-19,
      "slope_change_beta3_per_dec": -2.7998588737216683,
      "se_slope_change_hac": 0.2768926165674739,
      "p_value_slope_change": 4.901920714253037e-24,
      "counterfactual_at_end": 5.146559112008354,
      "observed_at_end": 11.665001165527459,
      "cumulative_excess": 330.84292884836776,
      "placebo_false_positive_rate": 1.0
    },
    {
      "term": "freedom",
      "intervention_year": 1990,
      "n_obs": 220,
      "pre_trend_slope_per_dec": 1.120781795712149,
      "level_shift_beta2": 9.981980591732281,
      "se_level_hac": 4.217243444540024,
      "p_value_level": 0.01793562891408576,
      "slope_change_beta3_per_dec": 3.0647219226599005,
      "se_slope_change_hac": 1.4965445608248207,
      "p_value_slope_change": 0.040573183611380695,
      "counterfactual_at_end": 69.61204503194688,
      "observed_at_end": 90.8568880601134,
      "cumulative_excess": 432.77482138767317,
      "placebo_false_positive_rate": 0.6666666666666666
    },
    {
      "term": "telephone",
      "intervention_year": 1990,
      "n_obs": 219,
      "pre_trend_slope_per_dec": 7.246568933122498,
      "level_shift_beta2": -9.018712773021146,
      "se_level_hac": 6.75327755581577,
      "p_value_level": 0.1817267719641109,
      "slope_change_beta3_per_dec": -38.09319482267092,
      "se_slope_change_hac": 2.661788037124157,
      "p_value_slope_change": 1.8645859164758543e-46,
      "counterfactual_at_end": 127.68425463055425,
      "observed_at_end": 19.048273149278778,
      "cumulative_excess": -1927.6153579768206,
      "placebo_false_positive_rate": 0.8333333333333334
    }
  ],
  "block_bootstrap_means": [
    {
      "term": "computer",
      "block_len": 5,
      "mean_est": 25.5894,
      "ci95": [
        12.0157,
        47.0591
      ]
    },
    {
      "term": "algorithm",
      "block_len": 5,
      "mean_est": 3.1611,
      "ci95": [
        1.136,
        5.4676
      ]
    },
    {
      "term": "freedom",
      "block_len": 5,
      "mean_est": 59.3066,
      "ci95": [
        54.2877,
        65.665
      ]
    },
    {
      "term": "telephone",
      "block_len": 5,
      "mean_est": 39.8881,
      "ci95": [
        27.676,
        59.3983
      ]
    }
  ],
  "functional_pca": {
    "n_curves": 63,
    "terms": [
      "freedom",
      "liberty",
      "democracy",
      "science",
      "computer",
      "technology",
      "algorithm",
      "pandemic",
      "influenza",
      "epidemic",
      "vaccine",
      "radio"
    ],
    "explained_variance_ratios": [
      0.6086,
      0.282,
      0.0646
    ],
    "cluster_assignments": [
      0,
      1,
      0,
      2,
      2,
      2,
      0,
      0,
      1,
      1,
      0,
      2
    ]
  }
}
```
