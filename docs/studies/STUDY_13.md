# STUDY_13: Cross-Regional Structural VAR, Impulse Responses, and Granger Spillovers

- Run ID: `study-full`
- Profile: `full`
- Lexicon Hash: `38172384bc7e368ff1676225231f554660d821fc5ffeeca7c7efbacb84d9a3bb`

## Quantitative Results

```json
{
  "var_spillover": {
    "probe_term": "computer",
    "years_span": [
      1811,
      2019
    ],
    "n_diff_obs": 177,
    "stable_max_eigen_mod": 0.5748,
    "bic": -8.7785,
    "irf_shock_0_to_1": {
      "horizon": 6,
      "shock_channel": "eng-us-2020",
      "response_channel": "eng-gb-2020",
      "point_irf": [
        0.05173,
        0.024071,
        0.017316,
        -0.023396,
        0.013758,
        -0.006183,
        0.00265
      ],
      "cumulative_irf": [
        0.05173,
        0.075802,
        0.093118,
        0.069723,
        0.08348,
        0.077297,
        0.079947
      ],
      "ci90_low": [
        0.01671,
        -0.01592,
        -0.014057,
        -0.045819,
        -0.003111,
        -0.016019,
        -0.001819
      ],
      "ci90_high": [
        0.087432,
        0.056934,
        0.048053,
        0.003625,
        0.027266,
        0.003032,
        0.007878
      ],
      "peak_horizon": 0,
      "peak_response": 0.05173048012458804
    },
    "fevd": {
      "horizon": 8,
      "channels": [
        "eng-us-2020",
        "eng-gb-2020",
        "eng-fiction-2020"
      ],
      "fevd_matrix": [
        [
          0.9883,
          0.005,
          0.0067
        ],
        [
          0.0767,
          0.8869,
          0.0364
        ],
        [
          0.0389,
          0.0391,
          0.9221
        ]
      ]
    }
  },
  "granger_network": {
    "corpus_names": [
      "eng-us-2020",
      "eng-gb-2020",
      "eng-fiction-2020"
    ],
    "horizon_h": 6,
    "lag_p": 2,
    "to_others_pct": {
      "eng-us-2020": 11.3,
      "eng-gb-2020": 10.21,
      "eng-fiction-2020": 7.34
    },
    "from_others_pct": {
      "eng-us-2020": 9.28,
      "eng-gb-2020": 12.18,
      "eng-fiction-2020": 7.39
    },
    "net_transmitter_pct": {
      "eng-us-2020": 2.03,
      "eng-gb-2020": -1.98,
      "eng-fiction-2020": -0.05
    },
    "total_spillover_index_pct": 9.62
  }
}
```
