# STUDY_12: External Validation Against OpenAlex, US Speeches, and Brown Corpus

- **Run ID**: `study-full`
- **Executable Commit**: `f6dfca23c424206fc7abae558869731362e4c55d`
- **Profile**: `full`
- **Corpora Evaluated**: `eng-gb-2020, eng-us-2020, eng-2020, eng-fiction-2020, us-inaugural, us-state-union, brown-1961, openalex-en`

## Underlying Raw Evidence Snapshot

```json
[
  {
    "term": "computer",
    "corpus": "openalex-en",
    "zero_gate_intercept": 2.2672290954648613,
    "zero_gate_slope": 0.8267643202391659,
    "count_intercept": 5.17548679943686,
    "count_slope": 0.13477113228147736,
    "log_likelihood": -297.33262269191374,
    "aic": 602.6652453838275,
    "bic": 613.8152123549556,
    "zero_fraction": 0.3416666666666667,
    "converged": true
  },
  {
    "term": "pandemic",
    "corpus": "openalex-en",
    "zero_gate_intercept": -1.9790817800465776,
    "zero_gate_slope": 0.03369977268135598,
    "count_intercept": 3.7350846387756675,
    "count_slope": -0.13738059219093787,
    "log_likelihood": -40.370287224641245,
    "aic": 88.74057444928249,
    "bic": 99.89054142041067,
    "zero_fraction": 0.9333333333333333,
    "converged": true
  },
  {
    "term": "freedom",
    "corpus": "openalex-en",
    "zero_gate_intercept": 2.0205655700118186,
    "zero_gate_slope": 0.1906665008736782,
    "count_intercept": 4.325754811534065,
    "count_slope": 0.002547301900377524,
    "log_likelihood": -252.29067294059774,
    "aic": 512.5813458811955,
    "bic": 523.7313128523236,
    "zero_fraction": 0.22499999999999998,
    "converged": true
  },
  {
    "term": "algorithm",
    "corpus": "openalex-en",
    "zero_gate_intercept": 1.5109137139777689,
    "zero_gate_slope": 1.6780278627049041,
    "count_intercept": 5.726112041015183,
    "count_slope": 0.15218125356138115,
    "log_likelihood": -292.02107718347304,
    "aic": 592.0421543669461,
    "bic": 603.1921213380742,
    "zero_fraction": 0.45833333333333337,
    "converged": true
  },
  {
    "term": "inflation",
    "corpus": "openalex-en",
    "zero_gate_intercept": -0.501005532782614,
    "zero_gate_slope": 0.2786950338023721,
    "count_intercept": 3.8047596535355526,
    "count_slope": -0.017353859396955888,
    "log_likelihood": -113.19717734103966,
    "aic": 234.39435468207932,
    "bic": 245.5443216532075,
    "zero_fraction": 0.725,
    "converged": true
  },
  {
    "term": "computer",
    "corpus": "us-state-union",
    "zero_gate_intercept": -3.295494993818867,
    "zero_gate_slope": 1.2810266538903894,
    "count_intercept": -6.309357347987562,
    "count_slope": 4.962968124569868,
    "log_likelihood": -14.015636678813099,
    "aic": 36.0312733576262,
    "bic": 44.47476881431945,
    "zero_fraction": 0.9344262295081968,
    "converged": true
  },
  {
    "term": "pandemic",
    "corpus": "us-state-union",
    "zero_gate_intercept": -29.487712693309962,
    "zero_gate_slope": -7.453170424581712e-09,
    "count_intercept": 0.0,
    "count_slope": 0.0,
    "log_likelihood": -1.2573036857950263e-07,
    "aic": 0.0,
    "bic": 0.0,
    "zero_fraction": 1.0,
    "converged": false
  },
  {
    "term": "freedom",
    "corpus": "us-state-union",
    "zero_gate_intercept": 4.013072828979899,
    "zero_gate_slope": 0.0036715199599052072,
    "count_intercept": 7.274263611432349,
    "count_slope": 0.031292919730422725,
    "log_likelihood": -268.99977671539824,
    "aic": 545.9995534307965,
    "bic": 554.4430488874897,
    "zero_fraction": 0.049180327868852514,
    "converged": true
  },
  {
    "term": "algorithm",
    "corpus": "us-state-union",
    "zero_gate_intercept": -29.487712693309962,
    "zero_gate_slope": -7.453170424581712e-09,
    "count_intercept": 0.0,
    "count_slope": 0.0,
    "log_likelihood": -1.2573036857950263e-07,
    "aic": 0.0,
    "bic": 0.0,
    "zero_fraction": 1.0,
    "converged": false
  },
  {
    "term": "inflation",
    "corpus": "us-state-union",
    "zero_gate_intercept": 2.2642764774474267,
    "zero_gate_slope": 0.05717856514116239,
    "count_intercept": 6.485526796272845,
    "count_slope": -0.08931036492856308,
    "log_likelihood": -172.81562166894216,
    "aic": 353.6312433378843,
    "bic": 362.07473879457757,
    "zero_fraction": 0.2295081967213115,
    "converged": true
  }
]
```
