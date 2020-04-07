# STUDY_05: Censoring (>40 Floor) vs Zero-Filling Bias in Count Models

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
    "model_family": "negbin_censored_nb2",
    "intercept": -2.5376799009327606,
    "slope_per_decade": 0.270094493833546,
    "dispersion_alpha": 0.6586723081396473,
    "deviance": 2353.071349372624,
    "aic": 2359.071349372624,
    "bic": 2369.252232011681,
    "censored_years_modeled": 24,
    "slope_ci_low": 0.18308527915160744,
    "slope_ci_high": 0.4089042660557676,
    "converged": true,
    "naive_zerofill_slope": 0.3210420512077522,
    "abs_zerofill_bias": 0.0509475573742062,
    "multi_window_slopes": {
      "5": -0.1557314308358606,
      "10": -0.22343311517848807,
      "20": 0.255804711647689,
      "40": 0.7372842230730638
    },
    "eb_shrunk_slope": 0.2816884471829461
  },
  {
    "term": "pandemic",
    "corpus": "eng-us-2020",
    "model_family": "negbin_censored_nb2",
    "intercept": -2.503571393137136,
    "slope_per_decade": 0.26577910796800536,
    "dispersion_alpha": 0.6488573693231877,
    "deviance": 2671.6999521049343,
    "aic": 2677.6999521049343,
    "bic": 2687.8808347439913,
    "censored_years_modeled": 35,
    "slope_ci_low": 0.15404659858914993,
    "slope_ci_high": 0.5482523468142179,
    "converged": true,
    "naive_zerofill_slope": 0.4097914460452341,
    "abs_zerofill_bias": 0.14401233807722874,
    "multi_window_slopes": {
      "5": 0.389681829595819,
      "10": -0.2195270128428911,
      "20": 0.49366730020637406,
      "40": 0.8918992567477793
    },
    "eb_shrunk_slope": 0.2950981358547919
  },
  {
    "term": "influenza",
    "corpus": "eng-gb-2020",
    "model_family": "negbin_censored_nb2",
    "intercept": 0.9140134335548672,
    "slope_per_decade": 0.10552895385538046,
    "dispersion_alpha": 0.5194989985613738,
    "deviance": 3942.4482842125967,
    "aic": 3948.4482842125967,
    "bic": 3958.6291668516537,
    "censored_years_modeled": 0,
    "slope_ci_low": 0.02495376807100206,
    "slope_ci_high": 0.05660189038346439,
    "converged": true,
    "naive_zerofill_slope": 0.03920326913140899,
    "abs_zerofill_bias": 0.06632568472397146,
    "multi_window_slopes": {
      "5": -0.0668949914964807,
      "10": -0.35280785901478817,
      "20": 0.02269248893152659,
      "40": 0.05936097039861718
    },
    "eb_shrunk_slope": 0.10997152220115279
  },
  {
    "term": "influenza",
    "corpus": "eng-us-2020",
    "model_family": "negbin_censored_nb2",
    "intercept": 0.9544656159492418,
    "slope_per_decade": 0.11097570316861292,
    "dispersion_alpha": 0.43681230725435366,
    "deviance": 4230.338769967548,
    "aic": 4236.338769967548,
    "bic": 4246.519652606605,
    "censored_years_modeled": 0,
    "slope_ci_low": -0.016351682604351107,
    "slope_ci_high": 0.07068026314315264,
    "converged": true,
    "naive_zerofill_slope": 0.026970065691658975,
    "abs_zerofill_bias": 0.08400563747695394,
    "multi_window_slopes": {
      "5": -0.13923444281416897,
      "10": -0.014800331766948874,
      "20": 0.2941613071810113,
      "40": 0.2423733719198115
    },
    "eb_shrunk_slope": 0.11631183562576497
  },
  {
    "term": "computer",
    "corpus": "eng-gb-2020",
    "model_family": "negbin_censored_nb2",
    "intercept": 0.9502061514244692,
    "slope_per_decade": 0.3896446394912916,
    "dispersion_alpha": 1.4786768852700056,
    "deviance": 3981.4791174316897,
    "aic": 3987.4791174316897,
    "bic": 3997.6600000707467,
    "censored_years_modeled": 0,
    "slope_ci_low": 0.20602737084574296,
    "slope_ci_high": 0.44794296524920424,
    "converged": true,
    "naive_zerofill_slope": 0.2458759965675397,
    "abs_zerofill_bias": 0.14376864292375188,
    "multi_window_slopes": {
      "5": -0.1690207516738944,
      "10": -0.1850787332803641,
      "20": -0.39116996472909954,
      "40": -0.28755971196408603
    },
    "eb_shrunk_slope": 0.3854336774098631
  },
  {
    "term": "computer",
    "corpus": "eng-us-2020",
    "model_family": "negbin_censored_nb2",
    "intercept": 1.7747076506430546,
    "slope_per_decade": 0.3282760715991213,
    "dispersion_alpha": 1.9771578519836621,
    "deviance": 4552.996288852564,
    "aic": 4558.996288852564,
    "bic": 4569.177171491621,
    "censored_years_modeled": 3,
    "slope_ci_low": 0.20037693523849803,
    "slope_ci_high": 0.43519514590776626,
    "converged": true,
    "naive_zerofill_slope": 0.24418298285606052,
    "abs_zerofill_bias": 0.08409308874306079,
    "multi_window_slopes": {
      "5": -0.6649947377567411,
      "10": -0.5316689523217902,
      "20": -0.4493706678078166,
      "40": -0.28572353779101567
    },
    "eb_shrunk_slope": 0.33269785959458237
  },
  {
    "term": "radio",
    "corpus": "eng-gb-2020",
    "model_family": "negbin_censored_nb2",
    "intercept": 1.6087339497833575,
    "slope_per_decade": 0.4322979592627717,
    "dispersion_alpha": 1.0312778173748476,
    "deviance": 4296.150961303713,
    "aic": 4302.150961303713,
    "bic": 4312.33184394277,
    "censored_years_modeled": 0,
    "slope_ci_low": 0.1286872642817825,
    "slope_ci_high": 0.24346447238273533,
    "converged": true,
    "naive_zerofill_slope": 0.15799717481008727,
    "abs_zerofill_bias": 0.27430078445268447,
    "multi_window_slopes": {
      "5": -0.2533873548857968,
      "10": -0.2337534155489076,
      "20": -0.24194475687132902,
      "40": -0.16487847041282352
    },
    "eb_shrunk_slope": 0.4296687956102896
  },
  {
    "term": "radio",
    "corpus": "eng-us-2020",
    "model_family": "negbin_censored_nb2",
    "intercept": 2.4770913650039708,
    "slope_per_decade": 0.32779314351798033,
    "dispersion_alpha": 1.8473791843598777,
    "deviance": 4891.631044053665,
    "aic": 4897.631044053665,
    "bic": 4907.811926692722,
    "censored_years_modeled": 1,
    "slope_ci_low": 0.045966010992566766,
    "slope_ci_high": 0.13597526574495206,
    "converged": true,
    "naive_zerofill_slope": 0.08514292084954717,
    "abs_zerofill_bias": 0.24265022266843317,
    "multi_window_slopes": {
      "5": -0.2510357436850805,
      "10": -0.3054323101066176,
      "20": -0.3082851353307866,
      "40": -0.12882590847232447
    },
    "eb_shrunk_slope": 0.32854002196779564
  }
]
```
