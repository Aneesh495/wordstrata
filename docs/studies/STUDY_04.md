# STUDY_04: OCR Artifacts (Medial Long-s) and Volume Concentration

- **Run ID**: `study-full`
- **Executable Commit**: `f6dfca23c424206fc7abae558869731362e4c55d`
- **Profile**: `full`
- **Corpora Evaluated**: `eng-gb-2020, eng-us-2020, eng-2020, eng-fiction-2020, us-inaugural, us-state-union, brown-1961, openalex-en`

## Underlying Raw Evidence Snapshot

```json
{
  "ocr": [
    {
      "artifact_term": "beft",
      "clean_term": "best",
      "corpus": "eng-gb-2020",
      "pre_1820_artifact_share": 0.07771266833435657,
      "mid_1850_artifact_share": 0.00034076099358021166,
      "post_1900_artifact_share": 0.00015876379121902676,
      "transition_midpoint_year": 1799,
      "caveat": "Aggregate ngram counts cannot separate original-edition long-s typography from later reprints with misdated publication metadata, nor disambiguate homographs such as OCR 'fame' vs legitimate noun 'fame'."
    },
    {
      "artifact_term": "muft",
      "clean_term": "must",
      "corpus": "eng-gb-2020",
      "pre_1820_artifact_share": 0.09274763552839986,
      "mid_1850_artifact_share": 0.00018712784278602986,
      "post_1900_artifact_share": 0.00014753685647898168,
      "transition_midpoint_year": 1799,
      "caveat": "Aggregate ngram counts cannot separate original-edition long-s typography from later reprints with misdated publication metadata, nor disambiguate homographs such as OCR 'fame' vs legitimate noun 'fame'."
    },
    {
      "artifact_term": "fuch",
      "clean_term": "such",
      "corpus": "eng-gb-2020",
      "pre_1820_artifact_share": 0.12939125270962984,
      "mid_1850_artifact_share": 0.000368206953426044,
      "post_1900_artifact_share": 0.00019663011874592782,
      "transition_midpoint_year": 1799,
      "caveat": "Aggregate ngram counts cannot separate original-edition long-s typography from later reprints with misdated publication metadata, nor disambiguate homographs such as OCR 'fame' vs legitimate noun 'fame'."
    },
    {
      "artifact_term": "fame",
      "clean_term": "same",
      "corpus": "eng-gb-2020",
      "pre_1820_artifact_share": 0.5800844883855962,
      "mid_1850_artifact_share": 0.030694495084447136,
      "post_1900_artifact_share": 0.02135194722408448,
      "transition_midpoint_year": 1819,
      "caveat": "Aggregate ngram counts cannot separate original-edition long-s typography from later reprints with misdated publication metadata, nor disambiguate homographs such as OCR 'fame' vs legitimate noun 'fame'."
    }
  ],
  "concentration": [
    {
      "term": "freedom",
      "corpus": "eng-gb-2020",
      "mean_matches_per_volume": 8.998805432638662,
      "p95_matches_per_volume": 10.632127434772427,
      "max_matches_per_volume": 12.581541435129258,
      "peak_burst_year": 1942,
      "freq_vs_vol_spearman_r": 0.34303676993901067
    },
    {
      "term": "computer",
      "corpus": "eng-gb-2020",
      "mean_matches_per_volume": 6.747235298748934,
      "p95_matches_per_volume": 21.043823560799932,
      "max_matches_per_volume": 23.353254359110874,
      "peak_burst_year": 1968,
      "freq_vs_vol_spearman_r": 0.8503094402246983
    },
    {
      "term": "pandemic",
      "corpus": "eng-gb-2020",
      "mean_matches_per_volume": 2.5423788362969226,
      "p95_matches_per_volume": 5.164424937203222,
      "max_matches_per_volume": 14.64864864864865,
      "peak_burst_year": 1933,
      "freq_vs_vol_spearman_r": 0.9209521093272512
    },
    {
      "term": "color",
      "corpus": "eng-gb-2020",
      "mean_matches_per_volume": 7.212905337876853,
      "p95_matches_per_volume": 10.291965476996264,
      "max_matches_per_volume": 33.712406015037594,
      "peak_burst_year": 1829,
      "freq_vs_vol_spearman_r": 0.7701983859176141
    },
    {
      "term": "democracy",
      "corpus": "eng-gb-2020",
      "mean_matches_per_volume": 6.677246214591261,
      "p95_matches_per_volume": 12.492988808249878,
      "max_matches_per_volume": 14.024035921817221,
      "peak_burst_year": 2003,
      "freq_vs_vol_spearman_r": 0.906074708030765
    },
    {
      "term": "transistor",
      "corpus": "eng-gb-2020",
      "mean_matches_per_volume": 4.048041225164326,
      "p95_matches_per_volume": 13.018359374999998,
      "max_matches_per_volume": 31.0,
      "peak_burst_year": 1941,
      "freq_vs_vol_spearman_r": 0.9061290442902467
    }
  ]
}
```
