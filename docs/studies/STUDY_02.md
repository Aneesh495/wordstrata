# STUDY_02: Denominator Audits and Historical Exposure Shifts

- **Run ID**: `study-full`
- **Executable Commit**: `f6dfca23c424206fc7abae558869731362e4c55d`
- **Profile**: `full`
- **Corpora Evaluated**: `eng-gb-2020, eng-us-2020, eng-2020, eng-fiction-2020, us-inaugural, us-state-union, brown-1961, openalex-en`

## Underlying Raw Evidence Snapshot

```json
{
  "eng-gb-2020": {
    "corpus": "eng-gb-2020",
    "year_min": 1500,
    "year_max": 2019,
    "active_years": 499,
    "zero_denominator_years": [],
    "total_tokens_sum": 336949621907,
    "total_volumes_sum": 2430001,
    "median_tokens_per_volume": 49574.32562442183,
    "p95_tokens_per_volume": 178584.6711351191,
    "pre_1900_share": 0.3190280110231719,
    "post_2000_share": 0.22953395312711364,
    "war_dip_1914_1918_pct": -26.964320681748475,
    "war_dip_1939_1945_pct": -36.242723807859,
    "post_2009_shift_pct": 35.96725451212729
  },
  "eng-us-2020": {
    "corpus": "eng-us-2020",
    "year_min": 1500,
    "year_max": 2019,
    "active_years": 470,
    "zero_denominator_years": [],
    "total_tokens_sum": 1167151968579,
    "total_volumes_sum": 9018631,
    "median_tokens_per_volume": 116298.31572769953,
    "p95_tokens_per_volume": 197379.33795890183,
    "pre_1900_share": 0.09970453770015926,
    "post_2000_share": 0.22085243353685236,
    "war_dip_1914_1918_pct": 3.9763799655798926,
    "war_dip_1939_1945_pct": 10.316541241233583,
    "post_2009_shift_pct": -30.01361181226266
  },
  "eng-2020": {
    "corpus": "eng-2020",
    "year_min": 1500,
    "year_max": 2019,
    "active_years": 509,
    "zero_denominator_years": [],
    "total_tokens_sum": 1997512402342,
    "total_volumes_sum": 16641261,
    "median_tokens_per_volume": 48199.93846153846,
    "p95_tokens_per_volume": 172214.8760802568,
    "pre_1900_share": 0.1291688672588398,
    "post_2000_share": 0.2775975458734907,
    "war_dip_1914_1918_pct": -2.487759389955337,
    "war_dip_1939_1945_pct": -1.5696955138542676,
    "post_2009_shift_pct": 1.4882466636568576
  },
  "eng-fiction-2020": {
    "corpus": "eng-fiction-2020",
    "year_min": 1562,
    "year_max": 2019,
    "active_years": 399,
    "zero_denominator_years": [],
    "total_tokens_sum": 158981617587,
    "total_volumes_sum": 1723032,
    "median_tokens_per_volume": 90684.05830418125,
    "p95_tokens_per_volume": 159237.84829333713,
    "pre_1900_share": 0.06604634932245528,
    "post_2000_share": 0.6586777699673048,
    "war_dip_1914_1918_pct": -19.346293984082493,
    "war_dip_1939_1945_pct": -19.462647799963797,
    "post_2009_shift_pct": 114.05165245698426
  },
  "us-inaugural": {
    "corpus": "us-inaugural",
    "year_min": 1789,
    "year_max": 2021,
    "active_years": 59,
    "zero_denominator_years": [],
    "total_tokens_sum": 138035,
    "total_volumes_sum": 59,
    "median_tokens_per_volume": 2103.0,
    "p95_tokens_per_volume": 4504.199999999998,
    "pre_1900_share": 0.5206867823378128,
    "post_2000_share": 0.0883326692505524,
    "war_dip_1914_1918_pct": -57.07276040936492,
    "war_dip_1939_1945_pct": -47.48618784530387,
    "post_2009_shift_pct": -3.1939040207522735
  },
  "us-state-union": {
    "corpus": "us-state-union",
    "year_min": 1945,
    "year_max": 2006,
    "active_years": 61,
    "zero_denominator_years": [],
    "total_tokens_sum": 351414,
    "total_volumes_sum": 65,
    "median_tokens_per_volume": 5013.0,
    "p95_tokens_per_volume": 8254.0,
    "pre_1900_share": 0.0,
    "post_2000_share": 0.12009197129311866,
    "war_dip_1914_1918_pct": null,
    "war_dip_1939_1945_pct": null,
    "post_2009_shift_pct": null
  },
  "brown-1961": {
    "corpus": "brown-1961",
    "year_min": 1961,
    "year_max": 1961,
    "active_years": 1,
    "zero_denominator_years": [],
    "total_tokens_sum": 1022925,
    "total_volumes_sum": 500,
    "median_tokens_per_volume": 2045.85,
    "p95_tokens_per_volume": 2045.85,
    "pre_1900_share": 0.0,
    "post_2000_share": 0.0,
    "war_dip_1914_1918_pct": null,
    "war_dip_1939_1945_pct": null,
    "post_2009_shift_pct": null
  },
  "openalex-en": {
    "corpus": "openalex-en",
    "year_min": 1900,
    "year_max": 2019,
    "active_years": 120,
    "zero_denominator_years": [],
    "total_tokens_sum": 4324648,
    "total_volumes_sum": 23999,
    "median_tokens_per_volume": 177.58749999999998,
    "p95_tokens_per_volume": 220.50749999999996,
    "pre_1900_share": 0.0,
    "post_2000_share": 0.19382317358545711,
    "war_dip_1914_1918_pct": 1.073525643168325,
    "war_dip_1939_1945_pct": -8.89410272850731,
    "post_2009_shift_pct": 21.22039199664285
  }
}
```
