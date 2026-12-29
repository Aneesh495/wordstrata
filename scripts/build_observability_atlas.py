"""Publish only allowlisted factual aggregates from the tracked historical receipt."""
import hashlib
import json
import os
from pathlib import Path
import sys

source = Path("evidence/studies/studies_summary.json")
raw = source.read_bytes()
report = json.loads(raw)
ids = ("eng-2020", "eng-us-2020", "eng-gb-2020", "eng-fiction-2020", "us-inaugural",
       "us-state-union", "brown-1961", "openalex-en")
keys = ("year_min", "year_max", "active_years", "total_tokens_sum", "total_volumes_sum",
        "median_tokens_per_volume", "pre_1900_share", "post_2000_share")
records = []
for key in ids:
    audit = report["denominator_audits"][key]
    assert audit["corpus"] == key
    assert all(isinstance(audit[k], (int, float)) for k in keys)
    records.append({"corpus": key, **{k: audit[k] for k in keys}})
result = {"site_revision": os.environ["GITHUB_SHA"], "reported_executable_commit": report["executable_commit"],
          "receipt_sha256": hashlib.sha256(raw).hexdigest(), "records": records}
Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
print("Eight allowlisted historical aggregate rows from exact tracked public study receipt; no raw corpus copied.")
