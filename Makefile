.PHONY: bootstrap doctor build test data demo bench stress docs acceptance verify release corpus lexicon index study train atlas clean-cache

SHELL := /bin/zsh
export CARGO_HTTP_CAINFO ?= $(SSL_CERT_FILE)
export PYTHONPATH := $(CURDIR)/python
PROFILE ?= demo
RUN_ID ?= dev-$(shell date +%Y%m%dT%H%M%S)
EVIDENCE ?= evidence/runs/latest
RUST_BIN := target/release/wordstrata
PYTHON := .venv/bin/python

bootstrap:
	uv venv .venv --python python3
	uv pip install --python $(PYTHON) -e ".[dev]"
	cd web && npm install

doctor:
	@$(PYTHON) scripts/doctor.py

build:
	cargo build --release --workspace
	cd web && npm run build

test:
	cargo test --workspace
	$(PYTHON) -m pytest python/tests
	cd web && npm test
	$(PYTHON) scripts/prose_lint.py

lexicon:
	$(RUST_BIN) ingest-lexicon --out data/index/lexicon.wslx --manifest data/index/lexicon_manifest.json

corpus:
	$(RUST_BIN) stream-corpus --profile $(PROFILE) --lexicon data/index/lexicon.wslx --out-dir data/index

index: lexicon corpus

data: index
	$(RUST_BIN) ingest-reference --out-dir data/reference

demo: build
	$(PYTHON) scripts/run_demo.py

study:
	$(PYTHON) -m wordstrata_lab.cli study --profile $(PROFILE) --out-dir evidence/studies

train:
	$(PYTHON) -m wordstrata_lab.cli train --profile $(PROFILE) --out-dir data/models

atlas: build
	$(RUST_BIN) serve --index-dir data/index --reference-dir data/reference --web-dir web/dist --port 8787

bench: build
	$(RUST_BIN) benchmark --index-dir data/index --out evidence/bench_rust.json
	$(PYTHON) -m wordstrata_lab.cli bench --out evidence/bench_lab.json

stress: build
	$(RUST_BIN) stress --index-dir data/index --out evidence/stress.json

docs:
	$(PYTHON) scripts/render_diagrams.py
	$(PYTHON) scripts/prose_lint.py

acceptance: build
	$(PYTHON) -m wordstrata_lab.cli acceptance --run-id $(RUN_ID) --profile $(PROFILE)

verify:
	$(PYTHON) -m wordstrata_lab.verifier --evidence $(EVIDENCE) --binary $(RUST_BIN) --index-dir data/index --run-negative-controls

release: docs test
	$(PYTHON) scripts/package_release.py --out-dir release
