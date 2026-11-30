.PHONY: help setup demo evals part1 part3 test clean

help:
	@echo "make setup   - install deps (incl. rubberband CLI note) and playwright"
	@echo "make demo    - run the app end to end"
	@echo "make evals   - run the full eval harness over all clips + chat sessions"
	@echo "make part1   - run Part 1 (grid + click audition + sync + accuracy) on audio/"

setup:
	pip install cython
	pip install -r requirements.txt
	pip install --no-deps basic-pitch
	pip install https://github.com/CPJKU/beat_this/archive/main.zip
	pip install git+https://github.com/CPJKU/madmom.git
	playwright install chromium
	@echo ">> Also install the rubberband CLI: apt-get install rubberband-cli (or brew install rubberband)"

demo:
	@echo "TODO: wire up the app entrypoint"

evals:
	python -m evals.harness

part1:
	python -m core.part1 --audio audio/ --out out

part3:
	python -m core.part3 --demo --out out/part3

test:
	pytest -q
	node --test tests/js/*.test.mjs

clean:
	rm -rf grid_cache pycrossfade_annotations evals/results/*.wav
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
