.PHONY: install test report latency run fixtures screenshot

install:
	python -m pip install -e ".[dev]"

test:
	pytest -q

report:
	python bench/recogniser_report.py

latency:
	python bench/latency.py --trials 5

run:
	python -m voice_ai.server

fixtures:
	python scripts/make_fixtures.py

screenshot:
	python scripts/screenshot.py
