PYTHON ?= python3
VENV   ?= .venv
BIN    := $(VENV)/bin

.PHONY: setup test gates-cheap clean

# One command on a fresh clone: build the venv, run the tests, rerun every gate's cheap checks.
test: setup
	$(BIN)/pytest -q
	$(MAKE) gates-cheap

setup: $(VENV)/.stamp

$(VENV)/.stamp: requirements-dev.txt
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -q -r requirements-dev.txt
	touch $@

# Old gates keep running: every gate's cheap checks must still pass. P3 is left out: its APPS splits were never built, because the
# MapCoder build was dropped before P3 passed (decisions.md, 2026-12-20).
gates-cheap: setup
	@for g in gates/p0.py gates/p1.py gates/p2.py gates/q*.py; do \
		$(BIN)/python -m gates.$$(basename $$g .py) --cheap || exit 1; \
	done

clean:
	rm -rf $(VENV) .pytest_cache runs
