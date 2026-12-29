VENV   ?= .venv
# Only used when uv isn't installed: the first of these there is.
PYTHON ?= $(firstword $(foreach p,python3.11 python3.12 python3.13 python3.14 python3,$(shell command -v $(p) 2>/dev/null)))
BIN    := $(VENV)/bin
HOST   ?= 127.0.0.1
PORT   ?= 8000

# Set these on the command line: make solve WINDOW=2026-12-22T10:00Z
# They ignore the environment, where WSL sets NAME to the machine's name.
NAME    =
WINDOW  =
FIELD   = field.npz
GEOJSON = sol.geojson
OBS     = $(HOME)/.cache/areaqnh/bom-obs.csv
ARGS    =
need_window = $(if $(WINDOW),,$(error Say which window, e.g. make $@ WINDOW=2026-12-22T10:00Z))

# Names the C library that the last build made for this .venv's Python.
C_STAMP := $(VENV)/c-kernels

.PHONY: help install serve example demo fetch-field fetch-obs solve verify check-sources
.PHONY: test test-quick lint hardcases baselines clean

help:  ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

# AREAQNH_NATIVE=0 here because the C code is compiled below, once.
$(BIN)/areaqnh: pyproject.toml
	@if command -v uv >/dev/null 2>&1; then \
		uv venv --allow-existing --python '>=3.11' $(VENV) && \
		AREAQNH_NATIVE=0 uv pip install --python $(BIN)/python -e ".[dev]"; \
	else \
		$(PYTHON) -m venv $(VENV) && \
		AREAQNH_NATIVE=0 $(BIN)/pip install -e ".[dev]"; \
	fi
	@touch $@

# Compiled again when the source or the build script is newer (after a git
# pull, say), or when the library is missing. With no C compiler this
# carries on, and the solver runs without it, more slowly.
$(C_STAMP): src/areaqnh/_kernels.c hatch_build.py $(BIN)/areaqnh
	@$(BIN)/python hatch_build.py || true
	@ls src/areaqnh/_kernels*.so > $@ 2>/dev/null || true

ifeq ($(wildcard $(shell cat $(C_STAMP) 2>/dev/null)),)
.PHONY: $(C_STAMP)
endif

install: $(C_STAMP)  ## Create or update .venv and compile the C code

serve: install  ## Run the map page (HOST=127.0.0.1 PORT=8000)
	$(BIN)/areaqnh serve --host $(HOST) --port $(PORT) $(ARGS)

example: install  ## Solve past events and check them (NAME=tc-zelia, or all)
	$(BIN)/areaqnh example $(NAME) $(ARGS)

demo: install  ## Solve made-up scenarios into examples/output/
	$(BIN)/areaqnh demo $(ARGS)

fetch-field: install  ## Download a forecast (WINDOW=... FIELD=field.npz)
	$(need_window)$(BIN)/areaqnh fetch-field --window $(WINDOW) --out $(FIELD) $(ARGS)

fetch-obs: install  ## Download the latest station QNH (OBS=~/.cache/areaqnh/bom-obs.csv)
	$(BIN)/areaqnh fetch-obs --out $(OBS) $(ARGS)

solve: install  ## Issue one window (WINDOW=... FIELD=field.npz GEOJSON=sol.geojson)
	$(need_window)$(BIN)/areaqnh solve --window $(WINDOW) --field $(FIELD) --geojson $(GEOJSON) $(ARGS)

verify: install  ## Score a solution against observations (GEOJSON=... OBS=...)
	$(BIN)/areaqnh verify --solution $(GEOJSON) --obs $(OBS) $(ARGS)

check-sources: install  ## Try each ECMWF source and the BoM observations
	$(BIN)/areaqnh check-sources $(ARGS)

test: install  ## Run every test
	$(BIN)/pytest -q $(ARGS)

test-quick: install  ## Run all but the 0.1 degree hard cases
	$(BIN)/pytest -q -m "not slow" $(ARGS)

lint: install  ## Check the code with ruff
	$(BIN)/ruff check .

hardcases: install  ## Solve the hard cases and print the table (NAME=today-22dec, or all)
	$(BIN)/python tests/hardcases/run.py $(NAME) $(ARGS)

baselines: install  ## Accept an intended change in the hard cases
	$(BIN)/python tests/hardcases/run.py --update-baselines $(NAME) $(ARGS)

clean:  ## Remove the venv, the demo's output and build/test caches
	rm -rf $(VENV) .pytest_cache dist examples/output
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
