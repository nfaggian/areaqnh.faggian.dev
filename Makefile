VENV   ?= .venv
PYTHON ?= python3.11
BIN    := $(VENV)/bin
HOST   ?= 127.0.0.1
PORT   ?= 8000

# The compiled C kernels, for this checkout and this .venv's Python. The
# stamp lists the files the last build made.
C_SOURCES := src/areaqnh/_native.c src/areaqnh/_fast.c
C_STAMP   := $(VENV)/c-kernels

.PHONY: help install test lint serve demo clean

help:  ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

# AREAQNH_NATIVE=0 here because the C kernels are compiled below, once.
$(BIN)/areaqnh: pyproject.toml
	@if command -v uv >/dev/null 2>&1; then \
		uv venv --allow-existing --python '>=3.11' $(VENV) && \
		AREAQNH_NATIVE=0 uv pip install --python $(BIN)/python -e ".[dev]"; \
	else \
		$(PYTHON) -m venv $(VENV) && \
		AREAQNH_NATIVE=0 $(BIN)/pip install -e ".[dev]"; \
	fi
	@touch $@

# Compiled again when a C file or the build script is newer (after a git
# pull, say), or when one of the two libraries is missing. With no C
# compiler this carries on, and the solver runs without them, more slowly.
$(C_STAMP): $(C_SOURCES) hatch_build.py $(BIN)/areaqnh
	@$(BIN)/python hatch_build.py || true
	@ls src/areaqnh/_kernels.so src/areaqnh/_fast*.so > $@ 2>/dev/null || true

ifneq ($(words $(wildcard $(shell cat $(C_STAMP) 2>/dev/null))),2)
.PHONY: $(C_STAMP)
endif

install: $(C_STAMP)  ## Create or update .venv and compile the C kernels

test: install  ## Run the test suite
	$(BIN)/pytest -q

lint: install  ## Check the code with ruff
	$(BIN)/ruff check .

serve: install  ## Run the web page (HOST=127.0.0.1 PORT=8000)
	$(BIN)/areaqnh serve --host $(HOST) --port $(PORT)

demo: install  ## Run the synthetic scenarios into examples/output/
	$(BIN)/areaqnh demo

clean:  ## Remove the venv and build/test caches
	rm -rf $(VENV) .pytest_cache dist examples/output
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
