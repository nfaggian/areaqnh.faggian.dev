VENV   ?= .venv
PYTHON ?= python3.11
BIN    := $(VENV)/bin
HOST   ?= 127.0.0.1
PORT   ?= 8000

.PHONY: help install test lint serve demo clean

help:  ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

$(BIN)/areaqnh: pyproject.toml
	@if command -v uv >/dev/null 2>&1; then \
		uv venv --allow-existing --python '>=3.11' $(VENV) && \
		uv pip install --python $(BIN)/python -e ".[dev]"; \
	else \
		$(PYTHON) -m venv $(VENV) && \
		$(BIN)/pip install -e ".[dev]"; \
	fi
	@touch $@

install: $(BIN)/areaqnh  ## Create .venv and install with dev extras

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
