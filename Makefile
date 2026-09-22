# Convenience targets. Everything here is a thin wrapper over the CLI, which is
# the interface that actually matters - see `python -m motion_oracle --help`.

PY ?= python
RUNS ?= 20

.PHONY: help install install-dev test test-fast lint demo gate golden regressions \
        experiments report clean distclean

help:
	@echo "make install       install the package and its runtime dependencies"
	@echo "make install-dev   also install the test and lint tooling"
	@echo "make test          run the whole test suite"
	@echo "make test-fast     skip the tests that render frames"
	@echo "make lint          flake8 - the exact command CI runs"
	@echo "make demo          end-to-end: golden accepted, regression rejected"
	@echo "make gate          run the acceptance suite on the golden build"
	@echo "make regressions   gate every injected regression (traceability matrix)"
	@echo "make experiments   the three evaluation studies"
	@echo "make clean         remove caches; distclean also removes results/"

install:
	$(PY) -m pip install -r requirements.txt

install-dev:
	$(PY) -m pip install -r requirements-dev.txt

test:
	$(PY) -m pytest tests -v

test-fast:
	$(PY) -m pytest tests -v -k "not Pipeline and not FaultDetection and not Calibration"

# Deliberately no flags: flake8 reads .flake8, so this is byte-for-byte the
# command CI runs. Passing the settings here instead would let the two drift,
# which is how a lint step once passed locally and produced 806 findings in CI.
lint:
	$(PY) -m flake8 motion_oracle tests scripts

demo:
	$(PY) -m motion_oracle demo

gate:
	$(PY) -m motion_oracle gate --runs $(RUNS) --sequential

golden:
	$(PY) -m motion_oracle run --maneuvers all --runs $(RUNS) --build-id golden

regressions:
	@for cfg in regression_wheel_radius regression_wheel_imbalance \
	            regression_track_width regression_pid_gain \
	            regression_command_latency; do \
	    echo "=== $$cfg ==="; \
	    $(PY) -m motion_oracle gate -c $$cfg.yaml --runs $(RUNS) --sequential \
	        --results-dir results/regressions --session $$cfg || true; \
	done

experiments:
	$(PY) -m motion_oracle experiment oracle-accuracy
	$(PY) -m motion_oracle experiment sensitivity --fault-type wheel_radius
	$(PY) -m motion_oracle experiment sprt-vs-fixed

clean:
	-rm -rf .pytest_cache .coverage htmlcov build dist *.egg-info
	-find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true

distclean: clean
	-rm -rf results
