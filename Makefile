PYTHON ?= /home/ttuser/work/venvs/nemochonk-cpu/bin/python

.PHONY: test preflight lint host-kernels

test:
	PYTHONPATH=. $(PYTHON) -m ttmx.cli test

preflight:
	$(PYTHON) preflight_check.py

# Host C helper for MoE prefill routing (git-ignored). Needed once per checkout; `make test` also builds it.
host-kernels:
	$(PYTHON) ttmx/kernels/host_build.py

lint:
	PYTHONPATH=. $(PYTHON) ttmx/tests/test_import_lint.py
