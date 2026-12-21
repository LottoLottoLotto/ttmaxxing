PYTHON ?= /home/ttuser/work/venvs/nemochonk-cpu/bin/python

.PHONY: test preflight lint

test:
	PYTHONPATH=. $(PYTHON) -m ttmx.cli test

preflight:
	$(PYTHON) preflight_check.py

lint:
	PYTHONPATH=. $(PYTHON) ttmx/tests/test_import_lint.py
