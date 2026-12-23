PYTHON ?= python
STUDY ?= all
.PHONY: demo test verify figures assets

demo:
	$(PYTHON) -B examples/quickstart.py

test:
	$(PYTHON) -B -m unittest discover -s tests -v
	$(PYTHON) -B tests/audit/check_engine.py
	$(PYTHON) -B tests/audit/check_inputs.py
	$(PYTHON) -B tests/audit/check_bounds.py
	$(PYTHON) -B tests/audit/check_cli.py

verify:
	$(PYTHON) -B experiments/verify.py $(STUDY)

figures:
	$(PYTHON) -B figures/render.py

assets: figures
	$(PYTHON) -B figures/homepage.py
