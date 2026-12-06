.PHONY: setup train evaluate test app clean

PYTHON ?= .venv/Scripts/python
ifeq ($(OS),)
PYTHON := .venv/bin/python
endif

setup:
	python -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

train:
	$(PYTHON) -m triagelens.cli train

evaluate:
	$(PYTHON) -m triagelens.cli evaluate

test:
	$(PYTHON) -m pytest -q

app:
	$(PYTHON) -m streamlit run src/triagelens/app/streamlit_app.py

clean:
	rm -rf .pytest_cache src/triagelens.egg-info build dist
