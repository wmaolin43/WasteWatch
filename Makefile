.PHONY: install lint test

install:
	python -m pip install -U pip
	pip install -r requirements.txt
	pip install -e .

lint:
	ruff check .

test:
	pytest -q
