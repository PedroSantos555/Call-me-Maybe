NAME	= call_me_maybe
UV	= uv
FLAGS	= --warn-return-any --warn-unused-ignores --ignore-missing-imports \
	  --disallow-untyped-defs --check-untyped-defs

.PHONY: all install run debug clean fclean lint lint-strict re

all: install

install:
	$(UV) sync

run:
	$(UV) run python -m src

debug:
	$(UV) run python -m pdb -m src

lint:
	$(UV) run flake8 src
	$(UV) run mypy src $(FLAGS)

lint-strict:
	$(UV) run flake8 src
	$(UV) run mypy src --strict

clean:
	find . -type d -name "__pycache__" -not -path "./.venv/*" \
		-exec rm -rf {} + 2>/dev/null || true
	rm -rf .mypy_cache

fclean: clean
	rm -rf .venv data/output

re: fclean all

.DEFAULT_GOAL := run
