.PHONY: validate test docs clean

validate:
	python tools/validate_curriculum.py curriculum/index.yml schema/curriculum.schema.json

test:
	pytest -q

docs:
	mkdocs build

serve-docs:
	mkdocs serve

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -prune -exec rm -rf {} +
