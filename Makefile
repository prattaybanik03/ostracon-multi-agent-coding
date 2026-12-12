.PHONY: install test lint demo ui sandbox smoke
install:
	pip install -c requirements.lock -e ".[dev,ui]"
test:
	python -m pytest -q
lint:
	ruff check ostracon eval tests ui docs/img
	mypy ostracon
# mock mode: scripted replies with injected bugs, no model and no Docker
demo:
	-python -m ostracon.run "a tool that renames files by pattern" --bugs 2
	-python -m ostracon.run "a tool that renames files by pattern" --bugs 3 --fault
	-python -m ostracon.run "a tool that renames files by pattern" --bugs 3 --gaming
	-python -m ostracon.run "a tool that renames files by pattern" --rung b2 --bugs 3
	-python -m ostracon.run "a tool that renames files by pattern" --rung b0
ui:
	streamlit run ui/app.py
sandbox:
	docker build -t ostracon-sandbox:latest -f docker/Dockerfile.sandbox .
# the harness on the 48 tasks in mock mode: checks the harness, measures nothing
smoke:
	python -m eval.harness --tasks eval/tasks/fresh48.json --rungs b3 --mode mock --allow-mock --local-sandbox --out results/smoke
