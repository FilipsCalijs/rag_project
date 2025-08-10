.PHONY: run test eval

run:
	uvicorn app:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest tests/

eval:
	python3 eval/run.py --host http://localhost:8000
