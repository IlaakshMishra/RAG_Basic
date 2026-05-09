# Run from rag-eval-app/: make install-backend && make run-backend
.PHONY: install-backend run-backend install-frontend run-frontend

install-backend:
	python -m pip install -r backend/requirements.txt

run-backend:
	python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000

install-frontend:
	cd frontend && npm install

run-frontend:
	cd frontend && npm run dev
