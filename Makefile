# ai-service Makefile
#
# Usage:  make <target>
# Run  :  make help   (lists everything)
#
# PHONY tells make these are commands, not files to build.
# Without it, a file called "test" would silently prevent `make test` from running.

.PHONY: help doctor setup setup-pull install dev dev-bg dev-logs dev-stop test lint clean contracts ui remote \
        build run run-ollama stop logs shell \
        pull-model health ready

# ------------------------------------------------------------------ config

IMAGE   ?= aegispath/ai-service:latest
NAME    ?= ai-service
NETWORK ?= aegispath-net
VOLUME  ?= ollama-models
PORT    ?= 8001
MODEL   ?= llama3.2
# Suggested upgrades once you have a GPU: qwen2.5:7b, llama3.1:8b, qwen2.5:14b

# ------------------------------------------------------------------ help

help:
	@echo ""
	@echo "  Setup"
	@echo "    make doctor        check this machine can run the project"
	@echo "    make setup         detect CPU/GPU/Ollama and write .env"
	@echo "    make setup-pull    same, and pull the chosen model"
	@echo ""
	@echo "  Dev"
	@echo "    make install       install runtime deps (requirements.txt)"
	@echo "    make dev           run in THIS terminal (blocks — Ctrl+C to stop)"
	@echo "    make dev-bg        run in the background (frees the terminal)"
	@echo "    make dev-logs      follow logs from dev-bg"
	@echo "    make dev-stop      stop dev-bg"
	@echo "    make test          run pytest"
	@echo "    make lint          check for import/syntax errors"
	@echo "    make clean         remove __pycache__ and .pytest_cache"
	@echo "    make contracts     regenerate contracts/ (openapi + schemas + examples)"
	@echo ""
	@echo "  Docker (mock mode — no Ollama)"
	@echo "    make build         docker build"
	@echo "    make run           start container in mock mode on port \$(PORT)"
	@echo "    make stop          remove the container"
	@echo "    make logs          follow container logs"
	@echo "    make shell         bash inside the running container"
	@echo ""
	@echo "  Docker (real Ollama)"
	@echo "    make run-ollama    start Ollama + ai-service with real model"
	@echo "    make run-gpu       same, but give Ollama the GPU (needs NVIDIA toolkit)"
	@echo "    make pull-model    pull \$(MODEL) into the Ollama volume"
	@echo ""
	@echo "  Health checks"
	@echo "    make health        liveness  — is the process up?"
	@echo "    make ready         readiness — is the model usable?"
	@echo ""
	@echo "  Test bench"
	@echo "    make ui            open the browser bench at /ui"
	@echo ""
	@echo "  Remote GPU (Colab/Kaggle notebook)"
	@echo "    make remote URL=https://xxx.trycloudflare.com [MODEL=qwen2.5:7b]"
	@echo ""
	@echo "  Overrides:  make run PORT=8002   make run-ollama MODEL=mistral"
	@echo ""

# ------------------------------------------------------------------ dev

doctor:
	python3 scripts/setup_env.py --dry-run

setup:
	python3 scripts/setup_env.py --force

setup-pull:
	python3 scripts/setup_env.py --force --pull

install:
	pip install -r requirements.txt

# Runs in the foreground on purpose — it's a live server, so it holds
# the terminal until you Ctrl+C it. Use a second terminal (or `make
# dev-bg`) to curl it or run `make ui` while it's up.
dev:
	pip install -r requirements-dev.txt
	@echo ""
	@echo "Starting on http://localhost:$(PORT) — this terminal will stay busy."
	@echo "Open a second terminal for 'make ui' / curl / tests, or Ctrl+C and use 'make dev-bg'."
	@echo ""
	MOCK_MODE=true uvicorn app.main:app --reload --port $(PORT)

# Same server, detached, for a single-terminal workflow. PID is saved
# so `make dev-stop` can find it — killall would hit anyone else's
# uvicorn processes too.
dev-bg:
	pip install -r requirements-dev.txt
	@mkdir -p .run
	MOCK_MODE=true nohup uvicorn app.main:app --reload --port $(PORT) > .run/dev.log 2>&1 & echo $$! > .run/dev.pid
	@sleep 1
	@echo "Running in background on http://localhost:$(PORT) (pid $$(cat .run/dev.pid))"
	@echo "Logs:  make dev-logs"
	@echo "Stop:  make dev-stop"

dev-logs:
	@tail -f .run/dev.log

dev-stop:
	@if [ -f .run/dev.pid ]; then \
	    kill $$(cat .run/dev.pid) 2>/dev/null && echo "Stopped." || echo "Already stopped."; \
	    rm -f .run/dev.pid; \
	else \
	    echo "No .run/dev.pid — nothing tracked as running."; \
	fi

test:
	python -m pytest -v

lint:
	python -m py_compile app/main.py app/models.py app/ollama_client.py \
	    app/prompts.py app/matching.py app/config.py
	@echo "No syntax errors."

contracts:
	python scripts/export_contracts.py

clean:
	@rm -f .run/dev.pid .run/dev.log
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	@echo "Cleaned."

# ------------------------------------------------------------------ docker (mock)

build:
	docker build -t $(IMAGE) .

run: build
	docker rm -f $(NAME) 2>/dev/null || true
	docker network inspect $(NETWORK) >/dev/null 2>&1 || docker network create $(NETWORK)
	docker run -d --name $(NAME) \
	    --network $(NETWORK) \
	    -p $(PORT):8000 \
	    -e MOCK_MODE=true \
	    -e CORS_ORIGINS=http://localhost:3000 \
	    --restart unless-stopped \
	    $(IMAGE)
	@echo "Running → http://localhost:$(PORT)  docs → http://localhost:$(PORT)/docs"

stop:
	docker rm -f $(NAME) 2>/dev/null || true
	docker rm -f ollama   2>/dev/null || true
	@echo "Stopped."

logs:
	docker logs -f $(NAME)

shell:
	docker exec -it $(NAME) /bin/bash

# ------------------------------------------------------------------ docker (real ollama)

run-ollama: build
	docker rm -f $(NAME) ollama 2>/dev/null || true
	docker network inspect $(NETWORK) >/dev/null 2>&1 || docker network create $(NETWORK)
	docker volume inspect $(VOLUME)  >/dev/null 2>&1 || docker volume create $(VOLUME)
	docker run -d --name ollama \
	    --network $(NETWORK) \
	    -v $(VOLUME):/root/.ollama \
	    -p 11434:11434 \
	    ollama/ollama
	@echo "Waiting for Ollama..."
	@for i in $$(seq 1 30); do \
	    docker exec ollama ollama list >/dev/null 2>&1 && break; \
	    sleep 2; \
	done
	$(MAKE) pull-model
	docker run -d --name $(NAME) \
	    --network $(NETWORK) \
	    -p $(PORT):8000 \
	    -e MOCK_MODE=false \
	    -e OLLAMA_HOST=http://ollama:11434 \
	    -e OLLAMA_MODEL=$(MODEL) \
	    -e CORS_ORIGINS=http://localhost:3000 \
	    --restart unless-stopped \
	    $(IMAGE)
	@echo "Running → http://localhost:$(PORT)/health/ready"

pull-model:
	docker exec ollama ollama pull $(MODEL)

# ------------------------------------------------------------------ health

health:
	@curl -sf http://localhost:$(PORT)/health | python3 -m json.tool || \
	    echo "Service not reachable on port $(PORT)"

ready:
	@curl -sf http://localhost:$(PORT)/health/ready | python3 -m json.tool || \
	    echo "Service not reachable on port $(PORT)"

ui:
	@# Silent probe first: only call the opener if one will actually work,
	@# so a headless box (no browser installed — common in dev containers/
	@# SSH sessions) prints one clean line instead of a wall of "not found".
	@if command -v xdg-open >/dev/null 2>&1 && xdg-open http://localhost:$(PORT)/ui >/dev/null 2>&1; then \
	    echo "Opened http://localhost:$(PORT)/ui"; \
	elif command -v open >/dev/null 2>&1 && open http://localhost:$(PORT)/ui >/dev/null 2>&1; then \
	    echo "Opened http://localhost:$(PORT)/ui"; \
	else \
	    echo "No browser on this machine — open manually:"; \
	    echo "  http://localhost:$(PORT)/ui"; \
	    echo "If this is a remote box (SSH/dev container), open that URL"; \
	    echo "in the browser on YOUR machine, or forward the port:"; \
	    echo "  ssh -L $(PORT):localhost:$(PORT) <host>"; \
	fi

# Point the local dev server at an Ollama running somewhere else — a
# Colab/Kaggle GPU via cloudflared, or a teammate's machine. No code
# change: OLLAMA_HOST is the only thing that moves.
remote:
	@if [ -z "$(URL)" ]; then \
	    echo "Usage: make remote URL=https://xxx.trycloudflare.com [MODEL=qwen2.5:7b]"; \
	    echo "Get the URL from notebooks/ollama_gpu_server.ipynb (step 6)."; \
	    exit 1; \
	fi
	@echo "Checking $(URL) is reachable..."
	@curl -sf --max-time 10 "$(URL)/api/tags" >/dev/null 2>&1 \
	    && echo "Ollama responded." \
	    || { echo "No response — is the tunnel cell still running?"; exit 1; }
	MOCK_MODE=false OLLAMA_HOST=$(URL) OLLAMA_MODEL=$(MODEL) \
	    uvicorn app.main:app --reload --port $(PORT)

# Ollama with GPU access. Requires the NVIDIA Container Toolkit on the
# host — without it, --gpus is rejected by the daemon. On WSL2 the
# driver is installed on the WINDOWS side, not inside the distro.
run-gpu: build
	@docker info 2>/dev/null | grep -qi nvidia \
	    || echo "Warning: NVIDIA runtime not visible to Docker. If this fails, install the NVIDIA Container Toolkit."
	docker rm -f $(NAME) ollama 2>/dev/null || true
	docker network inspect $(NETWORK) >/dev/null 2>&1 || docker network create $(NETWORK)
	docker volume inspect $(VOLUME)  >/dev/null 2>&1 || docker volume create $(VOLUME)
	docker run -d --name ollama --gpus all \
	    --network $(NETWORK) -v $(VOLUME):/root/.ollama -p 11434:11434 ollama/ollama
	@echo "Waiting for Ollama..."
	@for i in $$(seq 1 30); do docker exec ollama ollama list >/dev/null 2>&1 && break; sleep 2; done
	@docker exec ollama nvidia-smi >/dev/null 2>&1 \
	    && echo "GPU visible inside the container." \
	    || echo "No GPU inside the container — it will run on CPU."
	$(MAKE) pull-model
	docker run -d --name $(NAME) \
	    --network $(NETWORK) -p $(PORT):8000 \
	    -e MOCK_MODE=false -e OLLAMA_HOST=http://ollama:11434 -e OLLAMA_MODEL=$(MODEL) \
	    --restart unless-stopped $(IMAGE)
	@echo "Ready → http://localhost:$(PORT)/health/ready"