#!/usr/bin/env bash
# One-shot server setup for the College RAG app on Ubuntu (EC2).
# There are two kinds of machine; run the matching role on each:
#
#   bash deploy/setup.sh app <domain-or-_>   # the public app server (chat + API)
#   bash deploy/setup.sh worker              # the GPU machine that runs refreshes
#
# Use "_" instead of a domain until you have one (serves on the bare IP).
# Run from the repo folder, as the normal login user (not root):
#
#   git clone https://github.com/sarathi001/college-rag.git && cd college-rag
#
# Safe to run again: every step checks before it changes anything. Re-run it
# after `git pull` to reinstall dependencies and restart the service.
# Step-by-step AWS guide: deploy/AWS.md
set -euo pipefail

ROLE="${1:-}"
SERVER_NAME="${2:-}"

usage() {
  echo "Usage:"
  echo "  bash deploy/setup.sh app <domain-or-_>   public app server"
  echo "  bash deploy/setup.sh worker              GPU refresh worker"
  exit 1
}
case "$ROLE" in
  app)    [[ -n "$SERVER_NAME" ]] || usage ;;
  worker) ;;
  *)      usage ;;
esac
if [[ "$(id -u)" -eq 0 ]]; then
  echo "Run this as your normal user (e.g. ubuntu), not root. It uses sudo where needed."
  exit 1
fi

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_USER="$(id -un)"
PYTHON="${PYTHON:-python3}"
cd "$APP_DIR"

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m%s\033[0m\n' "$*"; }

# Set KEY=VALUE in .env, replacing an existing line or adding one.
set_env() {
  if grep -q "^$1=" .env; then
    sed -i "s|^$1=.*|$1=$2|" .env
  else
    printf '\n%s=%s\n' "$1" "$2" >> .env
  fi
}
env_value() { grep -E "^$1=" .env | tail -1 | cut -d= -f2- || true; }

has_gpu() { command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; }

# ---------------------------------------------------------------------------
step "System packages ($ROLE)"
PACKAGES=(python3 python3-venv python3-dev build-essential git curl postgresql-client)
if [[ "$ROLE" == app ]]; then
  PACKAGES+=(nginx certbot python3-certbot-nginx)
fi
sudo apt-get update -y
sudo apt-get install -y "${PACKAGES[@]}"

# ---------------------------------------------------------------------------
if [[ "$ROLE" == worker ]]; then
  step "NVIDIA GPU driver"
  if has_gpu; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  elif lspci 2>/dev/null | grep -qi nvidia; then
    echo "An NVIDIA GPU is present but has no driver. Installing it."
    sudo apt-get install -y ubuntu-drivers-common
    sudo ubuntu-drivers install
    echo
    warn "Driver installed. Reboot, then run this script again:"
    echo "  sudo reboot"
    echo "  (wait a minute, ssh back in)"
    echo "  cd $APP_DIR && bash deploy/setup.sh worker"
    exit 0
  else
    warn "No NVIDIA GPU on this machine. The worker will run on CPU (slower)."
  fi
fi

# ---------------------------------------------------------------------------
step "Swap file (guards against running out of memory while models load)"
if ! swapon --show | grep -q .; then
  sudo fallocate -l 4G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
else
  echo "Swap already on; leaving it."
fi

# ---------------------------------------------------------------------------
step "Python virtualenv and dependencies"
[[ -d .venv ]] || "$PYTHON" -m venv .venv
.venv/bin/pip install --upgrade pip wheel
if [[ "$ROLE" == app ]] && ! .venv/bin/python -c 'import torch' 2>/dev/null; then
  # The app server has no GPU: the CPU build of PyTorch is ~3 GB smaller.
  .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/pip install -r requirements.txt

if [[ "$ROLE" == worker ]]; then
  step "Chromium for the crawler"
  sudo .venv/bin/python -m playwright install-deps chromium
  .venv/bin/python -m playwright install chromium
fi

# ---------------------------------------------------------------------------
step "Configuration (.env)"
if [[ ! -f .env ]]; then
  cp .env.example .env
  chmod 600 .env
  echo "Created .env from .env.example."
fi

if [[ "$ROLE" == app ]]; then
  # Ensure an admin token exists.
  if [[ -z "$(env_value ADMIN_TOKEN)" ]]; then
    set_env ADMIN_TOKEN "$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))')"
    echo "Generated ADMIN_TOKEN (saved in .env). Keep it secret; admins use it to refresh."
  fi
  # The app server never crawls: the refresh button queues a job for the worker.
  if [[ "$(env_value REFRESH_MODE)" != queue ]]; then
    set_env REFRESH_MODE queue
    echo "Set REFRESH_MODE=queue (refreshes run on the worker, not here)."
  fi
  if [[ "$(env_value EMBEDDING_DEVICE)" =~ ^(mps|cuda)$ ]] && ! has_gpu; then
    set_env EMBEDDING_DEVICE cpu
    echo "Set EMBEDDING_DEVICE=cpu (no GPU on this machine)."
  fi
else
  if has_gpu; then
    if [[ "$(env_value EMBEDDING_DEVICE)" != cuda ]]; then
      set_env EMBEDDING_DEVICE cuda
      echo "Set EMBEDDING_DEVICE=cuda (GPU found)."
    fi
  elif [[ "$(env_value EMBEDDING_DEVICE)" != cpu ]]; then
    set_env EMBEDDING_DEVICE cpu
    echo "Set EMBEDDING_DEVICE=cpu (no GPU found)."
  fi
  # 2 suits a laptop. The worker has 4 vCPUs and 16 GB: crawl 3 colleges at once.
  if [[ -z "$(env_value REFRESH_CONCURRENCY)" || "$(env_value REFRESH_CONCURRENCY)" == 2 ]]; then
    set_env REFRESH_CONCURRENCY 3
    echo "Set REFRESH_CONCURRENCY=3."
  fi
fi

# Stop here if the settings only the person can fill in are still placeholders.
MISSING=()
if [[ -z "$(env_value DATABASE_URL)" ]] \
   || grep -qE '^DATABASE_URL=postgresql://postgres:postgres@localhost' .env; then
  MISSING+=("DATABASE_URL=postgresql://<user>:<password>@<rds-endpoint>:5432/college_rag?sslmode=require")
fi
if [[ "$ROLE" == app ]] && [[ "$(env_value DEEPSEEK_API_KEY)" =~ ^(sk-your-key-here)?$ ]]; then
  MISSING+=("DEEPSEEK_API_KEY=<your key>")
fi
if (( ${#MISSING[@]} )); then
  echo
  echo "Edit .env (nano .env) and set:"
  printf '  %s\n' "${MISSING[@]}"
  echo "Then run this script again:  bash deploy/setup.sh $ROLE ${SERVER_NAME}"
  exit 1
fi

# ---------------------------------------------------------------------------
step "Database: connect and create tables"
.venv/bin/python -m app.cli init

if [[ "$ROLE" == app ]]; then
  step "Download the embedding and rerank models now (about 2-5 GB, first run only)"
else
  step "Download the embedding model and check it loads on the $(env_value EMBEDDING_DEVICE)"
fi
ROLE="$ROLE" .venv/bin/python - <<'PY'
import os
from app.config import get_settings
from app.ingest.embedder import _get_model
from app.worker import _device_problem
problem = _device_problem()
if problem:
    raise SystemExit(problem)
_get_model()
if os.environ["ROLE"] == "app" and get_settings().enable_rerank:
    from app.query.reranker import _get_reranker
    _get_reranker()
print("Models ready.")
PY

# ---------------------------------------------------------------------------
if [[ "$ROLE" == worker ]]; then
  step "Let the worker power the machine off when it's done"
  SUDOERS=/etc/sudoers.d/college-rag-worker
  echo "${APP_USER} ALL=(root) NOPASSWD: /usr/sbin/shutdown" | sudo tee "$SUDOERS" >/dev/null
  sudo chmod 440 "$SUDOERS"
  sudo visudo -cf "$SUDOERS"

  step "systemd service (worker)"
  sed -e "s|__USER__|${APP_USER}|g" -e "s|__APP_DIR__|${APP_DIR}|g" \
    deploy/college-rag-worker.service | sudo tee /etc/systemd/system/college-rag-worker.service >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl enable college-rag-worker
  sudo systemctl restart college-rag-worker

  cat <<EOF

Done. This is the refresh worker.

What happens now: the worker service runs any queued refresh jobs, then
powers this machine off (an EC2 *stop*: nothing is deleted). While you are
logged in over SSH it stays on. With nothing to do and nobody logged in it
powers off after WORKER_IDLE_MINUTES (default 2 hours), and after
WORKER_MAX_HOURS (default 12) no matter what.

First refresh (from here, while logged in):
  .venv/bin/python -m app.cli queue --college pes   # queue one college
  journalctl -u college-rag-worker -f              # watch it run (Ctrl+C to stop watching)
  .venv/bin/python -m app.cli queue --list          # job status
Log out when it's running; the machine stops itself when the queue is empty.

Later refreshes: queue from the app server (cli queue, or POST /refresh),
then start this machine in the EC2 console.
EOF
  exit 0
fi

# ---------------------------------------------------------------------------
step "systemd service (app)"
sed -e "s|__USER__|${APP_USER}|g" -e "s|__APP_DIR__|${APP_DIR}|g" \
  deploy/college-rag.service | sudo tee /etc/systemd/system/college-rag.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable college-rag
sudo systemctl restart college-rag

step "nginx"
sed -e "s|__SERVER_NAME__|${SERVER_NAME}|g" deploy/nginx.conf \
  | sudo tee /etc/nginx/sites-available/college-rag >/dev/null
sudo ln -sf /etc/nginx/sites-available/college-rag /etc/nginx/sites-enabled/college-rag
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl reload nginx

# ---------------------------------------------------------------------------
step "Health check"
for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    curl -fsS http://127.0.0.1:8000/health; echo
    break
  fi
  sleep 2
done
if ! curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "App did not come up. See:  journalctl -u college-rag -n 100"
  exit 1
fi

cat <<EOF

Done. The app is running behind nginx.

Next:
  1. Index colleges: queue a refresh, then start the worker machine in the
     EC2 console.
       .venv/bin/python -m app.cli queue --college <id> [<id> ...]
       .venv/bin/python -m app.cli queue --list       # progress
  2. HTTPS, once your domain points at this server:
       sudo certbot --nginx -d ${SERVER_NAME}

Your admin token is the ADMIN_TOKEN line in ${APP_DIR}/.env
EOF
