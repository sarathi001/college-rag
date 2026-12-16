#!/usr/bin/env bash
# One-shot server setup for the College RAG app on Ubuntu (EC2).
#
# Run from the repo folder, as the normal login user (not root):
#   bash deploy/setup.sh your-domain.com      # or: bash deploy/setup.sh _   (no domain yet, IP only)
#
# Safe to run again: every step checks before it changes anything. Re-run it
# after pulling new code to reinstall dependencies and restart the app.
set -euo pipefail

SERVER_NAME="${1:-}"
if [[ -z "$SERVER_NAME" ]]; then
  echo "Usage: bash deploy/setup.sh <domain-or-_>"
  echo "  e.g. bash deploy/setup.sh answers.example.com"
  echo "  or   bash deploy/setup.sh _        (serve on the bare IP until you have a domain)"
  exit 1
fi
if [[ "$(id -u)" -eq 0 ]]; then
  echo "Run this as your normal user (e.g. ubuntu), not root. It uses sudo where needed."
  exit 1
fi

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_USER="$(id -un)"
PYTHON="${PYTHON:-python3}"
cd "$APP_DIR"

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

# ---------------------------------------------------------------------------
step "System packages"
sudo apt-get update -y
sudo apt-get install -y \
  python3 python3-venv python3-dev build-essential git curl \
  nginx postgresql-client certbot python3-certbot-nginx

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
.venv/bin/pip install -r requirements.txt

step "Chromium for the crawler"
sudo .venv/bin/python -m playwright install-deps chromium
.venv/bin/python -m playwright install chromium

# ---------------------------------------------------------------------------
step "Configuration (.env)"
if [[ ! -f .env ]]; then
  cp .env.example .env
  chmod 600 .env
  echo "Created .env from .env.example."
fi

# Ensure an admin token exists.
if ! grep -qE '^ADMIN_TOKEN=.+' .env; then
  TOKEN="$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))')"
  if grep -q '^ADMIN_TOKEN=' .env; then
    sed -i "s|^ADMIN_TOKEN=.*|ADMIN_TOKEN=${TOKEN}|" .env
  else
    printf '\nADMIN_TOKEN=%s\n' "$TOKEN" >> .env
  fi
  echo "Generated ADMIN_TOKEN (saved in .env). Keep it secret; admins use it to refresh."
fi

# A server has no Apple GPU: mps would fail. Force cpu.
if grep -qE '^EMBEDDING_DEVICE=(mps|cuda)' .env && ! command -v nvidia-smi >/dev/null; then
  sed -i 's|^EMBEDDING_DEVICE=.*|EMBEDDING_DEVICE=cpu|' .env
  echo "Set EMBEDDING_DEVICE=cpu (no GPU on this machine)."
fi

# Stop here if the two settings only the person can fill in are still placeholders.
if grep -qE '^DATABASE_URL=postgresql://postgres:postgres@localhost' .env \
   || grep -qE '^DEEPSEEK_API_KEY=(sk-your-key-here)?$' .env; then
  echo
  echo "Edit .env and set at least:"
  echo "  DATABASE_URL=postgresql://<user>:<password>@<rds-endpoint>:5432/college_rag?sslmode=require"
  echo "  DEEPSEEK_API_KEY=<your key>"
  echo "Then run this script again:  bash deploy/setup.sh $SERVER_NAME"
  exit 1
fi

# ---------------------------------------------------------------------------
step "Database: connect and create tables"
.venv/bin/python -m app.cli init

step "Download the embedding and rerank models now (about 2-3 GB, first run only)"
.venv/bin/python - <<'PY'
from app.config import get_settings
from app.ingest.embedder import _get_model
_get_model()
if get_settings().enable_rerank:
    from app.query.reranker import _get_reranker
    _get_reranker()
print("Models ready.")
PY

# ---------------------------------------------------------------------------
step "systemd service"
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
  1. Index a college (first run takes a while):
       .venv/bin/python -m app.cli refresh --college <id>
  2. HTTPS, once your domain points at this server:
       sudo certbot --nginx -d ${SERVER_NAME}
  3. Optional weekly refresh (Sundays 03:00):
       (crontab -l 2>/dev/null; echo "0 3 * * 0 cd ${APP_DIR} && .venv/bin/python -m app.cli refresh --all >> ${APP_DIR}/refresh.log 2>&1") | crontab -

Your admin token is the ADMIN_TOKEN line in ${APP_DIR}/.env
EOF
