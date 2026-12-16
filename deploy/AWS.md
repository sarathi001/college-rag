# Deploying on AWS (EC2 + RDS)

One EC2 server runs the app (chat API, crawler, embedding and reranking).
RDS PostgreSQL stores everything: pages, chunks, vectors, chat sessions and
refresh history. The data lives in RDS, so it survives the server being
replaced.

Region: **ap-south-1 (Mumbai)**, close to the colleges and students.

Lambda does not fit this app. Crawls outlast its 15-minute limit, the models
(about 2 GB) would reload on every cold start, and the crawler needs Chromium.

---

## 1. Database (RDS)

1. RDS → Create database → **PostgreSQL 16**. Template: Free tier or Dev/Test.
2. Instance `db.t4g.small` (or `db.t4g.micro` to start), 20 GB gp3.
3. Set a master username and password. **Public access: No.**
4. New security group: `rag-db-sg`.
5. When it is available, copy the **endpoint**.

## 2. Server (EC2)

1. Launch instance → **Ubuntu 24.04**, type **`t3.xlarge`** (16 GB RAM; do not
   go below 8 GB), **50 GB gp3** disk, a new key pair.
2. Security group `rag-app-sg`: SSH 22 from *your IP only*; HTTP 80 and
   HTTPS 443 from anywhere.
3. Edit `rag-db-sg`: inbound **PostgreSQL 5432 from `rag-app-sg`**. Only the
   server can reach the database.
4. Optional: allocate an **Elastic IP** and attach it, so the address is fixed.

## 3. Create the database and pgvector

From the EC2 server (`ssh -i key.pem ubuntu@<ip>`, then
`sudo apt install -y postgresql-client`):

```bash
psql "postgresql://<user>:<pw>@<rds-endpoint>:5432/postgres" -c "CREATE DATABASE college_rag;"
psql "postgresql://<user>:<pw>@<rds-endpoint>:5432/college_rag" -c "CREATE EXTENSION vector;"
```

## 4. Install the app

```bash
git clone <repo-url> college-rag && cd college-rag
bash deploy/setup.sh _            # first run creates .env and stops
nano .env                         # set DATABASE_URL (…?sslmode=require) and DEEPSEEK_API_KEY
bash deploy/setup.sh _            # or your domain instead of _
```

The script installs packages and Chromium, generates `ADMIN_TOKEN`, creates
the tables, downloads the models, and starts the app under systemd behind
nginx. Re-run it after pulling new code.

## 5. Load data

Either crawl on the server:

```bash
.venv/bin/python -m app.cli refresh --college pes
```

or copy an index you already built locally (no re-crawl):

```bash
# on your machine
pg_dump -Fc college_rag > rag.dump && scp -i key.pem rag.dump ubuntu@<ip>:
# on the server
pg_restore --no-owner -d "<DATABASE_URL>" rag.dump
```

## 6. Domain and HTTPS

Point an A record at the server's IP, re-run `bash deploy/setup.sh <domain>`,
then `sudo certbot --nginx -d <domain>`.

---

## Day to day

| Task | Command |
|---|---|
| Logs | `journalctl -u college-rag -f` |
| Restart after a code or `.env` change | `sudo systemctl restart college-rag` |
| Refresh one college | `.venv/bin/python -m app.cli refresh --college <id>` |
| Refresh all | `.venv/bin/python -m app.cli refresh --all` |
| Refresh over HTTP | `curl -X POST https://<domain>/refresh -H "Authorization: Bearer <ADMIN_TOKEN>" -H 'Content-Type: application/json' -d '{"college_id":"pes"}'` |
| Refresh progress | `curl https://<domain>/refresh/status` |

Don't start a CLI refresh while an API refresh is running: the in-app lock only
covers the API, so the two would duplicate work.
