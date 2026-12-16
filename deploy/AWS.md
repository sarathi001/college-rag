# Deploying on AWS: step by step

This guide assumes you have never used AWS. Follow it top to bottom once.
After that, use [Day to day](#day-to-day).

## What you are building

```
          Testers (browser)
                 │ HTTP / HTTPS
                 ▼
  ┌──────────────────────────────┐
  │ APP SERVER   EC2 t3a.large   │  always on
  │ nginx → chat UI + API        │  answers questions; never crawls
  └──────────────┬───────────────┘
                 │ port 5432, private
                 ▼
  ┌──────────────────────────────┐
  │ DATABASE     RDS Postgres 16 │  all data lives here: pages, vectors,
  │              + pgvector      │  chats, and the refresh queue
  └──────────────▲───────────────┘
                 │ port 5432, private
  ┌──────────────┴───────────────┐
  │ WORKER       EC2 g4dn.xlarge │  stopped until you start it;
  │ (NVIDIA T4 GPU)              │  crawls + embeds queued colleges,
  └──────────────────────────────┘  then stops itself
        All in region ap-south-1 (Mumbai)
```

**How a refresh works:** you *queue* it (from the app server, or later from
a button in the UI), then *start* the worker in the AWS console. The worker
runs everything in the queue, writes the results to the database, and powers
itself off. Nothing ever runs the crawler on the public server.

### The AWS words you need

| Word | Meaning |
|---|---|
| **Region** | Which city the machines are in. Always pick **Asia Pacific (Mumbai) ap-south-1**, top-right of the console. Things created in one region are invisible from another. |
| **EC2 instance** | A rented Linux computer. |
| **RDS** | A Postgres database that AWS runs, patches and backs up for you. |
| **Security group** | A firewall attached to a machine: which ports are open, and to whom. |
| **Key pair** | A `.pem` file that is your SSH password for the machines. |
| **Elastic IP** | A public IP address that stays the same when the machine restarts. |
| **Stop vs terminate** | *Stop* = switch off, keep the disk (you pay only for the disk). *Terminate* = delete for ever. |

### What it costs (approximate, Mumbai)

| Item | Per month |
|---|---|
| App server `t3a.large` + 30 GB disk + Elastic IP | ~$55–65 |
| RDS `db.t4g.micro` + 20 GB | ~$15–18 |
| Worker disk (100 GB) while stopped | ~$8–10 |
| Worker while running | ~$0.58 per hour (10 colleges ≈ 2–3 hours) |
| **Total** | **~$80–100**, plus 18% GST if billed in India |

Check before you start: [AWS Pricing Calculator](https://calculator.aws/).

---

## Part 1: Account safety (10 minutes, once)

1. **Sign in as root** (the email you signed up with).
2. **Turn on MFA:** top-right account name → **Security credentials** →
   **Assign MFA device** → follow the steps with an authenticator app.
3. **Set a budget alert:** search the top bar for **Budgets** → **Create
   budget** → *Use a template* → **Monthly cost budget** → amount e.g.
   `100` → your email → Create. AWS emails you before the bill surprises you.
4. **Pick the region:** top-right, choose **Asia Pacific (Mumbai)**. Check it
   every time you open the console.

## Part 2: Ask for GPU access (do this first: approval can take 1–2 days)

New accounts are allowed **zero** GPU machines until they ask.

1. Search the top bar for **Service Quotas** → **AWS services** →
   **Amazon Elastic Compute Cloud (Amazon EC2)**.
2. Search for **Running On-Demand G and VT instances**. Select it →
   **Request increase at account level**.
3. Enter **4** (the limit is counted in vCPUs; one g4dn.xlarge uses 4) →
   Request.
4. You get an email when it's approved. Carry on with Parts 3–7 meanwhile;
   only Part 8 needs it.

## Part 3: Key pair (once)

1. Search **EC2** → left menu **Key Pairs** → **Create key pair**.
2. Name `rag-key`, type **RSA**, format **.pem** → Create. It downloads
   **once**; AWS can't give it to you again.
3. On your Mac:
   ```bash
   mkdir -p ~/.ssh && mv ~/Downloads/rag-key.pem ~/.ssh/ && chmod 400 ~/.ssh/rag-key.pem
   ```

## Part 4: Security groups (the firewalls)

EC2 → left menu **Security Groups** → **Create security group**. Leave the
VPC as the default one each time. Create these three, **in this order**:

**`rag-app-sg`** (description: "app server")

| Inbound rule type | Source |
|---|---|
| SSH | **My IP** |
| HTTP | Anywhere-IPv4 |
| HTTPS | Anywhere-IPv4 |

**`rag-worker-sg`** (description: "refresh worker")

| Inbound rule type | Source |
|---|---|
| SSH | **My IP** |

**`rag-db-sg`** (description: "database")

| Inbound rule type | Source |
|---|---|
| PostgreSQL | `rag-app-sg` (type `sg-` and pick it) |
| PostgreSQL | `rag-worker-sg` |

Leave outbound rules as they are (all allowed). The database now accepts
connections from your two machines only, and nothing else in the world.

> "My IP" is your current home/office IP. If SSH stops working later, your IP
> probably changed: edit the SSH rule and choose **My IP** again.

## Part 5: Database (RDS)

1. Search **RDS** → **Create database**.
2. **Standard create** → engine **PostgreSQL** → version: the newest **16.x**.
3. Templates: **Free tier** if shown, otherwise **Dev/Test**.
   Availability: **Single-AZ**.
4. Settings:
   - DB instance identifier: `college-rag-db`
   - Master username: `ragadmin`
   - Credentials management: **Self managed** → type a strong password
     **and write it down**. Avoid `@ : / ? #` in it, since they break the
     connection URL.
5. Instance configuration: **db.t4g.micro**.
6. Storage: **gp3**, **20 GB**.
7. Connectivity:
   - Compute resource: **Don't connect to an EC2 compute resource**
   - **Public access: No**
   - VPC security group: **Choose existing** → `rag-db-sg` (remove `default`)
8. Expand **Additional configuration** → **Initial database name:**
   `college_rag`. (This creates the database for you.)
9. **Create database**. It takes 5–10 minutes. When the status is
   *Available*, open it and copy the **Endpoint**, e.g.
   `college-rag-db.abc123.ap-south-1.rds.amazonaws.com`.

Your connection URL, used in both machines' `.env`:

```
DATABASE_URL=postgresql://ragadmin:<PASSWORD>@<ENDPOINT>:5432/college_rag?sslmode=require
```

You don't need to install pgvector yourself: the setup script turns it on.

## Part 6: App server (EC2)

1. EC2 → **Launch instance**.
2. Name: `college-rag-app`.
3. Image: **Ubuntu** → **Ubuntu Server 24.04 LTS**, architecture **64-bit (x86)**.
4. Instance type: **t3a.large**.
5. Key pair: `rag-key`.
6. Network settings → **Edit** → **Select existing security group** → `rag-app-sg`.
7. Storage: **30** GiB **gp3**.
8. **Launch instance**.
9. Fixed IP: left menu **Elastic IPs** → **Allocate Elastic IP address** →
   Allocate → select it → **Actions → Associate** → choose
   `college-rag-app` → Associate. Note this IP: it's your site's address.

## Part 7: Install the app

### 7a. Log in and get the code

```bash
ssh -i ~/.ssh/rag-key.pem ubuntu@<APP-IP>       # type "yes" the first time
```

Your prompt changes to `ubuntu@ip-...`: you are now on the server. Download
the code from GitHub:

```bash
git clone https://github.com/sarathi001/college-rag.git
cd college-rag
```

Only what you pushed to GitHub reaches the server. `.env` is never in the
repo (it's in `.gitignore`): each server gets its own in the next step.

### 7b. Run the setup script

```bash
bash deploy/setup.sh app _       # "_" = no domain yet; takes ~10 minutes
```

The first run stops and asks you to fill in `.env`:

```bash
nano .env
```

Set `DATABASE_URL` (from Part 5) and `DEEPSEEK_API_KEY`. Save with
**Ctrl+O, Enter**, exit with **Ctrl+X**. Then run it again:

```bash
bash deploy/setup.sh app _
```

It installs everything, creates the tables, downloads the models, sets
`REFRESH_MODE=queue` (this server never crawls), and starts the app behind
nginx. It ends by printing a health check.

**Test it:** open `http://<APP-IP>/` in your browser. The chat page loads;
it can't answer about any college until Part 9.

> If the script hangs at "Database: connect", the `rag-db-sg` rules from
> Part 4 are wrong.

## Part 8: The worker (GPU machine)

Needs the GPU quota from Part 2.

1. EC2 → **Launch instance**. Name: `college-rag-worker`.
2. Image: in the search box type **Deep Learning Base OSS Nvidia Driver GPU AMI
   (Ubuntu 24.04)** → open the **AWS Marketplace AMIs** or **Quick Start**
   result from Amazon → Select. It comes with the NVIDIA driver installed.
   (Plain Ubuntu 24.04 also works: the script installs the driver and asks
   you to reboot once.)
3. Instance type: **g4dn.xlarge**.
4. Key pair: `rag-key`.
5. Network settings → **Edit** → **Select existing security group** →
   `rag-worker-sg`. Keep *Auto-assign public IP* **Enabled** (the worker
   needs the internet to crawl).
6. Storage: **100** GiB **gp3**.
7. **Advanced details** → **Shutdown behavior: Stop** (the default: check
   it is *not* Terminate).
8. **Launch instance**. No Elastic IP needed: the worker's IP changes on
   every start, which is fine. Copy the current one from the instance page.

> "You have requested more vCPU capacity than your current limit": the quota
> isn't approved yet. "Insufficient capacity": try again later, or pick a
> different subnet (availability zone) under Network settings.

Log in, get the code and run the setup:

```bash
ssh -i ~/.ssh/rag-key.pem ubuntu@<WORKER-IP>
git clone https://github.com/sarathi001/college-rag.git
cd college-rag
bash deploy/setup.sh worker      # stops and asks for .env
nano .env                        # set DATABASE_URL (same as the app server)
bash deploy/setup.sh worker
```

The worker needs only `DATABASE_URL`; it doesn't call DeepSeek. The script
installs Chromium, sets `EMBEDDING_DEVICE=cuda`, checks the GPU works, and
installs the worker service.

**How the worker switches itself off** (so a forgotten GPU can't bill you
~$420 a month):

- After it has run jobs and the queue is empty, it powers off, unless you
  are logged in over SSH.
- With no jobs and nobody logged in for **2 hours**, it powers off.
- **12 hours** after it starts, it powers off no matter what. If you
  genuinely need longer, cancel it on the worker with `sudo shutdown -c`.

Powering off from inside means **stop**, so the disk, drivers and models are
kept and the next start takes about a minute.

## Part 9: First refresh

Do the first college on its own while logged into the worker, to see how
long one takes:

```bash
.venv/bin/python -m app.cli inspect --college pes   # optional: what it will crawl
.venv/bin/python -m app.cli queue --college pes
journalctl -u college-rag-worker -f                 # watch; Ctrl+C stops watching only
```

In a second terminal, watch memory with `free -h`. Note how many minutes the
college took: that number lets you predict 100 and 1000 colleges.

Then queue the rest and log out:

```bash
.venv/bin/python -m app.cli queue --college cbit-hyderabad vnr-vjiet bit bmsce rvce msrit
exit
```

The worker runs them (3 at a time) and stops itself when the queue is empty.
Follow progress from the app server: `.venv/bin/python -m app.cli queue --list`,
or `http://<APP-IP>/refresh/status`. Then try questions in the chat page.

## Part 10: Domain and HTTPS (optional)

1. Buy a domain anywhere. In its DNS settings add an **A record** pointing to
   the app server's Elastic IP.
2. On the app server:
   ```bash
   bash deploy/setup.sh app yourdomain.com
   sudo certbot --nginx -d yourdomain.com
   ```
   certbot gets a free certificate and renews it automatically.

---

## Day to day

### Refresh colleges

1. Queue from the app server:
   ```bash
   .venv/bin/python -m app.cli queue --college pes bit   # or: --all
   ```
   or over HTTP:
   ```bash
   curl -X POST https://<domain>/refresh -H "Authorization: Bearer <ADMIN_TOKEN>" \
     -H 'Content-Type: application/json' -d '{"college_ids": ["pes", "bit"]}'
   ```
2. EC2 console → `college-rag-worker` → **Instance state → Start**.
3. It runs the queue and stops itself. Check with `cli queue --list` or
   `/refresh/status`.

Refreshes are incremental: unchanged pages are skipped, so repeat refreshes
are much quicker than the first. Add `--force` to re-embed everything (only
needed after changing the embedding model).

### Get new code onto the servers

Every change goes the same way: **commit and push on your Mac, then pull on
the servers.**

```bash
# on your Mac
git add -A && git commit -m "..." && git push

# on each server
cd ~/college-rag && git pull
```

After pulling:

- **App server:** `bash deploy/setup.sh app _` (or your domain). It's safe to
  re-run: it installs new dependencies and restarts the app. For a change to
  Python code or `config/` only, `sudo systemctl restart college-rag` is
  enough.
- **Worker:** start it first if it's stopped, then `bash deploy/setup.sh
  worker`. For a change to Python code or `config/` only,
  `sudo systemctl restart college-rag-worker` is enough. The worker service
  loads the code once when it starts, so without a restart it keeps using
  the old code until the next boot.

### Add a college

1. Add it to `config/colleges.yaml` on your Mac; commit and push.
2. App server: `git pull`, then `sudo systemctl restart college-rag` (so it
   shows up in the chat).
3. Start the worker, log in, `git pull`, then
   `sudo systemctl restart college-rag-worker`.
4. Queue the college (from either machine). If you are still logged into the
   worker, it runs straight away; log out and it stops itself when done.

### Useful commands

| Task | Where | Command |
|---|---|---|
| App logs | app | `journalctl -u college-rag -f` |
| Restart the app after a `.env` change | app | `sudo systemctl restart college-rag` |
| Queue status | either | `.venv/bin/python -m app.cli queue --list` |
| Index size per college | either | `.venv/bin/python -m app.cli status` |
| Worker logs | worker | `journalctl -u college-rag-worker -f` |
| Work on the worker without it running jobs | worker | `sudo systemctl stop college-rag-worker` |
| Cancel a scheduled power-off | worker | `sudo shutdown -c` |
| Accuracy test (reranker on vs off) | app | `.venv/bin/python -m app.cli eval --college pes` |

### If a job shows "failed"

- *"Worker stopped before the job finished"*: the machine was stopped
  mid-job. Queue it again; unchanged pages are skipped, so it resumes quickly.
- *"Timed out after 90 minutes"*: one college took too long. Look at
  `journalctl -u college-rag-worker` on the worker; raise
  `WORKER_COLLEGE_TIMEOUT_MINUTES` in the worker's `.env` if the site is just
  large and slow.
- *"no GPU is visible"*: run `nvidia-smi` on the worker.

## Saving money and shutting down

- The worker costs almost nothing while stopped. Check it **is** stopped
  after a refresh (EC2 → Instances → *Instance state*).
- To pause everything for a while: stop the app server too. RDS can only be
  stopped for 7 days at a time (AWS restarts it after that).
- To delete everything for good: terminate both instances, delete the RDS
  database, **release the Elastic IP** (it bills while unattached), and
  delete leftover volumes and snapshots under EC2 → Elastic Block Store.
