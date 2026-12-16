# College Information Assistant (RAG)

Answers student questions about colleges — admissions, placements, courses,
fees, deadlines — using each college's **own official website** as the only
source, with a citation on every fact.

For why the system is built this way, and what was deliberately left out, see
[DECISIONS.md](DECISIONS.md).

**The model is never trained on college data.** It looks facts up at question
time from a vector index and answers from what it retrieves. "Refresh" re-crawls
and re-indexes; it never retrains anything. That is what makes answers exact,
citable, instantly updatable, and cheap.

---

## Architecture

**Ingestion (runs on every refresh)**

```
root URL only  ->  DISCOVER   robots.txt -> sitemap(s) -> full page inventory
                              (falls back to walking links if no sitemap)
               ->  PRIORITISE score every URL, crawl the most promising first
               ->  FETCH      Crawl4AI (HTML) + Docling/PyMuPDF (PDFs)
               ->  JUDGE      score the page's CONTENT, keep what a student
                              would actually ask about
               ->  chunk (~600 tokens, structure-aware)
               ->  embed (BAAI/bge-m3, self-hosted)
               ->  pgvector on Postgres
```

Adding a college takes three lines of config: an id, a name, and the root URL.
No per-site URL patterns. See [Auto-discovery](#auto-discovery) for how that
works and when to override it.

**Chat (runs per message)**

```
message  ->  ROUTE  ->  college named / carried forward -> grounded RAG + citations
                     -> general career or education question -> plain answer
                     -> near miss -> "did you mean X?"
                     -> no college and one is needed -> "which college?"
                     -> college not indexed -> says so, never guesses
```

Students never type a college id. See [Chat and routing](#chat-and-routing).

**Query (runs per student question)**

```
question  ->  embed  ->  hybrid search in pgvector (vector + keyword, scoped
              to one college)  ->  rerank (BGE-reranker)  ->  DeepSeek writes
              the answer from the retrieved chunks, with citations
```

### Why each piece

| Stage | Tool | Cost |
|---|---|---|
| Crawl HTML | Crawl4AI (self-hosted) | Free |
| Parse PDFs | Docling + PyMuPDF | Free |
| Embed | BAAI/bge-m3 (self-hosted) | Free |
| Store + search | pgvector on Postgres/RDS | Free extension |
| Rerank | BAAI/bge-reranker-v2-m3 | Free |
| Generate | DeepSeek V4-Flash | ~$0.14 / $0.28 per M tokens |

Everything except generation runs on your own infrastructure, so college data
never leaves your servers during ingestion or retrieval.

---

## Setup

### 1. Postgres with pgvector

Local (Docker):

```bash
docker run -d --name college-pg \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=college_rag \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

On RDS: create the instance, then `CREATE EXTENSION vector;` once.

### 2. Install

```bash
git clone https://github.com/sarathi001/college-rag.git && cd college-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium    # Crawl4AI needs a browser
```

### 3. Configure

```bash
cp .env.example .env
# set DATABASE_URL and DEEPSEEK_API_KEY
```

### 4. Create tables

```bash
python -m app.cli init
```

### 5. Add a college

Three lines in `config/colleges.yaml`:

```yaml
colleges:
  - id: pes
    name: PES University
    base_url: https://pes.edu/
```

That's all. The crawler works out the site's structure itself.

### 6. Check what it found (do this first)

```bash
python -m app.cli inspect --college pes
```

A dry run: reads robots.txt and the sitemap, scores every URL, and prints what
it would crawl and in what order. No page content is fetched, so it takes
seconds. Confirm the page count looks sane and that admissions/fees/dates pages
appear near the top before spending time on a real crawl.

### 7. Index it

```bash
python -m app.cli refresh --college pes
```

The first run downloads the embedding model (~2GB) and crawls the site. Expect
several minutes for a few hundred pages.

### 8. Ask

```bash
python -m app.cli ask --college pes "What is the B.Tech admission deadline?"
```

Then open the cited URL and confirm the page really says that. It is the
fastest check on whether your crawl caught the right pages.

---

## Auto-discovery

Adding a college needs only a root URL because the crawler discovers structure
rather than being told it.

**1. robots.txt** names the sitemap and lists paths not to fetch. Both are
respected.

**2. Sitemaps** are the big win. Most college sites run on WordPress or Drupal
and publish a complete inventory of their pages, often without anyone
realising. The crawler expands sitemap indexes recursively, so one request can
yield the site's entire URL list without crawling anything. If no sitemap
exists, it falls back to walking links from the homepage, which works but is
slower and can miss unlinked pages.

**3. Relevance scoring** replaces hand-written URL patterns. Two stages, and
the split matters:

- **URL scoring** runs before fetching and sets crawl *order*, so a limited page
  budget goes to admissions and fees rather than the photo gallery. It is never
  the sole reason to skip a page.
- **Content scoring** runs after fetching and decides whether to *index*. This
  is what rescues a page at `/node/8891` whose URL says nothing but whose body
  is plainly a course description, and what drops a page whose URL looked
  promising but whose body is empty.

Scoring uses a topic vocabulary (`app/ingest/relevance.py`) covering the
synonyms Indian college sites actually use: admission, eligibility, counselling,
cutoff, intake, placement, CTC, fee, scholarship, important-dates,
notification, hostel and so on. It also rewards concrete facts, since a page
with rupee amounts, percentages and dates is far more likely to hold an answer.

Thresholds lean permissive on purpose. Missing an admission deadline is a
product failure; indexing a marginal page costs a fraction of a cent.

**Subdomains** on the institution's domain are followed automatically, so
`admissions.pes.edu` is picked up without being declared. A generic blocklist
skips the predictably noisy ones (`news.`, `events.`, `blog.`, `lms.`).

### When to override

Only when `inspect` shows a problem. In `config/colleges.yaml`:

| Field | Use it when |
|---|---|
| `seed_paths` | A section exists but is neither in the sitemap nor linked from the homepage |
| `exclude_patterns` | One site has an unusually large archive the generic rules miss |
| `include_patterns` | You deliberately want to scope a crawl to one section. Blunt: if set, *only* matching URLs are crawled |

### Tuning knobs (`.env`)

| Setting | Effect |
|---|---|
| `MIN_RELEVANCE_SCORE` | Lower keeps more pages. Default 1.0 is permissive |
| `MAX_PAGES_PER_COLLEGE` | Page budget per college per refresh |
| `CRAWL_OVERFETCH` | How many extra pages to fetch, since content filtering rejects some |
| `MAX_CRAWL_CANDIDATES` | Cap on URLs pulled from sitemaps before filtering |

If coverage looks thin after a refresh, lower `MIN_RELEVANCE_SCORE` to `0` and
re-run with `--force` to see what was being dropped.

---

## Running the app

```bash
source .venv/bin/activate          # every new terminal
python -m uvicorn app.api:app --reload --port 8000
```

Open **`http://localhost:8000`** for the chat page. API reference is at
`/docs`, which is a developer tool rather than something to hand a student.

Using `python -m uvicorn` rather than bare `uvicorn` makes sure it runs inside
your virtualenv instead of whichever uvicorn is first on your PATH.

---

## Chat and routing

The chat page at `/` is the student-facing interface. One text box, no college
picker, no ids.

### What happens to each message

Every message is routed before it is answered:

| Situation | What the student sees |
|---|---|
| Names a college you have indexed | Grounded answer with sources, from that college only |
| Names it with a typo | "I don't have a college called X. Did you mean **PES University**?" |
| Follow-up with no college named | Answered about the college from earlier in the chat, with a quiet note saying which |
| College-specific but nothing to go on | "Which college are you asking about?" with tappable options |
| Names two colleges | Asks which one |
| Names a college you have **not** indexed | Says so plainly, lists what it does cover. Never invents figures |
| General career or education question | Answered directly, no retrieval, no citations |

The header always shows which college the conversation is currently scoped to,
with an × to clear it. That chip is the session's real state, not a guess, so
it stays put through general questions and comes back on the next follow-up.

### How a college gets identified

Deterministic matching first, so most messages never cost an API call:

- the full name, the id, and each distinctive word ("chaitanya", "vignana")
- acronyms, derived properly: `PES University` → `pesu`,
  `VNR Vignana Jyothi Institute of Engineering and Technology` → `vnrvjiet`
- run-together spellings, so "vnrvjiet" matches even without spaces
- generic words are deliberately excluded: "technology" and "engineering"
  belong to half the colleges in India and must never match one

Only when that finds nothing does one cheap classification call decide whether
the message is college-specific or general, and extract any college name for
fuzzy matching. If that call fails, a keyword heuristic takes over, so the
router degrades rather than breaking.

Add nicknames the deriver cannot guess with `aliases:` in `colleges.yaml`:

```yaml
  - id: cbit-hyderabad
    name: Chaitanya Bharathi Institute of Technology
    base_url: https://www.cbit.ac.in/
    aliases: ["CBIT Gandipet"]
```

### General questions

Career, exam and course questions are answered without retrieval, under a
prompt whose main rule is the inverse of the RAG one: **never state a specific
college's fees, deadlines, cutoffs or placement numbers**, because nothing
verifies them in that mode. When a question needs those, it says it can look
them up and asks which college, which routes the next message to RAG.

### Conversation memory

Sessions live in Postgres (`chat_sessions`, `chat_messages`), not in process
memory, so carry-forward survives a `--reload` and works across workers. The
browser keeps only a session id in `localStorage`.

### Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /` | The chat page |
| `POST /chat` | Send a message. No college id needed |
| `POST /chat/reset` | Forget a conversation and its college |
| `POST /ask` | Direct question against a known `college_id`, unchanged |

| Endpoint | Purpose |
|---|---|
| `GET /` | Student-facing chat page |
| `POST /chat` | Chat message, routed automatically (no college id) |
| `POST /ask` | Direct question against a specific `college_id` |
| `POST /refresh` | **The refresh button.** Re-crawl + re-index (admin token). With `REFRESH_MODE=queue` it only queues a job for the worker |
| `GET /refresh/status` | Queued jobs, and the last refresh per college |
| `GET /colleges` | Indexed colleges with page/chunk counts |
| `GET /colleges/{id}/inspect` | Dry run: what auto-discovery found (admin token) |
| `GET /health` | Liveness + active model config |

Ask:

```bash
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{
  "question": "What is the fee for B.Tech CSE?",
  "college_id": "your-college-id"
}'
```

Refresh:

```bash
curl -X POST localhost:8000/refresh \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H 'Content-Type: application/json' -d '{
  "college_id": "your-college-id"
}'
```

Several at once: `"college_ids": ["a", "b"]`. Omit both for every college.

`/refresh` and `/colleges/{id}/inspect` are admin endpoints: they need the
`ADMIN_TOKEN` from `.env` as a bearer token, and are switched off entirely
while it is unset. The CLI talks to the database directly and needs no token.

---

## How refresh stays cheap

Every page's text is hashed. On refresh, a page whose hash is unchanged is
skipped entirely — no re-chunking, no re-embedding, no write. Only pages that
actually changed cost anything. Pages that disappeared from the site are
deleted, so stale facts can't be cited.

On one machine, run it directly (`cli refresh`), by hand or on a schedule:

```bash
0 3 * * * cd /path/to/college-rag && .venv/bin/python -m app.cli refresh --all
```

**Separate worker (the AWS setup).** With `REFRESH_MODE=queue`, the app never
crawls: `POST /refresh` and `cli queue` add a job to the `refresh_requests`
table, and a worker machine runs it with `cli worker`. On AWS the worker is a
GPU instance that is started by hand, runs the queue, and powers itself off
(`app/worker.py`, [deploy/AWS.md](deploy/AWS.md)).

```bash
python -m app.cli queue --college pes bit   # queue a job
python -m app.cli queue --list              # job status
python -m app.cli worker                    # run queued jobs here, then exit
```

---

## Accuracy controls

The things that keep answers correct, in the order they matter:

1. **The system prompt** (`app/query/generator.py`) forbids any fact not in the
   retrieved sources, requires a citation on every date/fee/number, requires
   exact quoting of dates, and requires saying *"I couldn't find this on the
   official website"* rather than guessing. Read it before changing it.
2. **The number check** (`app/query/verify.py`) — after generation, every
   number in the answer must appear in one of its sources. If one does not,
   the student gets "couldn't find" and the source links instead. No LLM call.
   `VERIFY_NUMBERS=false` turns it off.
3. **`college_id` filtering** in every query — one college's facts can never be
   offered as another's.
4. **Reranking** — retrieval casts a wide net (top 15), the reranker picks the
   5 that actually answer the question.
5. **Hybrid search** — vector search handles paraphrase, keyword search catches
   exact strings like a course code or a specific date. Keyword terms are
   OR-ed, with the college's own name removed, so a natural question still
   matches.
6. **Citations returned with every answer** — show them in your UI. It is both
   the trust feature and the way students verify.

Tuning knobs live in `.env`: `RETRIEVE_TOP_K`, `RERANK_TOP_N`, `CHUNK_TOKENS`.

### Measuring it

```bash
python -m app.cli eval --college pes                   # ~$0.05, with and without reranker
python -m app.cli eval --college pes --retrieval-only  # free, no API calls
```

Runs the question set in `eval/<college>_questions.yaml`, scores each answer
against the expected fact, and labels every failure with its cause (not
crawled, not extracted, retrieval miss, dropped by top-N, generation). Run it
before and after any change to retrieval, prompts or crawling. Expected
answers must be checked against the live site by hand: a refresh alone cannot
verify them, since the eval exists to catch what the crawler got wrong.

---

## Deployment notes

**Data residency.** Ingestion, storage and retrieval are all self-hosted. Only
the final generation call leaves your infrastructure. For institutional buyers
who require data stay in-region, point `DEEPSEEK_BASE_URL` at a Bedrock, Azure
AI Foundry or India-region endpoint — the API is OpenAI-compatible, so no code
changes. The direct DeepSeek API is hosted in China; fine for development,
worth routing elsewhere for production.

**Swapping the generation model.** `DEEPSEEK_MODEL` + `DEEPSEEK_BASE_URL` are
the only settings involved. Claude, OpenAI or a self-hosted model behind an
OpenAI-compatible gateway all drop in the same way.

**Swapping the embedding model** is not free: change `EMBEDDING_DIM` in `.env`
*and* the `vector(1024)` dimension in `sql/schema.sql`, then re-index with
`--force`. Vectors from different models are not comparable.

**AWS.** An EC2 app server, RDS PostgreSQL for the data, and a GPU worker
that is switched on only to refresh; step by step in [deploy/AWS.md](deploy/AWS.md).

**Scaling.** The HNSW index handles hundreds of thousands of chunks on a modest
instance. Ingestion runs on a separate worker from the API (`REFRESH_MODE=queue`); for
many colleges, run more workers against the same queue.

---

## Project layout

```
app/
  config.py            settings from .env
  colleges.py          college registry loader
  db.py                pool, schema bootstrap, upserts
  api.py               FastAPI: /ask, /refresh
  cli.py               command line
  worker.py            runs queued refreshes on the worker machine; powers it off
  ingest/
    discovery.py       robots.txt + sitemap expansion -> page inventory
    relevance.py       topic vocabulary scoring (replaces URL patterns)
    crawler.py         prioritised crawl + content-based filtering
    parser.py          PyMuPDF first; Docling for short PDFs, OCR only for scans
    chunker.py         structure-aware chunking + content hashing
    embedder.py        bge-m3 embeddings
    pipeline.py        refresh orchestration (incremental)
  query/
    router.py          intent + college resolution (aliases, fuzzy, carry-forward)
    chat.py            chat orchestration across all routes
    general.py         career/education answers, no retrieval
    retriever.py       hybrid vector + keyword search
    reranker.py        BGE reranker
    generator.py       DeepSeek call + the grounding prompt
    pipeline.py        retrieve -> rerank -> generate
  static/index.html    the chat page
config/colleges.yaml   the college registry
sql/schema.sql         pgvector schema
```
