# Architecture decisions

Why this system is built the way it is. Written so the reasoning survives past
the conversation that produced it, and so a future change can be judged against
the original intent rather than re-argued from scratch.

Last updated: 2026-10-08

---

## 1. The problem

Indian students ask questions whose answers are **specific, current, and
consequential**: when applications open, what the fee is, what last year's
placements looked like, whether they are eligible.

A wrong answer here is not a bad user experience. A student who misses a
deadline because a chatbot gave them the previous year's date has been actively
harmed. That single sentence is the constraint the whole architecture is built
around.

So the requirement is not "answer college questions." It is:

> **Answer only what can be traced to the college's own official website, show
> the student that source, and say "I don't know" rather than guess.**

---

## 2. The decision

**Retrieval-Augmented Generation over each college's official website.**

The language model is never trained on college data. At question time the
system retrieves the relevant passages from an index built out of official
pages, hands them to the model, and requires the answer to come from those
passages with a citation attached.

Freshness comes from re-crawling and re-indexing, not from retraining.

---

## 3. Options considered

### 3.1 Fine-tune a model on college data (rejected)

The original instinct, and it identified the right problem: base models invent
college facts. But fine-tuning is the wrong mechanism for it.

- **Fine-tuning shifts style and behaviour, not factual lookup.** "The deadline
  is 31 March" gets smeared rather than stored. The thing the product must be
  exactly right about is what this method is worst at.
- **No citations.** A student cannot verify the answer, which removes the only
  real defence against a wrong one.
- **Per-college isolation is impossible.** One combined model blurs College A's
  deadline into College B's. One model per college means 50 models to host.
- **Every refresh risks regression**, so each would need an eval and rollback
  harness before reaching students.
- **Cost:** roughly $400 to $2,900 a month depending on model size and refresh
  frequency, versus well under $150 for the chosen approach.

Running it locally on a Mac changes none of this. It only makes it slower.

### 3.2 Model plus live web search (rejected as the primary path)

A legitimate architecture with real advantages: no infrastructure, always
current, works for any college immediately.

Rejected because **you cannot control which source it lands on.** Searching for
a college's admission dates typically surfaces aggregator sites above the
college's own domain, and those aggregators are exactly where stale and
incorrect admission data lives. The product's promise is "from the official
site, here is the link," and web search cannot guarantee that.

Secondary issues: higher per-question cost, slower, and non-deterministic
(the same question can return different answers on different days).

**Still worth adding later** as a fallback for colleges that are not indexed.
See open questions.

### 3.3 RAG over official sites (chosen)

- Exact passages retrieved, so dates and figures survive intact
- Every answer carries the official URL it came from
- Hard per-college isolation via a database filter
- Cheapest per question of the three
- Freshness is a re-index, which is fast, cheap and reversible

Accepted cost: it only works for colleges that have been indexed, and it
requires crawling infrastructure to maintain.

---

## 4. How it works

**Ingestion, on every refresh**

```
root URL -> discover (robots.txt, sitemaps) -> prioritise -> fetch
         -> judge relevance by content -> chunk -> embed -> pgvector
```

**Chat, per message**

```
message -> route -> college question  -> retrieve (that college only)
                                      -> rerank -> answer with citations
                 -> general question  -> plain answer, no retrieval
                 -> ambiguous         -> ask which college
```

---

## 5. Why each layer exists

Every component traces to a stated requirement. Nothing here is architecture
for its own sake.

| Layer | Requirement it serves |
|---|---|
| Crawl, chunk, embed, retrieve, cite | The product thesis itself |
| `college_id` filter on every query | One college's facts must never answer another's question |
| Content hashing on refresh | Refresh must be cheap enough to run nightly |
| Deleting pages that vanish | Stale facts must stop being citable |
| Sitemap auto-discovery | Hand-configuring URL patterns does not scale past a handful of colleges |
| Content-based relevance scoring | URL patterns miss pages like `/node/8891` that are genuinely useful |
| Hybrid vector + keyword search | Vector search blurs exact strings such as dates and course codes |
| Reranker | Accuracy on exact-fact questions. **Optional** |
| Router | Students must not have to know internal college ids |
| General-question path | One assistant handles both college and career questions |
| Postgres-backed sessions | Carry-forward must survive a reload and work across workers |
| Citations shown in the UI | The verification mechanism, and the trust feature |

**Deliberately optional.** Two can be switched off today with no measurable
loss, and should be until there is evidence they are needed:

- `ENABLE_RERANK=false` saves a ~2GB model download and some RAM
- Docling can be skipped; PyMuPDF alone handles most PDFs

---

## 6. What was deliberately not built

- **Training or fine-tuning of any kind.** See 3.1.
- **A vector database service** (Pinecone, Weaviate). pgvector on the existing
  Postgres is sufficient at this scale and adds no new system to run.
- **A paid embedding API.** Self-hosted BGE-M3 costs nothing and keeps college
  data on our own infrastructure.
- **A college dropdown in the UI.** A dropdown would have been simpler than the
  router. Natural language was chosen as the better product. This is the one
  place where elegance was bought with complexity, and it is a reasonable thing
  to revisit if routing misfires in real use.
- **Multi-college comparison.** "Which is better, X or Y?" currently asks the
  student to pick one. Real comparison needs retrieval across two colleges and
  a prompt that keeps their facts separate.

---

## 7. Accuracy controls

In the order they matter:

1. **The grounding prompt** (`app/query/generator.py`) forbids any fact not in
   the retrieved sources, requires a citation on every date, fee and figure,
   requires exact quoting of dates, requires surfacing conflicts rather than
   silently picking one, and requires the exact phrase *"I couldn't find this
   on the official website"* instead of a guess. **Read it before changing it.**
   Most regressions in systems like this come from loosening that prompt.
2. **`college_id` filtering**, verified against two colleges seeded with
   near-identical text.
3. **The general-answer prompt** (`app/query/general.py`) carries the inverse
   rule: never state a specific college's figures, because nothing verifies
   them in that mode.
4. **Reranking**, so the passages that actually answer the question reach the
   model.
5. **Citations surfaced in the UI**, so a student can check.

---

## 8. Known limitations and risks

**Data quality is the real risk, not architecture.** As of this writing the
pipeline has been validated against a synthetic site, not a live college. Indian
college websites keep deadlines in notice-board PDFs, scanned images and tables
that are images. If coverage comes back thin, no amount of routing or reranking
compensates. **This is the thing to validate before building anything further.**

**"Latest" is a strong promise.** A nightly refresh still means up to 24 hours
stale, and during admission season dates move daily. The citation is the
mitigation. A visible "checked on <date>" would make the promise match reality.

**Crawls break silently.** Sites redesign, sitemaps disappear, and coverage can
drop to near zero while the assistant keeps politely saying it could not find
anything. Needs a coverage alert before scaling past a handful of colleges.

**Per-college tuning has not been eliminated, only reduced.** Auto-discovery
handles most sites. Some will still need `seed_paths` or an alias. The
`inspect` command exists to surface that in seconds rather than after a
15-minute crawl.

**Sessions are not authenticated.** A session id in `localStorage` identifies a
conversation. Fine for now; revisit before any personal data enters the system.

---

## 9. Open questions

**Should colleges supply data directly?** For a college that is a paying
customer, an admin screen or a feed would be more accurate than crawling their
own website, and they have the incentive to keep it current. Crawling is the
right answer for colleges that are not customers. Both can coexist; the schema
already supports it. Worth deciding before the institutional sales motion
hardens.

**Web search as a fallback** for colleges that are not indexed, clearly labelled
as unverified, so the answer is "here is what the web says, which we have not
verified against the official site" rather than silence.

**Multi-college comparison**, which students ask for constantly.

**Where production runs.** Self-hosting the generation model becomes relevant if
an institutional buyer requires data residency. The code already supports it:
`DEEPSEEK_BASE_URL` can point at Bedrock, Azure or an India-region host with no
other change.

---

## 10. Revisit this document when

- The first real college has been indexed and coverage measured
- Answer quality is tested against real student questions
- A college asks to supply its own data
- Routing misfires often enough to reconsider a dropdown
- An institutional buyer raises data residency

---

## Decision log

| Date | Decision |
|---|---|
| 2026-09-23 | RAG chosen over fine-tuning. Initial pipeline built: crawl, chunk, pgvector, retrieve, generate with citations |
| 2026-09-23 | DeepSeek V4-Flash chosen for generation; self-hosted BGE-M3 for embeddings; pgvector over a dedicated vector DB |
| 2026-09-27 | Auto-discovery added (robots, sitemaps, relevance scoring), replacing hand-written URL patterns per college |
| 2026-10-07 | Routing layer and chat UI added, so students never supply a college id and general career questions are handled in the same assistant |
| 2026-10-08 | Approach reviewed end to end. Confirmed. Next step is validating data quality on real colleges rather than adding features |
| 2026-11-26 | Accuracy eval added (`app/eval.py`, 46 PES questions). Baseline 44/46 with reranker. Found: keyword search returned nothing, ~24% of chunks were site menus, placements counters indexed as "₹0 lpa" |
| 2026-11-29 | Keyword search switched from AND to OR with the college name removed (retrieval 39→41/42). Number check added after generation: 0 false rejections in 92 answers. Candidates cut 20→15 (same accuracy, 25% faster rerank). Crawler strips header/nav/footer and reads counter values from data attributes. PDFs: PyMuPDF first, Docling only for ≤30-page PDFs, OCR only for scans (PDF parsing went from hours to ~100 s). ONNX rejected (would downgrade transformers); int8 quantization rejected (far slower on Apple Silicon) |
| 2026-12-16 | AWS layout: always-on EC2 app server (t3a.large, keeps the reranker), RDS Postgres, and a GPU worker (g4dn.xlarge) for **all** refreshes, first and repeat. The public server never crawls: `REFRESH_MODE=queue` makes `/refresh` add a row to `refresh_requests`, which the worker runs when started by hand, then powers itself off (idle 2 h / 12 h caps). Rejected: Lightsail (no GPU, awkward to reach RDS); repeat refreshes on the app server (Chromium on the public box, competes with chat for CPU and RAM, two crawl environments); a weekly schedule (manual for now) |
