# Eval observations

A dated log of what each eval run showed and **why**: not a scoreboard.

The question sets are small (tens of questions per college) and were mostly
written by reading the indexed pages, so they lean toward findable facts.
A swing of one or two questions between runs is noise. What is worth
recording is the *cause* of each failure, and whether the same cause shows up
on more than one college. A fix is general only if it is justified by a
cause, not by a score.

Each entry: what changed, the numbers, the failures and their causes, and
what is still unexplained.

---

## 2026-11-26 — first baseline, PES only (data crawled 2026-10-08)

- **Change:** none; the eval was new.
- **Correct:** 42/46 with reranker, 38/46 without (after fixing two scorer
  bugs that marked correct answers wrong).
- **Failures:** all retrieval misses or chunks cut before reaching the model.
  None were the model writing a wrong answer from correct sources.
- **Data problems found while writing the questions** (more important than
  the score):
  - keyword search returned zero results for every natural-language question
  - ~24% of chunks were site menus and footers
  - the placements page was indexed as "₹0 lpa Highest Salary", "0+
    Companies": animated counters captured before they ran
  - page types mislabelled (`/placements/` typed as `courses`)
  - ENABLE_RERANK was off in `.env` without anyone knowing

## 2026-11-26 — after a normal refresh

- **Change:** fresh crawl. 35 pages changed on the live site.
- **Correct:** 44/46 with reranker, 41/46 without.
- **Observed:** one expected answer changed on the site itself (entrance
  window went from "November, 2026 to July, 2027" to exact dates). A refresh
  keeps data current; it does not verify it.

## 2026-11-29 — keyword search, number check, crawler fixes

- **Changes:** keyword search OR-ed with college name removed; number check;
  candidates 20→15; menus stripped; counters read from data attributes; PDF
  parsing reworked; forced re-crawl.
- **Correct:** 44/46 in both modes.
- **Failures moved rather than shrank:** `fee-mba` (reranker only),
  `fee-mca` (no reranker only), `elig-bca` (both; retrieval miss after the
  re-crawl re-chunked pages). Same score, different questions: this is the
  noise floor of a 46-question, one-college set.
- **Solid gains, by cause rather than score:** placement figures now real
  (₹68 lpa, 440+ companies). Number check rejected 0 of 92 correct answers.
  Refresh 1h49m → 7 min.
- **Not decided on this evidence:** whether the reranker earns its 3–9 s per
  answer. Both modes scored the same; decide with more colleges.
- **Risk introduced, then reduced:** stripping `<header>` and `<aside>` was
  chosen on PES alone, where neither holds content. Other Indian college
  sites put admission tickers and notice boards there, so both are kept
  until other colleges show it is safe.
- **Separate bug found:** no timeout on the DeepSeek client. A stalled request
  hung an eval for hours; a student would have waited just as long. Now 45 s.

## 2026-11-29 — router, while adding six colleges

- "Can you explain a bit about GATE?" routed to Bangalore Institute of
  Technology, because its acronym "bit" matched the English word. Fixed:
  acronyms that are everyday words match only in capitals.
- "RV college" was not recognised (two-letter acronym, too short to derive).
  Fixed with config aliases.
- MSRIT's configured name was misspelled ("Ramiah Institue"), so "Ramaiah"
  would not have matched.
