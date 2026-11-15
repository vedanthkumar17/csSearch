"""FastAPI app for the CS domain search engine — answer-engine style."""
import difflib
import os
import re
from typing import Annotated

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
import psycopg
from psycopg.rows import dict_row

load_dotenv()

DATABASE_URL = os.environ.get("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is not set")

# ts_rank_cd with norm 16 (1+ln unique words) normalises across Wikipedia's
# long bodies vs Stack Overflow's short ones; boosted gently above baseline 1 by
# 0.15 * ln(1 + score) so community-vetted SO answers win near-ties without
# drowning encyclopaedic results.
def rank_sql(qnode="q"):
    return f"ts_rank_cd(d.search_vec, {qnode}, 16) * (1 + 0.15 * ln(1 + least(greatest(d.score, 0), 500)::numeric))"

CONTENT_ISO_WIKI = 12000
CONTENT_CAP_SO_Q = 8000
CONTENT_CAP_SO_A = 12000
FETCH_N = 60
PAGE_SIZE = 10

WIKI_HINTS = (
    "what is", "what are", "what was", "explain", "definition", "define",
    "difference between", "differences between", " vs", "versus",
    "comparison", "compare", "meaning of", "history of", "overview",
)
SO_HINTS = (
    "how to", "how do", "how can", "how does", "why does", "why do",
    "why is", "in python", "in java", "in c++", "in sql",
    "error", "exception", "traceback", "fix", "debug", "install",
    "convert", "reverse", "sort ", "parse", "split ", "command",
    "best way", "faster", "performance",
)
CODEISH = re.compile(r"[(){}\[\];=<>]|import |def |return |::|->|&&|\|\|")


def rank_expr(alias="d"):
    return rank_sql()


def classify(q: str) -> str | None:
    """Return preferred source for best_answer, or None for neutral queries."""
    ql = " " + re.sub(r"\s+", " ", q.strip().lower()) + " "
    if any(CODEISH.search(ql) for _ in [0]):
        return "stackoverflow"
    for h in SO_HINTS:
        if h in ql:
            return "stackoverflow"
    for h in WIKI_HINTS:
        if h in ql:
            return "wikipedia"
    # Neither code-like nor an explicit question: treat as a concept lookup
    # (encyclopaedic answer), with graceful fallback in /search.
    return "wikipedia"


# --- core-subject extraction & title-match preference for best_answer --------

FILLER_START = [
    "what is", "what are", "what was", "what were", "what's", "whats",
    "explain", "define", "definition of", "tell me about", "tell me",
    "difference between", "diff between", "differences between",
    "compare", "comparison of", "meaning of", "overview of", "history of",
    "about", "the concept of",
]


def core_subjects(qs: str) -> list[str]:
    """Strip filler words; return probable encyclopaedic subjects."""
    q = re.sub(r"[\?!,.]+$", "", qs.lower().strip())
    q = re.sub(r"\s+", " ", q).strip()
    for f in FILLER_START:
        while q.startswith(f + " ") or q == f:
            q = q[len(f):].strip()
    changed = True
    while changed:
        changed = False
        for art in ("a ", "an ", "the "):
            if q.startswith(art):
                q = q[len(art):].strip()
                changed = True
    segs = [s.strip() for s in re.split(r"\s+(?:vs\.?|versus|and|or|between)\s+", q)
            if s.strip()]
    return segs[:3]


def title_match_class(title: str, key: str) -> int:
    """1 = exact (title or Title (disambiguation)), 2 = starts with,
    3 = contains the key terms, 0 = no title match."""
    t = title.strip().lower()
    base = re.sub(r"\s*\([^()]*\)\s*$", "", t).strip()
    key = key.strip().lower()
    if not key or not base:
        return 0
    if t == key or base == key:
        return 1
    # "Title (disambiguation)" variants like "Python (programming language)"
    if re.search(rf"^{re.escape(key)}\s*[(\-–—:]", t):
        return 1
    if (base.startswith(key + " ") or base.startswith(key + ",")
            or re.match(rf"^{re.escape(key)}\b", base)):
        return 2
    if key == " ".join(re.split(r"\s+", key)) and all(
            re.search(rf"\b{re.escape(tok)}\b", base) for tok in key.split()):
        return 3
    return 0


app = FastAPI(title="CS Answer Engine", version="0.2")


def get_conn():
    return psycopg.connect(DATABASE_URL, row_factory=dict_row)


@app.get("/health")
def health():
    try:
        with get_conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT source, count(*)::int AS n FROM documents GROUP BY source")
            counts = {r["source"]: r["n"] for r in cur.fetchall()}
        return {"status": "ok", "documents": sum(counts.values()), "by_source": counts}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"db unavailable: {e}")


# --- SQL fragments -----------------------------------------------------------

BASE_COLS = """
d.source, d.source_id, d.title, d.url, d.tags, d.score,
d.question_body, d.answer_body, d.intro, LEFT(d.body, 30000) AS body,
"""

WHERE_PART = """
 d.search_vec @@ q {}
"""


def _where_fragment(params: dict, source, tag):
    conds = []
    if source:
        conds.append("d.source = %(source)s")
        params["source"] = source
    if tag:
        conds.append("%(tag)s = ANY(d.tags)")
        params["tag"] = tag.lower()
    return (" AND " + " AND ".join(conds)) if conds else ""


def fetch_ranked(cur, q: str, qs: str, source=None, tag=None, n=FETCH_N, tsquery_sql=None):
    """Full-text ranked rows (AND by default, OR n=..)."""
    params: dict = {"q": q, "n": n}
    where = _where_fragment(params, source, tag)
    qnode = tsquery_sql or "websearch_to_tsquery('english', %(q)s)"
    sql = f"""
SELECT {BASE_COLS}
       {rank_sql()} AS rank,
       count(*) OVER () AS total
FROM documents d, {qnode} q
WHERE d.search_vec @@ q{where}
ORDER BY rank DESC
LIMIT %(n)s
"""
    cur.execute(sql, params)
    rows = cur.fetchall()
    total = rows[0]["total"] if rows else 0
    return rows, total


def fetch_or_fallback(cur, q, source=None, tag=None, n=FETCH_N):
    terms = [t for t in re.split(r"\s+", q.strip()) if t]
    or_q = " or ".join(terms)
    if not or_q:
        return [], 0
    params: dict = {"or_q": or_q, "n": n}
    where = _where_fragment(params, source, tag)
    sql = f"""
SELECT {BASE_COLS}
       {rank_sql()} AS rank,
       count(*) OVER () AS total
FROM documents d, websearch_to_tsquery('english', %(or_q)s) q
WHERE d.search_vec @@ q{where}
ORDER BY rank DESC
LIMIT %(n)s
"""
    cur.execute(sql, params)
    rows = cur.fetchall()
    return rows, (rows[0]["total"] if rows else 0)


def fetch_trigram(cur, qs: str, source=None, tag=None, n=FETCH_N):
    """Title-trigram fuzzy fallback; sim first, RANK score as tiebreak."""
    params: dict = {"trgm_q": qs, "n": n}
    where = _where_fragment(params, source, tag)
    sql = f"""
SELECT {BASE_COLS}
       word_similarity(v.trgm_q, d.title) AS sim,
       {rank_sql("websearch_to_tsquery('english', %(trgm_q)s)")} AS tiebreak,
       count(*) OVER () AS total
FROM documents d, (SELECT %(trgm_q)s AS trgm_q) v
WHERE word_similarity(%(trgm_q)s, d.title) > 0.3{where}
ORDER BY sim DESC, tiebreak DESC
LIMIT %(n)s
"""
    cur.execute(sql, params)
    rows = cur.fetchall()
    return rows, (rows[0]["total"] if rows else 0)


# --- typo correction ---------------------------------------------------------

_vocab = None


def title_vocab(cur):
    """Most frequent words across document titles, for typo correction."""
    global _vocab
    if _vocab is None:
        try:
            cur.execute("""
SELECT lower(t) AS word, count(*) AS c
FROM documents d, unnest(string_to_array(d.title, ' ')) t
WHERE length(t) BETWEEN 3 AND 25
GROUP BY lower(t)
HAVING count(*) >= 2
ORDER BY c DESC
LIMIT 5000""")
            _vocab = [r["word"] for r in cur.fetchall()]
        except Exception:
            conn = cur.connection
            conn.rollback()
            _vocab = []
    return _vocab


def correct_query(qs: str, vocab: list[str]):
    """Correct query tokens against the title vocab (difflib, no accents)."""
    tokens = re.split(r"\s+", qs.strip())
    fixed = []
    for tok in tokens:
        low = tok.lower()
        if len(low) < 3 or low in vocab:
            fixed.append(tok)
            continue
        best = None
        for w in vocab[:2000]:
            if abs(len(w) - len(low)) > 2:
                continue
            ratio = difflib.SequenceMatcher(None, low, w).ratio()
            if best is None or ratio > best[1]:
                best = (w, ratio)
        fixed.append(best[0] if best and best[1] >= 0.65 else tok)
    return " ".join(fixed)


def content_for(r: dict) -> str:
    """Markdown-ish content shown inline on the card. The Wikipedia article
    body already begins with the intro text, so never prepend the intro
    again — show the content exactly once."""
    if r["source"] == "wikipedia":
        body = r["body"] or ""
        intro = (r["intro"] or "")[:100]
        if intro and not body.lstrip()[:100].startswith(intro[:50]):
            return clamp_md((intro + "\n\n" + body))
        return clamp_md(body)
    q = (r["question_body"] or "")[:CONTENT_CAP_SO_Q]
    a = (r["answer_body"] or "")[:CONTENT_CAP_SO_A]
    return f"{q}\n\n## Accepted answer\n\n{a}".strip()


def clamp_md(text: str, cap: int = CONTENT_ISO_WIKI) -> str:
    return (text or "")[:cap]


@app.get("/search")
def search(
    q: Annotated[str, Query(min_length=1, max_length=300)],
    source: Annotated[str | None, Query(description="wikipedia | stackoverflow")] = None,
    tag: Annotated[str | None, Query(max_length=50)] = None,
    page: Annotated[int, Query(ge=1, le=50)] = 1,
    page_size: Annotated[int, Query(ge=1, le=20)] = PAGE_SIZE,
):
    qs = q.strip()
    if not qs:
        raise HTTPException(status_code=400, detail="empty query")

    with get_conn() as conn, conn.cursor() as cur:
        rows, total = fetch_ranked(cur, qs, qs, source, tag)
        mode = "and"
        # OR expansion when AND is too strict
        if len(rows) < 3:
            orows, ototal = fetch_or_fallback(cur, qs, source, tag)
            if orows:
                seen = {(r["source"], r["source_id"]) for r in rows}
                rows = rows + [r for r in orows if (r["source"], r["source_id"]) not in seen]
                total = max(total, ototal)
                mode = "or"
                rows = rows[:page_size]

        # typo-corrected full-text (token-level edit correction)
        if len(rows) < 3:
            corrected = correct_query(qs, title_vocab(cur))
            if corrected and corrected.lower() != qs.lower():
                crows, ctotal = fetch_ranked(cur, corrected, corrected, source, tag)
                if crows:
                    seen = {(r["source"], r["source_id"]) for r in rows}
                    rows = rows + [r for r in crows if (r["source"], r["source_id"]) not in seen]
                    total = max(total, ctotal)
                    mode = "corrected"
                    rows = rows[:page_size * page]

        # trigram title similarity for typos
        if len(rows) < 3:
            trows, ttotal = fetch_trigram(cur, qs, source, tag)
            if trows:
                seen = {(r["source"], r["source_id"]) for r in rows}
                rows = rows + [r for r in trows if (r["source"], r["source_id"]) not in seen]
                total = max(total, ttotal)
                mode = "trigram"
                rows = rows[:page_size * page]

        # de-dup rows
        uniq = []
        seen = set()
        for r in rows:
            k = (r["source"], r["source_id"])
            if k not in seen:
                seen.add(k)
                uniq.append(r)
        rows = uniq

        # --- best answer selection.
        # (must run inside the connection block)
        #
        # Order of preference:
        #   1. exact title match (also "Title (parenthetical)" forms)
        #   2. title starting with the key terms
        #   3. title containing all key terms
        #   4. plain text rank (existing fallbacks)
        # Ties break toward the classifier's preferred source, then toward
        # shorter / more general titles. Filler words are stripped first so
        # "what is a binary search tree" matches "Binary search tree".
        preferred = classify(qs)
        subjects = core_subjects(qs)
        candidate_keys = []
        for s in subjects:
            for s2 in [s, s + "s"]:
                if s2 not in candidate_keys:
                    candidate_keys.append(s2)
        candidate_keys.append(qs.lower())

        def best_from(pool):
            scored = []
            seen_picks = set()
            for r in pool:
                if not (r["body"] or r["answer_body"]):
                    continue
                k = (r["source"], r["source_id"])
                if k in seen_picks:
                    continue
                seen_picks.add(k)
                best_c = 0
                for key in candidate_keys:
                    c = title_match_class(r["title"], key)
                    if c == 1:
                        best_c = 1
                        break
                    elif c and (best_c == 0 or c < best_c):
                        best_c = c
                if best_c:
                    pref = 1 if (preferred and r["source"] == preferred) else 0
                    # best_c: 1=exact, 2=starts with, 3=contains.
                    # pref: 1=preferred source, 0=other.
                    # len(r["title"]): shorter/more general titles rank higher in ties.
                    # rank: text relevance rank as final tiebreaker.
                    scored.append((best_c, pref, len(r["title"]), r.get("rank", 0), r))
            if scored:
                # 1. c ascending: Exact (1) < StartsWith (2) < Contains (3)
                # 2. -pref: Preferred source (-1) < Non-preferred (0)
                # 3. len(title): Shorter titles first
                # 4. -rank: Higher text rank first
                scored.sort(key=lambda x: (x[0], -x[1], x[2], -x[3]))
                return scored[0][4], scored[0][0]
            return None, 0

        best_pick = None
        best_class = 0
        if source:  # explicit filter overrides everything
            best_pick, best_class = best_from(rows)
            if best_pick is None and rows:
                best_pick, best_class = rows[0], 0
        else:
            best_pick, best_class = best_from(rows[:20])
            # For conceptual searches (preferred == "wikipedia"), trigger Wikipedia fallback
            # if combined results lack an exact title match (best_class != 1 or best_pick is from SO),
            # ensuring conceptual queries get authoritative encyclopedic answers.
            need_wiki_fallback = (
                preferred == "wikipedia" and (
                    best_pick is None or
                    best_class > 1 or
                    best_pick["source"] != "wikipedia"
                )
            )
            if need_wiki_fallback:
                floor = 0.05
                for subj in [qs] + subjects:
                    prows, ptotal = fetch_ranked(cur, subj, subj, "wikipedia", tag, 25)
                    total = max(total, ptotal)
                    w_pick, w_class = best_from(prows[:8])
                    if w_pick is not None:
                        # Accept Wikipedia match if exact (1), or if better specificity than current pick
                        if w_class == 1 or (best_pick is None) or (w_class < best_class):
                            best_pick, best_class = w_pick, w_class
                            break
                    else:
                        for r in prows[:5]:
                            if (r["body"] or r["answer_body"]) and r["rank"] >= floor:
                                if best_pick is None or best_class > 2:
                                    best_pick, best_class = r, 0
                                break
                    if best_pick is not None and best_class == 1 and best_pick["source"] == "wikipedia":
                        break
            elif best_pick is None and preferred:
                # Fallback for other preferred sources (e.g. stackoverflow)
                floor = 0.0
                for subj in [qs] + subjects:
                    prows, ptotal = fetch_ranked(cur, subj, subj, preferred, tag, 25)
                    total = max(total, ptotal)
                    p_pick, p_class = best_from(prows[:8])
                    if p_pick is not None:
                        best_pick, best_class = p_pick, p_class
                        break
                    else:
                        for r in prows[:5]:
                            if (r["body"] or r["answer_body"]) and r["rank"] >= floor:
                                best_pick, best_class = r, 0
                                break
                    if best_pick is not None:
                        break

            if best_pick is None and rows:
                best_pick = next((r for r in rows if r["body"] or r["answer_body"]), rows[0])

    if not rows or best_pick is None:
        return {"query": qs, "page": page, "page_size": page_size, "total": 0,
                "best_answer": None, "results": []}

    def render(r):
        return {
            "source": r["source"],
            "title": r["title"],
            "url": r["url"],
            "tags": r["tags"] or [],
            "score": r["score"] or 0,
            "content": content_for(r),
        }

    # --- "More results": drop the chosen doc, keep ranked order.
    best_key = (best_pick["source"], best_pick["source_id"])
    results = [r for r in rows if (r["source"], r["source_id"]) != best_key]

    # Make sure both sources appear in the top 5 when relevant.
    def ensure_mix(res):
        other = "stackoverflow" if best_pick["source"] == "wikipedia" else "wikipedia"
        if not any(r["source"] == other for r in res[:5]):
            for i, r in enumerate(res):
                if 4 <= i < 15 and r["source"] == other:
                    res.insert(2, res.pop(i))
                    break
        return res

    results = ensure_mix(results)

    # pagination over the (source-filtered) ranked remainder
    start = (page - 1) * page_size
    page_rows = results[start:start + page_size]

    return {
        "query": qs,
        "mode": mode,
        "preferred": preferred,
        "page": page,
        "page_size": page_size,
        "total": total - 1 if total else 0,
        "best_answer": render(best_pick),
        "results": [render(r) for r in page_rows],
    }


APP_DIR = os.path.dirname(os.path.abspath(__file__))


@app.get("/")
def index():
    return FileResponse(os.path.join(APP_DIR, "static", "index.html"))
