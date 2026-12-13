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
    "difference between", "differences between", "vs", "versus",
    "comparison", "compare", "meaning of", "history of", "overview",
)
SO_HINTS = (
    "how to", "how do", "how can", "how does", "why does", "why do",
    "why is", "in python", "in java", "in c++", "in sql",
    "error", "exception", "traceback", "fix", "debug", "install",
    "convert", "reverse", "sort a", "sort an", "sort the", "sort by",
    "parse", "split a", "split string", "command",
    "best way", "faster", "performance",
)
CODEISH = re.compile(r"[(){}\[\];=<>]|import |def |return |::|->|&&|\|\|")

WIKI_HINT_PATTERNS = [re.compile(rf"(?<!\w){re.escape(h)}(?!\w)") for h in WIKI_HINTS]
SO_HINT_PATTERNS = [re.compile(rf"(?<!\w){re.escape(h)}(?!\w)") for h in SO_HINTS]

ALIAS_MAP: dict[str, str] = {
    "dijkstra": "Dijkstra's algorithm",
    "dijkstra algorithm": "Dijkstra's algorithm",
    "dijkstras algorithm": "Dijkstra's algorithm",
    "tcp": "Transmission Control Protocol",
    "bfs": "Breadth-first search",
    "dfs": "Depth-first search",
    "bst": "Binary search tree",
    "os": "Operating system",
    "oop": "Object-oriented programming",
    "dns": "Domain Name System",
    "udp": "User Datagram Protocol",
    "cpu": "Central processing unit",
    "dp": "Dynamic programming",
    "big o": "Big O notation",
    "aes": "Advanced Encryption Standard",
    "hash map": "Hash table",
    "hashmap": "Hash table",
}


def rank_expr(alias="d"):
    return rank_sql()


def classify(q: str) -> str | None:
    """Return preferred source for best_answer, or None for neutral queries."""
    ql = re.sub(r"\s+", " ", q.strip().lower())
    if CODEISH.search(ql):
        return "stackoverflow"
    if any(p.search(ql) for p in SO_HINT_PATTERNS):
        return "stackoverflow"
    if any(p.search(ql) for p in WIKI_HINT_PATTERNS):
        return "wikipedia"
    # Neither code-like nor an explicit question: treat as a concept lookup
    # (encyclopaedic answer), with graceful fallback in /search.
    return "wikipedia"


# --- normalization, alias expansion & title-match preference ----------------

def normalize_query(s: str) -> str:
    """Normalize case, hyphens/dashes/underscores, and trailing punctuation."""
    t = re.sub(r"[\?!,.]+$", "", (s or "").strip().lower())
    t = re.sub(r"[-–—_]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def normalize_title(s: str) -> str:
    """Normalize a document title, stripping any trailing bracketed suffix."""
    base = re.sub(r"\s*\([^()]*\)\s*$", "", (s or "").strip())
    return normalize_query(base)


def expand_aliases(keys: list[str]) -> list[str]:
    """Return canonical alias targets for any matching normalized query keys."""
    targets: list[str] = []
    for k in keys:
        target = ALIAS_MAP.get(normalize_query(k))
        if target and target not in targets:
            targets.append(target)
    return targets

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


TITLE_STOPWORDS = frozenset({
    "a", "an", "the", "in", "on", "of", "to", "for", "with", "by", "from",
    "is", "are", "how", "do", "does", "what", "why", "if", "and", "or",
})

HOWTO_NOISE = frozenset({
    "how", "to", "do", "does", "did", "i", "can", "could", "should", "would",
    "the", "a", "an", "in", "on", "of", "for", "with", "by", "from", "if",
    "is", "are", "was", "were", "resolve", "fix", "solve", "error", "issue",
    "problem", "using", "use", "get", "make",
})


def title_match_class(title: str, key: str) -> int:
    """1 = normalized exact match (ignoring case, hyphens, and trailing
    bracketed suffixes), 2 = starts with, 3 = contains all content tokens,
    0 = no title match."""
    raw_nt = normalize_query(title)
    nt = normalize_title(title)
    nk = normalize_query(key)
    if not nk or not nt:
        return 0
    if raw_nt == nk or nt == nk:
        return 1
    if (nt.startswith(nk + " ") or nt.startswith(nk + ":")
            or nt.startswith(nk + ",") or re.match(rf"^{re.escape(nk)}\b", nt)):
        return 2
    toks = nk.split()
    content_toks = [t for t in toks if t not in TITLE_STOPWORDS] or toks
    if content_toks and all(re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", nt) for tok in content_toks):
        return 3
    return 0


def best_title_class(title: str, keys: list[str]) -> int:
    """Return the strongest title_match_class across candidate keys (1 best, 0 none)."""
    best_c = 0
    for key in keys:
        c = title_match_class(title, key)
        if c == 1:
            return 1
        if c and (best_c == 0 or c < best_c):
            best_c = c
    return best_c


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


def fetch_exact_wiki_titles(cur, norm_keys: list[str], rank_q: str, tag=None):
    """Separate query for Wikipedia articles whose normalized title (ignoring
    case, hyphens, and trailing bracketed suffixes) exactly matches a key."""
    clean_keys = [k for k in dict.fromkeys(norm_keys) if k]
    if not clean_keys:
        return []
    params: dict = {"keys": clean_keys, "rank_q": rank_q}
    tag_cond = ""
    if tag:
        tag_cond = " AND %(tag)s = ANY(d.tags)"
        params["tag"] = tag.lower()
    sql = f"""
SELECT {BASE_COLS}
       {rank_sql()} AS rank
FROM documents d, websearch_to_tsquery('english', %(rank_q)s) q
WHERE d.source = 'wikipedia'
  AND trim(regexp_replace(
          regexp_replace(lower(d.title), '\\s*\\([^()]*\\)\\s*$', ''),
          '[-–—_]+', ' ', 'g'
      )) = ANY(%(keys)s){tag_cond}
ORDER BY rank DESC
"""
    cur.execute(sql, params)
    return cur.fetchall()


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
        preferred = classify(qs)
        subjects = core_subjects(qs)
        alias_targets = expand_aliases([qs] + subjects)

        candidate_keys: list[str] = []
        for k in alias_targets + subjects:
            if k and k not in candidate_keys:
                candidate_keys.append(k)
        for s in subjects:
            if len(s) > 3 and not s.endswith("s"):
                plural = s + "s"
                if plural not in candidate_keys:
                    candidate_keys.append(plural)
        if qs.lower() not in candidate_keys:
            candidate_keys.append(qs.lower())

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
                rows = rows[:page_size * page]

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

        # For "how to" / error queries, strict AND on filler words like "resolve"
        # or "error" can leave almost no SO hits while matching huge Wikipedia
        # articles at near-zero rank. Relax to core technical terms in SO.
        if preferred == "stackoverflow" and source in (None, "stackoverflow"):
            so_good = [
                r for r in rows
                if r["source"] == "stackoverflow" and float(r.get("rank") or 0) >= 0.001
            ]
            if len(so_good) < 5:
                core_toks = [
                    t for t in re.findall(r"[a-z0-9_+.#]+", qs.lower())
                    if t not in HOWTO_NOISE
                ]
                if core_toks:
                    core_q = " ".join(core_toks)
                    by_key = {(r["source"], r["source_id"]): r for r in rows}
                    if core_q != qs.lower():
                        crows, ctotal = fetch_ranked(cur, core_q, core_q, "stackoverflow", tag, n=25)
                        for r in crows:
                            k = (r["source"], r["source_id"])
                            if k not in by_key or float(r.get("rank") or 0) > float(by_key[k].get("rank") or 0):
                                by_key[k] = r
                        total = max(total, ctotal)
                    so_good = [
                        r for r in by_key.values()
                        if r["source"] == "stackoverflow" and float(r.get("rank") or 0) >= 0.001
                    ]
                    if len(so_good) < 5 and len(core_toks) > 1:
                        or_q = " or ".join(core_toks)
                        orows, ototal = fetch_ranked(cur, or_q, or_q, "stackoverflow", tag, n=60)
                        for r in orows:
                            k = (r["source"], r["source_id"])
                            if k not in by_key:
                                by_key[k] = r
                        total = max(total, ototal)
                    rows = list(by_key.values())

        # Alias full-text expansion so alias targets also bring relevant results
        if alias_targets and preferred == "wikipedia":
            for target in alias_targets:
                arows, atotal = fetch_ranked(cur, target, target, source, tag, n=25)
                if arows:
                    seen = {(r["source"], r["source_id"]) for r in rows}
                    rows = rows + [r for r in arows if (r["source"], r["source_id"]) not in seen]
                    total = max(total, atotal)

        # Always look up exact Wikipedia title matches separately so they are
        # candidates even if their body/full-text rank is low.
        if source in (None, "wikipedia"):
            exact_keys = [normalize_query(k) for k in [qs] + subjects + alias_targets]
            rank_q = " or ".join(dict.fromkeys([qs] + alias_targets))
            exact_rows = fetch_exact_wiki_titles(cur, exact_keys, rank_q, tag)
            if exact_rows:
                by_key = {(r["source"], r["source_id"]): r for r in rows}
                for er in exact_rows:
                    k = (er["source"], er["source_id"])
                    if k not in by_key or float(er.get("rank") or 0) > float(by_key[k].get("rank") or 0):
                        by_key[k] = er
                rows = list(by_key.values())
                total = max(total, len(rows))

        # de-dup rows
        uniq = []
        seen = set()
        for r in rows:
            k = (r["source"], r["source_id"])
            if k not in seen:
                seen.add(k)
                uniq.append(r)
        rows = uniq

        # Re-rank candidates:
        # - For topic/conceptual queries (preferred == "wikipedia"):
        #   normalized exact title match > title starts-with > title contains > body rank.
        #   Exact Wikipedia title matches beat Stack Overflow prefix matches.
        # - For "how to" / error / code queries (preferred == "stackoverflow"):
        #   keep Stack Overflow preferred, then title match class, then body rank.
        def sort_key(r: dict):
            c = best_title_class(r["title"], candidate_keys)
            tier = c if c > 0 else 4
            pref = 1 if (preferred and r["source"] == preferred) else 0
            is_bracketed = (
                1 if (r["source"] == "wikipedia" and re.search(r"\([^()]*\)\s*$", r["title"])) else 0
            )
            text_rank = float(r.get("rank") or r.get("sim") or 0)
            if preferred == "stackoverflow" and not source:
                return (-pref, tier, -text_rank, len(r["title"]))
            return (tier, -pref, is_bracketed, -text_rank, len(r["title"]))

        rows.sort(key=sort_key)

        best_pick = next((r for r in rows if r["body"] or r["answer_body"]), None)

        # Fallback if a preferred-source match wasn't found in the main pool
        if best_pick is None and not source and preferred:
            for subj in [qs] + alias_targets + subjects:
                prows, ptotal = fetch_ranked(cur, subj, subj, preferred, tag, 25)
                total = max(total, ptotal)
                prows.sort(key=sort_key)
                cand = next((r for r in prows if r["body"] or r["answer_body"]), None)
                if cand is not None:
                    best_pick = cand
                    break

    if not rows or best_pick is None:
        return {"query": qs, "page": page, "page_size": page_size, "total": 0,
                "best_answer": None, "related": [], "results": []}

    def render(r):
        return {
            "source": r["source"],
            "title": r["title"],
            "url": r["url"],
            "tags": r["tags"] or [],
            "score": r["score"] or 0,
            "content": content_for(r),
        }

    # --- "More results": drop only the chosen best_answer doc, keep ranked order.
    best_key = (best_pick["source"], best_pick["source_id"])
    results = [r for r in rows if (r["source"], r["source_id"]) != best_key]

    # Collect title-matching variants (e.g. "Call stack", "Doubly linked list",
    # "Double-ended queue") for the "Related" section without removing them
    # from results.
    related_rows = [
        r for r in results
        if r["source"] == "wikipedia" and best_title_class(r["title"], candidate_keys) > 0
    ][:6]

    # Make sure both sources appear in the top 5 for conceptual queries;
    # for "how to" / error queries, only surface Wikipedia if it has a strong
    # title match rather than forcing low-rank noise into top results.
    def ensure_mix(res):
        other = "stackoverflow" if best_pick["source"] == "wikipedia" else "wikipedia"
        if not any(r["source"] == other for r in res[:5]):
            for i, r in enumerate(res):
                if 4 <= i < 15 and r["source"] == other:
                    if preferred == "stackoverflow" and (
                        best_title_class(r["title"], candidate_keys) == 0
                        or float(r.get("rank") or 0) < 0.01
                    ):
                        continue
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
        "related": [
            {
                "source": r["source"],
                "title": r["title"],
                "url": r["url"],
                "score": r["score"] or 0,
            }
            for r in related_rows
        ],
        "results": [render(r) for r in page_rows],
    }


APP_DIR = os.path.dirname(os.path.abspath(__file__))


@app.get("/")
def index():
    return FileResponse(os.path.join(APP_DIR, "static", "index.html"))
