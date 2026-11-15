#!/usr/bin/env python3
"""Load crawled docs from the caches into Postgres.

Wikipedia (crawl/cache/wikipedia/meta.json): intro is the first ~1200 chars
of the plain-text extract; body is the full extract.

Stack Overflow (crawl/cache/stackoverflow/raw/{tag}_pN.json): question and
accepted answer bodies are converted from HTML to markdown-ish text —
code kept as fenced ``` blocks (language-aware when possible), inline code
as backticks. body = question + answer for full-text search.

Upsert on (source, source_id). Safe to re-run; just re-run when the crawls
finish to pick up new docs.
"""
import argparse
import glob
import html
import itertools
import json
import os
import re
import sys
from datetime import datetime, timezone

from bs4 import BeautifulSoup
from dotenv import load_dotenv
import psycopg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO_RAW_DIR = os.path.join(ROOT, "crawl", "cache", "stackoverflow", "raw")
WIKI_META = os.path.join(ROOT, "crawl", "cache", "wikipedia", "meta.json")

BLOCK_TAGS = ["p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
              "pre", "blockquote", "table", "ul", "ol"]

SQL_UPSERT = """
INSERT INTO documents (source, source_id, title, body, question_body,
                       answer_body, intro, url, tags, score, created_at)
VALUES (%(source)s, %(source_id)s, %(title)s, %(body)s, %(question_body)s,
        %(answer_body)s, %(intro)s, %(url)s, %(tags)s, %(score)s, %(created_at)s)
ON CONFLICT (source, source_id) DO UPDATE SET
    title = EXCLUDED.title,
    body = EXCLUDED.body,
    question_body = EXCLUDED.question_body,
    answer_body = EXCLUDED.answer_body,
    intro = EXCLUDED.intro,
    url = EXCLUDED.url,
    tags = EXCLUDED.tags,
    score = EXCLUDED.score,
    created_at = EXCLUDED.created_at
"""


def clean_title(s: str) -> str:
    s = html.unescape(s or "")
    if "&" in s:
        s = html.unescape(s)
    return s.replace("\u00a0", " ").strip()


def nbsp_clean(t: str) -> str:
    return t.replace("\u00a0", " ")


def html_to_markdown(html: str) -> str:
    """HTML -> text, preserving code as fenced blocks & inline backticks."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for el in soup(["script", "style"]):
        el.decompose()

    # fenced code blocks (lang from code class, e.g. class="lang-python")
    for pre in soup.find_all("pre"):
        code = pre.find("code")
        text = nbsp_clean(code.get_text() if code else pre.get_text()).strip("\n")
        lang = ""
        if code and code.get("class"):
            for c in code["class"]:
                m = re.match(r"lang(?:uage)?-(.+)", c)
                if m:
                    lang = m.group(1)
                    break
        prefix = f"```{lang}\n\n" if lang else "```\n\n"
        pre.replace_with(f"{prefix}{text}\n\n```")

    # inline code -> backticks
    for code in soup.find_all("code"):
        t = nbsp_clean(code.get_text()).strip()
        code.replace_with(f"`{t}`")

    for el in soup.find_all(["br"]):
        el.replace_with("\n")
    for tag in BLOCK_TAGS:
        for el in soup.find_all(tag):
            el.insert_before("\n\n")
            el.insert_after("\n\n")

    text = soup.get_text()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n+\n{2,}", "\n\n", text)
    return text.strip()


def clean_extract(text: str) -> str:
    text = re.sub(r"[ \t\u00a0]+", " ", text or "")
    text = re.sub(r"\n[ \t]+", "\n", text)
    return text.strip()


def clamp(s: str, n: int) -> str:
    s = s or ""
    if len(s) <= n:
        return s
    cut = s[:n]
    last_break = max(cut.rfind("\n"), cut.rfind(". "))
    if last_break > n // 2:
        return cut[: last_break + 1]
    return cut.rsplit(" ", 1)[0] + "…"


def now_utc():
    return datetime.now(timezone.utc)


def wikipedia_docs():
    if not os.path.exists(WIKI_META):
        print("wikipedia meta.json missing; skipping", flush=True)
        return
    with open(WIKI_META) as f:
        meta = json.load(f)
    for d in meta.get("docs", {}).values():
        body = clean_extract(d.get("body", ""))
        if not body:
            continue
        title = clean_title(d.get("title", ""))
        body = html.unescape(body)
        yield {
            "source": "wikipedia",
            "source_id": d["source_id"],
            "title": title,
            "body": body,
            "question_body": "",
            "answer_body": "",
            "intro": clamp(body, 1200),
            "url": d.get("url", ""),
            "tags": [html.unescape(t).lower() for t in d.get("tags", [])][:20],
            "score": 0,
            "created_at": now_utc(),
        }


def stackoverflow_docs():
    """Read raw page caches directly: question + accepted answer separately."""
    if not os.path.isdir(SO_RAW_DIR):
        print("stackoverflow raw cache missing; skipping", flush=True)
        return
    seen = set()
    for path in sorted(glob.glob(os.path.join(SO_RAW_DIR, "*_p*.json"))):
        try:
            with open(path) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        for q in data.get("items") or []:
            qid = str(q.get("question_id") or "")
            if not qid or qid in seen:
                continue
            seen.add(qid)
            acc_id = q.get("accepted_answer_id")
            if not acc_id or int(q.get("score", 0)) < 5:
                continue
            q_html = q.get("body", "")
            a_html = ""
            for a in q.get("answers") or []:
                if a.get("answer_id") == acc_id:
                    a_html = a.get("body", "")
                    break
            if not q_html or not a_html:
                continue
            q_md = html_to_markdown(q_html)
            a_md = html_to_markdown(a_html)
            created = q.get("creation_date")
            created_at = (datetime.fromtimestamp(int(created), tz=timezone.utc)
                          if created else now_utc())
            title = clean_title(q.get("title", ""))
            yield {
                "source": "stackoverflow",
                "source_id": qid,
                "title": title,
                "body": f"{q_md}\n\nACCEPTED ANSWER\n\n{a_md}",
                "question_body": clamp(q_md, 8000),
                "answer_body": clamp(a_md, 12000),
                "intro": "",
                "url": q.get("link") or f"https://stackoverflow.com/questions/{qid}",
                "tags": [html.unescape(t).lower() for t in q.get("tags", [])][:20],
                "score": int(q.get("score", 0)),
                "created_at": created_at,
            }


def insert_all(conn, docs_iter, label):
    total = upsert_ids = 0
    with conn.cursor() as cur:
        it = iter(docs_iter)
        while True:
            batch = list(itertools.islice(it, 500))
            if not batch:
                break
            for doc in batch:
                doc["body"] = (doc["body"] or "")[:1_000_000]
                doc["title"] = (doc["title"] or "")[:500]
            cur.executemany(SQL_UPSERT, batch)
            conn.commit()
            total += len(batch)
            print(f"{label}: upserted {total}", flush=True)
    return total, upsert_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["wikipedia", "stackoverflow"],
                    default=None, help="load only this source")
    args = ap.parse_args()

    load_dotenv()
    url = os.environ["DATABASE_URL"]
    with psycopg.connect(url) as conn:
        # make sure new columns exist even if schema.sql changes are pending
        for col in ("question_body", "answer_body", "intro"):
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM information_schema.columns "
                    "WHERE table_name='documents' AND column_name=%s", (col,))
                if not cur.fetchone():
                    cur.execute(f"ALTER TABLE documents ADD COLUMN {col} TEXT NOT NULL DEFAULT ''")
                    conn.commit()

        if args.source in (None, "wikipedia"):
            insert_all(conn, wikipedia_docs(), "wikipedia")
        if args.source in (None, "stackoverflow"):
            insert_all(conn, stackoverflow_docs(), "stackoverflow")

    with psycopg.connect(url) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT source, count(*) FROM documents GROUP BY source")
            for src, cnt in cur.fetchall():
                print(f"documents[{src}] = {cnt}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"load failed: {e}", file=sys.stderr)
        raise
