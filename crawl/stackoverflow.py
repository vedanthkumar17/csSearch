#!/usr/bin/env python3
"""Crawl Stack Overflow questions accepted+high-scored via the SE API 2.3.

One request per 100 questions using a runtime-created custom filter that
embeds question body and all answers (incl. the accepted one). Raw JSON
pages are cached in crawl/cache/stackoverflow/raw/ so runs are resumable
without burning quota. All answers ride along; db/load.py picks the
accepted one.
"""
import argparse
import json
import os
import time

import httpx
from dotenv import load_dotenv

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache", "stackoverflow")
RAW_DIR = os.path.join(CACHE_DIR, "raw")
API = "https://api.stackexchange.com/2.3"

TAGS = [
    "python", "java", "c++", "algorithm", "data-structures", "sql",
    "postgresql", "linux", "networking", "operating-system",
    "multithreading", "machine-learning",
]
CAP = 30000
PAGESIZE = 100
MIN_SCORE = 5
UA = "csecu-cs-searchbot/0.1 (student research project; contact: vedanthkumar17@example.com)"


def load_filter(client: httpx.Client) -> str:
    """Custom filter: question.body + accepted_answer_id + answers with body."""
    fpath = os.path.join(CACHE_DIR, "filter.txt")
    if os.path.exists(fpath):
        with open(fpath) as f:
            return f.read().strip()
    r = client.post(f"{API}/filter/create", params={
        "base": "withbody",
        "include": "question.accepted_answer_id;question.answers",
    })
    r.raise_for_status()
    filt = r.json()["items"][0]["filter"]
    with open(fpath, "w") as f:
        f.write(filt)
    return filt


def request_json(client: httpx.Client, path: str, params: dict, raw_name: str):
    """GET with paging-aware cache; sleeps for `backoff` when told to."""
    params = dict(params)
    cache = os.path.join(RAW_DIR, raw_name)
    if os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    for attempt in range(8):
        r = client.get(f"{API}{path}", params=params)
        if r.status_code == 400:
            data = r.json()
            if data.get("error_id") == 502:  # throttled
                wait = int(data.get("error_message", "30").split(" ")[0].strip("seconds") or 30)
                print(f"throttled ({data.get('error_name')}); sleeping {wait}s", flush=True)
                time.sleep(wait)
                continue
            print(f"400: {data.get('error_name')} {data.get('error_message')}", flush=True)
            return None
        r.raise_for_status()
        data = r.json()
        if data.get("backoff"):
            print(f"backoff {data['backoff']}s", flush=True)
            time.sleep(int(data["backoff"]))
            time.sleep(1)
        tmp = cache + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, cache)
        return data
    return None


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", type=int, default=None, metavar="N",
                    help="small run: stop after N unique questions")
    return ap.parse_args()


def main():
    cap = parse_args().slice or CAP
    load_dotenv()
    os.makedirs(RAW_DIR, exist_ok=True)
    client = httpx.Client(
        headers={"User-Agent": UA, "Accept-Encoding": "gzip"},
        timeout=60,
        base_url=API,
    )
    key = os.environ.get("STACKEXCHANGE_KEY", "").strip()
    base_params = {"site": "stackoverflow"}
    if key:
        base_params["key"] = key

    filt = load_filter(client)

    seen_ids_path = os.path.join(CACHE_DIR, "seen_ids.json")
    seen_ids = set()
    if os.path.exists(seen_ids_path):
        with open(seen_ids_path) as f:
            seen_ids = set(json.load(f))
    total = len(seen_ids)
    print(f"starting at {total} collected", flush=True)

    stopped = []
    for tag in TAGS:
        if total >= cap:
            break
        page = 1
        while total < cap:
            raw_name = f"{tag}_p{page}.json"
            data = request_json(
                client, "/questions",
                {**base_params, "tagged": tag, "pagesize": PAGESIZE, "page": page,
                 "order": "desc", "sort": "votes", "min": MIN_SCORE, "filter": filt},
                raw_name,
            )
            if data is None:
                print(f"no data for {tag} page {page}; moving on", flush=True)
                break
            items = data.get("items") or []
            if not items:
                break
            new = 0
            for q in items:
                if not q.get("accepted_answer_id"):
                    continue
                if q["score"] < MIN_SCORE:
                    continue
                qid = str(q["question_id"])
                if qid in seen_ids:
                    continue
                seen_ids.add(qid)
                total += 1
                new += 1
            qr = data.get("quota_remaining", None)
            if qr is not None and qr <= 5:
                print(f"quota almost exhausted (remaining {qr}); stopping", flush=True)
                stopped.append("quota")
            if page % 10 == 0:
                print(f"tag={tag} page={page} total={total} (+{new} this page) quota_left={qr}", flush=True)
            hmp = data.get("has_more", False)
            if not hmp or total >= cap or (qr is not None and qr <= 5):
                if not hmp:
                    print(f"tag={tag}: exhausted at page {page}", flush=True)
                break
            page += 1
        if total >= cap:
            break
        if "quota" in stopped:
            break

    with open(seen_ids_path, "w") as f:
        json.dump(sorted(seen_ids), f)

    # Build the combined metadata file consumed by db/load.py
    meta = {"source": "stackoverflow", "count": 0, "docs": {}}
    for tag in TAGS:
        page = 1
        while True:
            raw_name = f"{tag}_p{page}.json"
            cache = os.path.join(RAW_DIR, raw_name)
            if not os.path.exists(cache):
                break
            with open(cache) as f:
                data = json.load(f)
            for q in data.get("items") or []:
                qid = str(q["question_id"])
                if qid in meta["docs"]:
                    tag_list = {t for t in meta["docs"][qid]["tags"] if t in TAGS}
                    tag_list.add(tag)
                    meta["docs"][qid]["tags"] = sorted(tag_list)
                    continue
                acc_id = q.get("accepted_answer_id")
                answers = q.get("answers") or []
                acc = next((a for a in answers if a.get("answer_id") == acc_id), None)
                if not acc or not acc.get("body"):
                    continue
                body = f"{q.get('body','')}\n\n=== Accepted answer ===\n{acc['body']}"
                meta["docs"][qid] = {
                    "source_id": qid,
                    "title": q.get("title", ""),
                    "url": q.get("link") or f"https://stackoverflow.com/questions/{qid}",
                    "tags": sorted(t for t in q.get("tags", []) if t in TAGS) or [tag],
                    "score": int(q.get("score", 0)),
                    "created": q.get("creation_date"),
                    "body": body,
                }
            page += 1
    meta["count"] = len(meta["docs"])
    out = os.path.join(CACHE_DIR, "meta.json")
    with open(out, "w") as f:
        json.dump(meta, f)
    print(f"wrote {out} with {meta['count']} docs", flush=True)


if __name__ == "__main__":
    main()
