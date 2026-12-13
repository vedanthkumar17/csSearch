#!/usr/bin/env python3
"""Crawl Wikipedia CS categories via the MediaWiki API.

BFS: root category + subcategories to depth 2, then fetch plain-text
extracts for each article. Every raw HTTP response is cached as JSON in
crawl/cache/wikipedia/, making runs fully resumable.
"""
import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache", "wikipedia")
API = "https://en.wikipedia.org/w/api.php"
UA = "csecu-cs-searchbot/0.1 (student research project; contact: vedanthkumar17@example.com)"

ROOT_CATEGORIES = [
    "Category:Algorithms",
    "Category:Data structures",
    "Category:Programming languages",
    "Category:Operating systems",
    "Category:Computer networking",
    "Category:Machine learning",
    "Category:Databases",
    "Category:Cryptography",
    "Category:Software engineering",
    "Category:Computer security",
]

# Subcategories that pull in off-topic clutter (people topics, etc.)
EXCLUDE_SUBCAT = re.compile(r"(scientists|people|by country|biograph|years in|fiction|film|music|novel)", re.I)

DEPTH = 2          # subcategory depth below the root categories
CAP = 15000        # max articles
DELAY = 0.10       # polite pacing between requests (seconds)

NAMESPACE_BLACKLIST = ("Wikipedia:", "Template:", "Draft:", "File:", "Portal:", "Help:", "Category:")

FOUNDATIONAL_ARTICLES = [
    # Core Languages & Runtimes
    "Python (programming language)",
    "C (programming language)",
    "C++",
    "Java (programming language)",
    "JavaScript",
    "Rust (programming language)",
    "Go (programming language)",
    "Compiler",
    "Interpreter (computing)",
    "Just-in-time compilation",
    "Garbage collection (computer science)",

    # Systems & Computer Architecture
    "Operating system",
    "Kernel (operating system)",
    "Computer architecture",
    "Central processing unit",
    "Microarchitecture",
    "Instruction set architecture",
    "CPU cache",
    "Computer memory",
    "Virtual memory",
    "Paging (operating systems)",
    "Memory management",
    "Thread (computing)",
    "Process (computing)",
    "Context switch",
    "Interrupt",
    "Mutual exclusion",
    "Semaphore (programming)",
    "Deadlock (computer science)",
    "File system",
    "Linux",
    "Unix",

    # Networking & Distributed Systems
    "Computer network",
    "Internet protocol suite",
    "Transmission Control Protocol",
    "Internet Protocol",
    "User Datagram Protocol",
    "Domain Name System",
    "Hypertext Transfer Protocol",
    "Client–server model",
    "Distributed computing",

    # Databases & Storage
    "Database",
    "Relational database",
    "Database management system",
    "SQL",
    "ACID",
    "B-tree",
    "Database index",
    "NoSQL",

    # Algorithms & Data Structures
    "Algorithm",
    "Data structure",
    "Stack (abstract data type)",
    "Queue (abstract data type)",
    "Linked list",
    "Binary search tree",
    "Hash table",
    "Graph (abstract data type)",
    "Dijkstra's algorithm",
    "Quicksort",
    "Merge sort",
    "Binary search algorithm",
    "Dynamic programming",
    "Time complexity",
    "Big O notation",
    "NP-completeness",
    "Turing machine",

    # Software Engineering & Concepts
    "Object-oriented programming",
    "Functional programming",
    "Software engineering",
    "Polymorphism (computer science)",
    "Concurrency (computer science)",
    "Asynchronous I/O",

    # AI & Security
    "Machine learning",
    "Deep learning",
    "Artificial neural network",
    "Cryptography",
    "Public-key cryptography",
    "Computer security",
]


def sample_balanced_titles(titles_dict: dict, cap: int) -> list:
    """Sample candidate titles evenly across initial characters (A-Z, digits, symbols)
    to eliminate alphabetical truncation bias."""
    buckets = {}
    for title in titles_dict:
        initial = title[0].upper() if title and title[0].isalpha() else "#"
        buckets.setdefault(initial, []).append(title)

    for b in buckets:
        buckets[b].sort()

    selected = []
    bucket_keys = sorted(buckets.keys())
    indices = {b: 0 for b in bucket_keys}

    while len(selected) < cap:
        added = 0
        for b in bucket_keys:
            if indices[b] < len(buckets[b]):
                selected.append(buckets[b][indices[b]])
                indices[b] += 1
                added += 1
                if len(selected) >= cap:
                    break
        if added == 0:
            break
    return selected


def cache_path(url: str) -> str:
    h = hashlib.sha256(url.encode()).hexdigest()[:32]
    return os.path.join(CACHE_DIR, "raw", h + ".json")


def cached_get(client: httpx.Client, url: str, params: dict):
    full = str(client.build_request("GET", url, params=params).url)
    cpath = cache_path(full)
    if os.path.exists(cpath):
        with open(cpath) as f:
            return json.load(f)
    for attempt in range(6):
        try:
            r = client.get(url, params=params)
        except httpx.HTTPError as e:
            wait = 2 ** attempt
            print(f"  http error {e!r}; retry in {wait}s", flush=True)
            time.sleep(wait)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            wait = int(r.headers.get("retry-after", 2 ** attempt))
            print(f"  {r.status_code} from wikipedia; sleeping {wait}s", flush=True)
            time.sleep(wait)
            continue
        r.raise_for_status()
        data = r.json()
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        tmp = cpath + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, cpath)
        time.sleep(DELAY)
        return data
    print("  giving up on this request", flush=True)
    return None


def members(client: httpx.Client, category: str, cmtype: str):
    """Yield member titles of a category (cmtype: page or subcat)."""
    cmcontinue = ""
    while True:
        params = {
            "action": "query", "format": "json", "list": "categorymembers",
            "cmtitle": category, "cmtype": cmtype, "cmlimit": "500",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        data = cached_get(client, API, params)
        if not data:
            return
        for m in (data.get("query", {}).get("categorymembers") or []):
            if "title" in m:
                yield m["title"]
        cmcontinue = (data.get("continue") or {}).get("cmcontinue", "")
        if not cmcontinue:
            return


ARGS = {"cap": CAP, "max_cats": None}


def collect_categories_and_titles(client):
    titles = {}
    seen = set()
    n_subcats = 0
    n_cats_done = 0
    frontier = [(c, 0) for c in ROOT_CATEGORIES]
    while frontier:
        cat, depth = frontier.pop(0)
        skey = f"{cat}|{depth}"
        if skey in seen:
            continue
        seen.add(skey)
        if ARGS["max_cats"] and n_cats_done >= ARGS["max_cats"]:
            break
        n_cats_done += 1
        tag = cat.replace("Category:", "")
        print(f"listing {cat} (depth {depth})", flush=True)
        n_pages = 0
        for title in members(client, cat, "page"):
            if (title.startswith("List of ") or title.endswith("(disambiguation)")
                    or title.startswith(NAMESPACE_BLACKLIST)):
                continue
            titles.setdefault(title, [])
            if tag not in titles[title]:
                titles[title].append(tag)
            n_pages += 1
        if depth < DEPTH:
            for sub in members(client, cat, "subcat"):
                if n_subcats >= 4000:
                    break
                if EXCLUDE_SUBCAT.search(sub):
                    continue
                n_subcats += 1
                frontier.append((sub, depth + 1))
        print(f"  -> {n_pages} pages in {cat}; running total {len(titles)} pages, {n_subcats} subcats", flush=True)
        if ARGS["max_cats"] and n_cats_done >= ARGS["max_cats"]:
            print("slice mode: reached category limit", flush=True)
            break
        if len(titles) > ARGS["cap"] * 3:
            print("far more pages than the cap; stopping category walk", flush=True)
            break
    return titles, n_subcats


def extract_request_full(title: str, client: httpx.Client) -> str:
    params = {
        "action": "query", "format": "json", "prop": "extracts",
        "explaintext": 1, "titles": title, "redirects": 1,
    }
    return str(client.build_request("GET", API, params=params).url)


def fetch_extract(client: httpx.Client, title: str):
    return cached_get(client, API, {
        "action": "query", "format": "json", "prop": "extracts",
        "explaintext": 1, "titles": title, "redirects": 1,
    })


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", type=int, default=None, metavar="N",
                    help="small run: only N articles and a narrow category walk")
    ap.add_argument("--foundational-only", action="store_true",
                    help="only fetch and update the foundational CSE articles")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.slice:
        ARGS["cap"] = args.slice
        ARGS["max_cats"] = max(30, args.slice // 15)

    os.makedirs(os.path.join(CACHE_DIR, "raw"), exist_ok=True)
    client = httpx.Client(headers={"User-Agent": UA}, timeout=30, follow_redirects=True)

    if args.foundational_only:
        names = list(FOUNDATIONAL_ARTICLES)
        titles = {t: ["foundational computer science"] for t in names}
        print(f"foundational-only mode: fetching {len(names)} foundational CS articles", flush=True)
    else:
        titles, _ = collect_categories_and_titles(client)
        # Ensure all foundational articles are included
        for f in FOUNDATIONAL_ARTICLES:
            titles.setdefault(f, ["foundational computer science"])
        names = list(FOUNDATIONAL_ARTICLES) + [t for t in sample_balanced_titles(titles, ARGS["cap"]) if t not in set(FOUNDATIONAL_ARTICLES)]
        print(f"total unique candidate pages: {len(names)}", flush=True)

    done = 0
    failed = []
    lock = threading.Lock()

    def _work(title):
        nonlocal done
        if os.path.exists(cache_path(extract_request_full(title, client))):
            with lock:
                done += 1
            return True
        data = fetch_extract(client, title)
        ok = False
        if data is None:
            with lock:
                failed.append(title)
        else:
            ok = any(p.get("extract") for p in data.get("query", {}).get("pages", {}).values())
            if not ok:
                with lock:
                    failed.append(title)
        with lock:
            done += 1
            if done % 50 == 0 or done == len(names):
                print(f"[{done}/{len(names)}] latest: {title} ({len(failed)} without extract)", flush=True)
        return ok

    WORKERS = 4
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for _ in as_completed([ex.submit(_work, t) for t in names]):
            pass
    print(f"extracts done: {done} processed, {len(failed)} without extract", flush=True)

    # Build or update the combined metadata file consumed by db/load.py
    out = os.path.join(CACHE_DIR, "meta.json")
    meta = {"source": "wikipedia", "count": 0, "docs": {}}
    if os.path.exists(out):
        try:
            with open(out) as f:
                existing = json.load(f)
                if isinstance(existing, dict) and "docs" in existing:
                    meta = existing
        except Exception as e:
            print(f"could not load existing meta.json ({e}); starting fresh", flush=True)

    for title in names:
        cpath = cache_path(extract_request_full(title, client))
        if not os.path.exists(cpath):
            continue
        with open(cpath) as f:
            data = json.load(f)
        for _pid, page in data.get("query", {}).get("pages", {}).items():
            ext = page.get("extract", "")
            if not ext:
                continue
            article_title = page.get("title") or title
            pageid = str(page.get("pageid") or _pid)
            meta["docs"][pageid] = {
                "source_id": pageid,
                "title": article_title,
                "url": f"https://en.wikipedia.org/wiki/{article_title.replace(' ', '_')}",
                "tags": titles.get(title, ["computer science"]),
                "body": ext,
            }
    meta["count"] = len(meta["docs"])
    with open(out, "w") as f:
        json.dump(meta, f)
    print(f"wrote {out} with {meta['count']} docs", flush=True)


if __name__ == "__main__":
    main()
