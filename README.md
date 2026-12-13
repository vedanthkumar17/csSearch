# cssearch

A search engine for Computer Science topics. It answers from Wikipedia articles and Stack Overflow questions.

**Live demo:** https://cssearch.onrender.com/

> Hosted on a free plan, so the first request after a break can take about a minute.

## Features

- Best answer card for the closest match
- Related topics (searching "stack" also suggests "Call stack")
- Source filter: all, Wikipedia or Stack Overflow
- Prefers Stack Overflow for "how to" and error queries
- Aliases such as `bfs`, `dfs`, `tcp` and `dns`
- Basic typo correction

## Tech stack

Python, FastAPI, PostgreSQL (hosted on Neon), Render

## How search works

1. **Full-text search** with PostgreSQL, weighting title above tags and body.
2. **Fallbacks** when there are few results: looser matching, typo correction, then trigram similarity on titles.
3. **Exact title lookup**, so the main article is always a candidate.
4. **Ranking** by title match, source preference and text relevance.

## A problem I solved

Searching "stack" returned "Call stack" as the top answer. The cause was that the main articles were missing from the database, and the ranking also let partial title matches win. Adding the articles and fixing the ranking took my original 20-query test set from 11/20 to 20/20.

## Data

About 36,800 documents: around 14,500 Wikipedia articles and 22,200 Stack Overflow questions with accepted answers.

## Run locally

You need Python and PostgreSQL.

```bash
git clone https://github.com/vedanthkumar17/csSearch.git
cd csSearch
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

createdb cssearch
psql -d cssearch -f db/schema.sql

export DATABASE_URL="postgresql://USER:PASSWORD@localhost:5432/cssearch"
python crawl/wikipedia.py
python crawl/stackoverflow.py
python db/load.py

uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. Crawling takes a while.

## Tests

```bash
python tests/test_cse_queries.py
```

The tests need a loaded database.

## Credits

Content comes from [Wikipedia](https://www.wikipedia.org/) (CC BY-SA 4.0) and [Stack Overflow](https://stackoverflow.com/)
