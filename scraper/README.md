# scraper/ – download the Housing Ombudsman decisions

Put this folder inside your project (`upheld/scraper/`). Data is written to
`upheld/data/raw/ombudsman.sqlite`, which `.gitignore` keeps out of GitHub.

## Run (in Anaconda Prompt, from the project folder, with the env active)

```
conda activate upheld
cd path\to\upheld
python scraper\build_index.py        # ~30 s: lists all 18,334 decision URLs from the sitemaps
python scraper\fetch_decisions.py    # ~6 h: downloads every report (resumable)
python scraper\fetch_labels.py       # ~1.5 h: outcome / category / order tags (run AFTER the above)
```

Check progress any time, in a second Anaconda Prompt window:

```
python scraper\status.py
```

## If it stops

Laptop slept, Wi-Fi dropped, you pressed Ctrl+C: just run the same command again. Pages
already saved are skipped. For the overnight run, keep the laptop plugged in and set
Windows sleep to "Never" (Settings → System → Power) until it finishes.

## Files

| File | Job |
|---|---|
| `common.py` | Shared polite HTTP client (≈1 request/s, back-off, stop after 10 failures) and the SQLite schema |
| `build_index.py` | Pass 1: sitemaps → `urls` table (shuffled order, seed 42) |
| `fetch_decisions.py` | Pass 2: each page → `pages` table (report HTML, gzipped) |
| `fetch_labels.py` | Pass 3: the archive's filter search → `tags` table |
| `status.py` | Progress report |

## Rules we follow

robots.txt allows these pages and the search endpoint; one connection at a time; clear
User-Agent; the login-only JSON API is not used. The report text has no stated reuse
licence, so the database stays private: publish code, derived labels and models only.
