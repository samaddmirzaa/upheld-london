"""Shared helpers for the Housing Ombudsman scraper.

Politeness rules (the site is a public body recovering from an IT incident):
- one connection, at most ~1 request per second (MIN_INTERVAL)
- identify ourselves with a clear User-Agent
- back off on 429/5xx and honour Retry-After
- stop the whole run after repeated failures instead of hammering the server
"""
from __future__ import annotations

import gzip
import random
import sqlite3
import time
from pathlib import Path

import requests

BASE = "https://www.housing-ombudsman.org.uk"
AJAX = f"{BASE}/wp/wp-admin/admin-ajax.php"
USER_AGENT = "UpheldResearchBot/0.1 (non-commercial portfolio research on published decisions)"
MIN_INTERVAL = 1.0          # seconds between requests
MAX_RETRIES = 5
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
DB_PATH = DATA_DIR / "ombudsman.sqlite"


class TooManyFailures(RuntimeError):
    pass


class PoliteSession:
    def __init__(self, min_interval: float = MIN_INTERVAL):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": USER_AGENT})
        self.min_interval = min_interval
        self._last = 0.0
        self.consecutive_failures = 0

    def _wait(self):
        gap = time.monotonic() - self._last
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap + random.uniform(0, 0.25))
        self._last = time.monotonic()

    def request(self, method: str, url: str, **kw) -> requests.Response | None:
        """Return the response, or None for a permanent miss (404/410)."""
        delay = 5.0
        for attempt in range(1, MAX_RETRIES + 1):
            self._wait()
            r = None
            try:
                r = self.s.request(method, url, timeout=60, **kw)
            except requests.RequestException as e:
                status, err = None, str(e)
            else:
                status, err = r.status_code, ""
                if status == 200:
                    self.consecutive_failures = 0
                    return r
                if status in (404, 410):
                    self.consecutive_failures = 0
                    return None
            retry_after = 0.0
            if status in (429, 503) and r is not None:
                try:
                    retry_after = float(r.headers.get("Retry-After", 0))
                except ValueError:
                    retry_after = 0.0
            sleep_for = max(delay, retry_after)
            print(f"  ! {status or err[:60]} on {url} (attempt {attempt}); sleeping {sleep_for:.0f}s", flush=True)
            time.sleep(sleep_for)
            delay = min(delay * 2, 300)
        self.consecutive_failures += 1
        if self.consecutive_failures >= 10:
            raise TooManyFailures("10 URLs in a row failed - stopping to avoid stressing the site")
        return None

    def get(self, url: str, **kw):
        return self.request("GET", url, **kw)

    def post(self, url: str, **kw):
        return self.request("POST", url, **kw)


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=60)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS urls (
            url TEXT PRIMARY KEY,
            case_id TEXT,
            lastmod TEXT,
            sample_rank INTEGER          -- shuffled order: first N rows are a random sample
        );
        CREATE TABLE IF NOT EXISTS pages (
            url TEXT PRIMARY KEY,
            status TEXT,                 -- ok | missing | error
            fetched_at TEXT,
            title TEXT,
            main_html_gz BLOB            -- gzipped <main id="main-content"> HTML
        );
        CREATE TABLE IF NOT EXISTS tags (
            url TEXT,
            facet TEXT,                  -- outcome | category | order | landlord_type | tenure
            value TEXT,
            PRIMARY KEY (url, facet, value)
        );
        CREATE TABLE IF NOT EXISTS tag_progress (
            facet TEXT, value TEXT, total INTEGER, pages_done INTEGER,
            PRIMARY KEY (facet, value)
        );
        """
    )
    return con


def gz(text: str) -> bytes:
    return gzip.compress(text.encode("utf-8"), compresslevel=6)


def ungz(blob: bytes) -> str:
    return gzip.decompress(blob).decode("utf-8")
