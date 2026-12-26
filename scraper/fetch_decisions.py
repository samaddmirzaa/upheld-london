"""Pass 2: download each decision page and keep only the report (<main id="main-content">).


"""
import argparse
import time
from datetime import datetime, timezone

from bs4 import BeautifulSoup

from common import PoliteSession, TooManyFailures, connect, gz


def extract(html: str):
    soup = BeautifulSoup(html, "lxml")
    main = soup.find("main", id="main-content") or soup.find("main")
    h1 = soup.find("h1")
    return (h1.get_text(" ", strip=True) if h1 else None), (str(main) if main else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    con = connect()
    todo = con.execute(
        "SELECT u.url FROM urls u LEFT JOIN pages p ON p.url = u.url "
        "WHERE p.url IS NULL OR p.status = 'error' ORDER BY u.sample_rank"
    ).fetchall()
    todo = [t[0] for t in todo][: args.limit] if args.limit else [t[0] for t in todo]
    total_done = con.execute("SELECT COUNT(*) FROM pages WHERE status='ok'").fetchone()[0]
    print(f"{len(todo)} pages to fetch ({total_done} already stored)", flush=True)

    http = PoliteSession()
    start = time.monotonic()
    for i, url in enumerate(todo, 1):
        try:
            r = http.get(url)
        except TooManyFailures as e:
            print(f"STOPPED: {e}", flush=True)
            break
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if r is None:
            row = (url, "missing", now, None, None)
        else:
            title, main_html = extract(r.text)
            row = (url, "ok" if main_html else "error", now, title, gz(main_html) if main_html else None)
        with con:
            con.execute("INSERT OR REPLACE INTO pages VALUES (?,?,?,?,?)", row)
        if i % 100 == 0:
            rate = i / (time.monotonic() - start)
            left = (len(todo) - i) / rate / 3600
            print(f"  {i}/{len(todo)}  ({rate:.2f}/s, ~{left:.1f}h left)", flush=True)

    ok, missing, err = con.execute(
        "SELECT SUM(status='ok'), SUM(status='missing'), SUM(status='error') FROM pages"
    ).fetchone()
    print(f"Stored pages: ok={ok} missing={missing} error={err}", flush=True)


if __name__ == "__main__":
    main()
