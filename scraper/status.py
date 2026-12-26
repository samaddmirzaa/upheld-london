"""Show how far the download has got. Safe to run while the scraper is running.


"""
from datetime import datetime, timedelta, timezone

from common import DB_PATH, connect


def main():
    if not DB_PATH.exists():
        print(f"No database yet at {DB_PATH}. Run build_index.py first.")
        return
    con = connect()
    total = con.execute("SELECT COUNT(*) FROM urls").fetchone()[0]
    ok, missing, err = con.execute(
        "SELECT COALESCE(SUM(status='ok'),0), COALESCE(SUM(status='missing'),0), "
        "COALESCE(SUM(status='error'),0) FROM pages").fetchone()
    last = con.execute("SELECT MAX(fetched_at) FROM pages").fetchone()[0]

    print(f"Decision URLs indexed : {total:,}")
    if total:
        print(f"Pages downloaded      : {ok:,} ({ok / total:.1%})   missing: {missing}   errors: {err}")
    if last:
        last_dt = datetime.fromisoformat(last)
        ago = datetime.now(timezone.utc) - last_dt
        print(f"Last page saved       : {last_dt.astimezone():%Y-%m-%d %H:%M:%S} ({int(ago.total_seconds())}s ago)")
        since = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat(timespec="seconds")
        recent, first = con.execute(
            "SELECT COUNT(*), MIN(fetched_at) FROM pages WHERE fetched_at >= ?", (since,)).fetchone()
        span = (last_dt - datetime.fromisoformat(first)).total_seconds() if first else 0
        if ago.total_seconds() > 120 and ok < total:
            print("Status                : NOT RUNNING (nothing saved for 2+ minutes). Re-run fetch_decisions.py to resume.")
        elif recent > 20 and span > 30 and ok < total:
            rate = (recent - 1) / span
            print(f"Speed (last 10 min)   : {rate:.2f} pages/s  ->  about {(total - ok - missing) / rate / 3600:.1f} h left")
        elif ok < total:
            print("Speed (last 10 min)   : nothing saved recently - the scraper is not running")

    rows = con.execute("SELECT facet, SUM(pages_done), SUM((total + 9) / 10) FROM tag_progress GROUP BY facet").fetchall()
    if rows:
        print("Filter tags           :")
        for facet, done, need in rows:
            print(f"   {facet:<14} {done}/{need} result pages")
    n_tagged = con.execute("SELECT COUNT(DISTINCT url) FROM tags").fetchone()[0]
    print(f"Decisions with tags   : {n_tagged:,}")


if __name__ == "__main__":
    main()
