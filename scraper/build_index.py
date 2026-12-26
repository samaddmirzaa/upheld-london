"""Pass 1: list every published decision URL from the site's public XML sitemaps.

"""
import random
import re

from common import BASE, PoliteSession, connect

CASE_ID = re.compile(r"-(\d{9})(?:-\d+)?/?$")


def main():
    http = PoliteSession()
    index = http.get(f"{BASE}/sitemap_index.xml").text
    sitemaps = [u for u in re.findall(r"<loc>(.*?)</loc>", index) if "/decisions-sitemap" in u]
    print(f"{len(sitemaps)} decision sitemaps")

    urls = {}
    for sm in sitemaps:
        xml = http.get(sm).text
        for loc, lastmod in re.findall(r"<url>\s*<loc>(.*?)</loc>(?:\s*<lastmod>(.*?)</lastmod>)?", xml):
            if loc.rstrip("/").endswith("/decisions"):
                continue  # the archive page itself
            urls[loc] = lastmod
        print(f"  {sm.rsplit('/', 1)[-1]}: running total {len(urls)}")

    order = sorted(urls)
    random.Random(42).shuffle(order)  # fixed seed -> reproducible random sample order

    con = connect()
    with con:
        for rank, url in enumerate(order):
            m = CASE_ID.search(url)
            con.execute(
                "INSERT INTO urls(url, case_id, lastmod, sample_rank) VALUES (?,?,?,?) "
                "ON CONFLICT(url) DO UPDATE SET lastmod=excluded.lastmod",
                (url, m.group(1) if m else None, urls[url], rank),
            )
    n, no_id = con.execute("SELECT COUNT(*), SUM(case_id IS NULL) FROM urls").fetchone()
    print(f"Indexed {n} decision URLs ({no_id} without a case ID in the URL)")


if __name__ == "__main__":
    main()
