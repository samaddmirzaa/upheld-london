"""Pass 3: decision-level tags from the site's own search filters.

The archive's filter form posts to admin-ajax.php (action=search_decisions), which
robots.txt explicitly allows. Paging through each filter value tells us which
decisions carry which outcome / category / order / landlord-type / tenure tag.

These tags are per DECISION, not per issue (e.g. a case with one severe finding and
two lesser ones is usually tagged 'maladministration' or 'partial'), so they are
used as weak labels and as a cross-check for the text parser.

"""
import argparse
import json
import math
import re

from common import AJAX, PoliteSession, TooManyFailures, connect

FACETS = {
    "outcome": ("decision-outcome", ["maladministration", "mediation", "no-maladministration", "osj",
                                     "partial-maladministration", "reasonable-redress",
                                     "severe-maladministration", "unknown"]),
    "category": ("decision-category", ["asb-abuse-nuisance", "estate-management", "financial",
                                       "health-and-safety-inc-building-safety",
                                       "information-and-data-management", "managing-relations",
                                       "moving-buying-selling-home", "occupancy-rights", "planned-works",
                                       "responsive-repairs-activity", "retired"]),
    "order": ("decision-order", ["apology", "case-review", "compensation", "other", "policy-review",
                                 "process-change", "repairs", "staff-training",
                                 "take-specific-action-non-repair"]),
    "landlord_type": ("decision-type", ["abbeyfield", "almshouse", "co-operative", "deregistered-from-rsh",
                                        "for-profit", "housing-association", "local-authority-almo-or-tmo",
                                        "voluntary"]),
    "tenure": ("decision-tenure", ["applicant", "assured", "assured-shorthold-tenancy", "assured-tenancy",
                                   "co-operative", "flexible-tenancy", "freeholder", "introductory-tenancy",
                                   "leaseholder", "licence", "other", "secure", "secure-tenancy",
                                   "shared-ownership"]),
}
LINK = re.compile(r"""href=['"](https://www\.housing-ombudsman\.org\.uk/decisions/[^'"]+)['"]""")


def search(http, field, value, page):
    r = http.post(AJAX, data={"action": "search_decisions", "form": f"{field}={value}", "page": page})
    if r is None:
        return None, []
    j = json.loads(r.text)
    links = list(dict.fromkeys(LINK.findall(j.get("results") or "")))
    return int(j.get("total_results") or 0), links


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facets", nargs="+", default=["outcome", "category", "order"])
    args = ap.parse_args()

    con = connect()
    http = PoliteSession()
    for facet in args.facets:
        field, values = FACETS[facet]
        for value in values:
            row = con.execute("SELECT total, pages_done FROM tag_progress WHERE facet=? AND value=?",
                              (facet, value)).fetchone()
            total, done = (row if row else (None, 0))
            if total is not None and done >= max(1, math.ceil(total / 10)):
                continue
            page = done + 1
            while True:
                try:
                    total, links = search(http, field, value, page)
                except TooManyFailures as e:
                    print(f"STOPPED: {e}", flush=True)
                    return
                if total is None:
                    print(f"  ! giving up on {facet}={value} page {page} for now", flush=True)
                    break
                with con:
                    con.executemany("INSERT OR IGNORE INTO tags VALUES (?,?,?)",
                                    [(u, facet, value) for u in links])
                    con.execute("INSERT OR REPLACE INTO tag_progress VALUES (?,?,?,?)",
                                (facet, value, total, page))
                pages = max(1, math.ceil(total / 10))
                if page % 100 == 0 or page == pages:
                    print(f"  {facet}={value}: page {page}/{pages}", flush=True)
                if page >= pages or not links:
                    break
                page += 1

    for facet, n_urls, n_tags in con.execute(
        "SELECT facet, COUNT(DISTINCT url), COUNT(*) FROM tags GROUP BY facet"
    ):
        print(f"{facet}: {n_tags} tags across {n_urls} decisions")


if __name__ == "__main__":
    main()
