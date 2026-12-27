# Downloading the decisions

Three steps, run once from the project folder. Each one saves to `data/raw/ombudsman.sqlite` as it goes. If it stops, run the same
command again: what is already saved is skipped.

| Step | Command | What it saves |
|---|---|---|
| 1 | `python scraper/build_index.py` | The address of every published decision, from the site's sitemaps |
| 2 | `python scraper/fetch_decisions.py` | The report on each page, compressed |
| 3 | `python scraper/fetch_labels.py` | The outcome labels from the site's own search filters |

`common.py` holds the shared code: about one request a second, longer waits after an error, and a stop after ten failures.

The scraper follows the site's `robots.txt`, uses one connection and says who it is. The text of the reports is not published here.
