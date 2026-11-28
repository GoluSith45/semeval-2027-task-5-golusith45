# -*- coding: utf-8 -*-
"""Novelty check, take 2.

Pull every OpenAlex work whose title/abstract mentions compositionality or multiword
expressions, then filter locally for the mechanisms we use (shrinkage, empirical Bayes,
partial pooling, item/target means, hierarchical priors, anchoring, calibration).
The point is a *documented* sweep, not a proof: we report how many works were screened
and which ones come closest.
"""
import io, json, os, re, time
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIL = "3180608958@qq.com"
BASE = "https://api.openalex.org/works"

SCOPES = {
    "compositionality": "title_and_abstract.search:compositionality",
    "multiword": 'title_and_abstract.search:"multiword expression"',
    "idiomaticity": "title_and_abstract.search:idiomaticity",
}

MECH = re.compile(
    r"shrink|empirical[- ]bayes|partial[- ]pool|hierarchical model|multi-?level model|"
    r"item mean|target mean|group mean|grand mean|prior|anchoring|calibrat|"
    r"variance decompos|intraclass|reliabilit", re.I)


def sweep(scope_filter, cap=1200):
    works, cursor = [], "*"
    while len(works) < cap:
        r = requests.get(BASE, params={
            "filter": scope_filter, "per-page": 200, "cursor": cursor,
            "select": "id,title,publication_year,primary_location,doi", "mailto": MAIL},
            timeout=60)
        d = r.json()
        batch = d.get("results", [])
        if not batch:
            break
        works.extend(batch)
        cursor = d.get("meta", {}).get("next_cursor")
        if not cursor:
            break
        time.sleep(0.2)
    return works


report = {}
for name, flt in SCOPES.items():
    ws = sweep(flt)
    hits = []
    for w in ws:
        title = (w.get("title") or "")
        if MECH.search(title):
            src = ((w.get("primary_location") or {}).get("source") or {})
            hits.append({"title": title[:160], "year": w.get("publication_year"),
                         "venue": (src.get("display_name") or "")[:60], "doi": w.get("doi")})
    report[name] = {"screened": len(ws), "mechanism_hits": hits}
    print("=== %s: 扫过 %d 篇，题名含机制词 %d 篇" % (name, len(ws), len(hits)))
    for h in sorted(hits, key=lambda x: -(x["year"] or 0))[:18]:
        print("   %s | %-100s | %s" % (h["year"], h["title"], h["venue"]))

io.open(os.path.join(ROOT, "results/diag/novelty_openalex.json"), "w", encoding="utf-8").write(
    json.dumps(report, ensure_ascii=False, indent=1))
print("\nwrote results/diag/novelty_openalex.json")
