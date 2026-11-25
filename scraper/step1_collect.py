"""
STEP 1: download candidate images and record where each one came from.

Output:
  data/raw/<source>/<query_slug>/000001.jpg ...
  data/manifest.csv  (image URL, source page URL, page title, licence, query, date)

Safe to re-run: a (source, query) pair that already has images is skipped.

Usage:
  python step1_collect.py --pilot          # plan step 2: 1 query, 1 suffix, 1 source, 20 images
  python step1_collect.py                  # full run
  python step1_collect.py --stage 5 --max 60   # top up one short stage
"""
import argparse
import csv
import datetime as dt
import hashlib
import html
import io
import json
import re
import threading
import time
from pathlib import Path

import requests
from PIL import Image
from icrawler import ImageDownloader
from icrawler.builtin import BaiduImageCrawler, BingImageCrawler, GoogleImageCrawler
from icrawler.builtin.baidu import BaiduParser
from icrawler.builtin.bing import BingFeeder, BingParser
from urllib.parse import quote_plus
from bs4 import BeautifulSoup

import config as C

# Windows terminals can choke on the Chinese/Japanese/Korean queries; never crash on printing
try:
    import sys
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

FIELDS = ["image_id", "path", "source", "query", "hint_stage", "image_url", "page_url",
          "page_title", "license", "license_url", "creator", "collected_date"]
TODAY = dt.date.today().isoformat()
_lock = threading.Lock()
_rows = []


def slug(text):
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (s[:60] or "q") + "_" + hashlib.md5(text.encode()).hexdigest()[:6]


# icrawler's default headers (Chinese Accept-Language, 2021 Chrome) make Bing return
# unrelated Chinese news. Look like a normal English browser in Singapore instead.
EN_HEADERS = {
    "Accept-Language": "en-SG,en;q=0.9",
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36"),
}
RELEVANT_WORDS = ("norwood", "hair", "bald", "scalp", "receding", "crown", "thinning",
                  "transplant", "alopecia", "vertex", "hamilton", "脱发", "秃", "薄毛", "탈모")


class BingEnFeeder(BingFeeder):
    """Same as icrawler's, but URL-encodes the query and pins English/Singapore + SafeSearch strict."""
    def feed(self, keyword, offset, max_num, filters=None):
        self.filter = self.get_filter()
        fs = self.filter.apply(filters)
        fs = "&qft=" + fs if fs else ""
        for i in range(offset, offset + max_num, 20):
            self.out_queue.put(f"https://www.bing.com/images/async?q={quote_plus(keyword)}&first={i}"
                               f"&mkt=en-SG&setlang=en-US&adlt=strict{fs}")


def relevance_check(source, query):
    """Report how many images came back, and warn if the page titles look unrelated."""
    titles = [r["page_title"].lower() for r in _rows if r["source"] == source and r["query"] == query]
    print(f"  {source}: {len(titles)} images")
    if len(titles) < 5:
        return
    hits = sum(any(w in t for w in RELEVANT_WORDS) for t in titles)
    if hits / len(titles) < 0.3:
        print(f"  WARNING: only {hits}/{len(titles)} {source} results mention hair loss. "
              f"Results may be unrelated: check a few images in the folder.")


# ---- parsers that also keep the source PAGE url (the plan asks for "source page")
class BingPageParser(BingParser):
    def parse(self, response):
        soup = BeautifulSoup(response.content.decode("utf-8", "ignore"), "lxml")
        for div in soup.find_all("div", class_="imgpt"):
            try:
                m = json.loads(html.unescape(div.a["m"]))
            except Exception:
                continue
            if m.get("murl"):
                yield dict(file_url=m["murl"], page_url=m.get("purl", ""),
                           page_title=m.get("t", ""))


class BaiduPageParser(BaiduParser):
    def parse(self, response):
        try:
            content = json.loads(response.content.decode("utf-8", "ignore").replace("\\'", "'"),
                                 strict=False)
        except Exception:
            return
        for item in content.get("data", []):
            if "objURL" in item:
                url = self._decode_url(item["objURL"])
            elif "hoverURL" in item:
                url = item["hoverURL"]
            else:
                continue
            page = ""
            try:
                page = self._decode_url(item.get("fromURL", "")) if item.get("fromURL") else ""
            except Exception:
                pass
            title = re.sub(r"<.*?>", "", item.get("fromPageTitleEnc", "") or "")
            yield dict(file_url=url, page_url=page, page_title=title)


def build_queries(stage_filter=None):
    qs = []
    for stage, bases in C.STAGE_QUERIES.items():
        if stage_filter and stage != stage_filter:
            continue
        for base in bases:
            for suf in C.VIEW_SUFFIXES:
                qs.append(((base + " " + suf).strip(), stage))
    if not stage_filter:
        qs.extend(C.EXTRA_QUERIES)
    return qs


def make_downloader(source, query, stage, out_dir):
    class LoggingDownloader(ImageDownloader):
        def process_meta(self, task):
            if not task.get("success") or not task.get("filename"):
                return
            with _lock:
                _rows.append({
                    "image_id": f"{source}_{slug(query)}_{Path(task['filename']).stem}",
                    "path": (out_dir / task["filename"]).relative_to(C.ROOT).as_posix(),
                    "source": source, "query": query,
                    "hint_stage": stage if stage is not None else "",
                    "image_url": task["file_url"], "page_url": task.get("page_url", ""),
                    "page_title": task.get("page_title", ""),
                    "license": C.WEB_LICENCE, "license_url": "", "creator": "",
                    "collected_date": TODAY,
                })
    return LoggingDownloader


def count_files(folder):
    return sum(1 for p in folder.iterdir() if p.is_file()) if folder.exists() else 0


def known_urls(source, query):
    if not C.MANIFEST.exists():
        return set()
    with open(C.MANIFEST, encoding="utf-8") as f:
        return {r["image_url"] for r in csv.DictReader(f) if r["source"] == source and r["query"] == query}


def crawl_icrawler(source, query, stage, max_num):
    out_dir = C.RAW_DIR / source / slug(query)
    have = count_files(out_dir)
    if have >= max_num:
        print(f"  skip (already {have}): {source} | {query}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    cls = {"bing": BingImageCrawler, "baidu": BaiduImageCrawler, "google": GoogleImageCrawler}[source]
    kwargs = {}
    if source == "bing":
        kwargs["parser_cls"] = BingPageParser
        kwargs["feeder_cls"] = BingEnFeeder
    elif source == "baidu":
        kwargs["parser_cls"] = BaiduPageParser
    crawler = cls(downloader_cls=make_downloader(source, query, stage, out_dir),
                  downloader_threads=C.DOWNLOAD_THREADS,
                  storage={"root_dir": str(out_dir)}, log_level=50, **kwargs)
    if source in ("bing", "google"):
        crawler.session.headers.update(EN_HEADERS)  # shared by feeder, parser, downloader
    try:
        # top-up runs continue further down the results and keep numbering after existing files
        crawler.crawl(keyword=query, offset=have, max_num=max_num - have,
                      min_size=(C.MIN_SIDE_PX, C.MIN_SIDE_PX), file_idx_offset=have)
    except Exception as e:
        print(f"  !! {source} failed on '{query}': {e}")
    relevance_check(source, query)


def crawl_openverse(query, stage, max_num):
    """Openverse: search engine for Creative Commons images. Every image has a known licence."""
    source = "openverse"
    out_dir = C.RAW_DIR / source / slug(query)
    have = count_files(out_dir)
    if have >= max_num:
        print(f"  skip (already {have}): {source} | {query}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers["User-Agent"] = "AAI3001-student-project/1.0"
    seen = known_urls(source, query)
    saved, page = have, have // 20 + 1
    while saved < max_num and page <= 12:
        try:
            r = s.get("https://api.openverse.org/v1/images/",
                      params={"q": query, "page_size": 20, "page": page}, timeout=20)
        except requests.RequestException as e:
            print(f"  !! openverse request failed: {e}")
            break
        if r.status_code == 429:
            time.sleep(30)
            continue
        if r.status_code != 200:
            break
        results = r.json().get("results", [])
        if not results:
            break
        for item in results:
            if saved >= max_num:
                break
            if item.get("url") in seen:
                continue
            try:
                b = s.get(item["url"], timeout=15).content
                img = Image.open(io.BytesIO(b))
                if min(img.size) < C.MIN_SIDE_PX:
                    continue
                ext = (img.format or "jpg").lower().replace("jpeg", "jpg")
            except Exception:
                continue
            saved += 1
            fname = f"{saved:06d}.{ext}"
            (out_dir / fname).write_bytes(b)
            _rows.append({
                "image_id": f"{source}_{slug(query)}_{saved:06d}",
                "path": (out_dir / fname).relative_to(C.ROOT).as_posix(),
                "source": source, "query": query,
                "hint_stage": stage if stage is not None else "",
                "image_url": item["url"], "page_url": item.get("foreign_landing_url") or "",
                "page_title": item.get("title") or "",
                "license": f"CC {str(item.get('license', '')).upper()} {item.get('license_version', '')}".strip(),
                "license_url": item.get("license_url") or "",
                "creator": item.get("creator") or "", "collected_date": TODAY,
            })
        page += 1
        time.sleep(1)
    relevance_check(source, query)


def flush_manifest():
    if not _rows:
        return
    C.DATA.mkdir(parents=True, exist_ok=True)
    new = not C.MANIFEST.exists()
    with open(C.MANIFEST, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(_rows)
    _rows.clear()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--sources", nargs="+", default=C.SOURCES)
    ap.add_argument("--stage", type=int, help="only queries hinting this stage")
    ap.add_argument("--max", type=int, default=C.MAX_PER_QUERY)
    args = ap.parse_args()

    if args.pilot:
        p = C.PILOT
        src = args.sources[0] if args.sources != C.SOURCES else p["source"]  # --sources overrides
        jobs, sources, mx = [((p["query"] + " " + p["suffix"]).strip(), 3)], [src], p["max"]
    else:
        jobs, sources, mx = build_queries(args.stage), args.sources, args.max
    print(f"{len(jobs)} queries x {len(sources)} sources, up to {mx} each")

    for i, (q, stage) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {q}  (search hint: stage {stage})")
        for src in sources:
            if src == "openverse":
                if q.isascii():  # Openverse is English-only
                    crawl_openverse(q, stage, mx)
            else:
                crawl_icrawler(src, q, stage, mx)
        flush_manifest()
    print(f"Done. Manifest: {C.MANIFEST}")


if __name__ == "__main__":
    main()
