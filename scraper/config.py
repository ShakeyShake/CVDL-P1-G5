"""
Settings for the M4 (Shi Qi) real-image collection. Edit this file, not the step scripts.

Week 8 target (from the team plan):
  100 real-image candidates: 40 Stage 1 + about 10 each for Stages 2-7,
  with at least 30 top/crown images.

The stage attached to each query is only a SEARCH HINT used to point you at
the right images. It is never written as a label. Stages come from your own
review in step 4.
"""
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"                 # step 1: downloads
MANIFEST = DATA / "manifest.csv"       # step 1: where each download came from
DEDUP_CSV = DATA / "dedup.csv"         # step 2
FILTER_CSV = DATA / "filtered.csv"     # step 3
REJECTED_DIR = DATA / "rejected"       # step 3: copies of auto-rejected images, to skim
REVIEW_CSV = DATA / "M4_review.csv"    # step 4: your decisions
HANDOVER = DATA / "handover"           # step 5: what you submit
PACKS_DIR = ROOT / "packs"            # friend labelling packs (zips to send out)
ASSIGNED_CSV = PACKS_DIR / "assigned.csv"  # which image went to which friend
LABELS_IN = ROOT / "labels_in"         # drop friends' returned CSVs here

BATCH_ID = "M4"
REVIEWER = "M4 (Shi Qi)"

# ---------------------------------------------------------------- targets
STAGE_TARGETS = {1: 40, 2: 10, 3: 10, 4: 10, 5: 10, 6: 10, 7: 10}
TOP_TARGET = 30
TOTAL_TARGET = 100

# ---------------------------------------------------------------- step 1
MAX_PER_QUERY = 30         # per query per source. Raise if a stage is short.
MIN_SIDE_PX = 200
DOWNLOAD_THREADS = 4
SOURCES = ["openverse", "bing", "baidu"]   # "google" also works sometimes

# Pilot required by the plan: one query, one view suffix, one source, up to 20 images
PILOT = {"query": "norwood 3 vertex", "suffix": "top view", "source": "bing", "max": 20}

# search hint stage -> base queries (all adults; Stage 1 must not pull in children)
STAGE_QUERIES = {
    1: ["adult man thick full hair no hair loss", "norwood 1 hairline",
        "adult man juvenile hairline", "man dense hair top of head"],
    2: ["norwood 2 hairline", "adult man mature hairline"],
    3: ["norwood 3 hairline", "norwood 3 vertex"],
    4: ["norwood 4 hair loss", "receding hairline with bald crown man"],
    5: ["norwood 5 hair loss", "norwood 5 balding man"],
    6: ["norwood 6 hair loss", "man bald on top hair on sides"],
    7: ["norwood 7 bald", "horseshoe pattern baldness man"],
}
# "" = plain query. Two of three suffixes target top/crown views (30 needed).
VIEW_SUFFIXES = ["", "top view", "crown"]

# Extra queries for non-Caucasian subjects (the existing data is all Caucasian).
# No stage hint because these terms do not map to one stage.
EXTRA_QUERIES = [
    ("脱发 发际线后移", None),     # Chinese: hair loss, receding hairline
    ("地中海 秃顶 男", None),      # Chinese slang: crown baldness, man
    ("头顶 稀疏 男", None),        # Chinese: thinning crown, man
    ("薄毛 頭頂部 男性", None),    # Japanese: thinning crown, male
    ("정수리 탈모 남자", None),    # Korean: crown hair loss, man
    ("indian man receding hairline", None),
    ("asian man balding crown top view", None),
    ("black man receding hairline", None),
]

# ---------------------------------------------------------------- step 2
HASH_DISTANCE = 6
# Team repo images to check against (used automatically if the folder exists)
# Works both inside the repo (repo/scraper/) and next to it (CVDL_Project/norwood_scraper/norwood_scraper/)
_CANDIDATES = [ROOT.parent / "data" / "images",
               ROOT.parent.parent / "-AAI3001-Male-patent-baldness" / "data" / "images"]
EXISTING_DIR = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[0])
   # pHash bits allowed to differ and still count as near-duplicate

# ---------------------------------------------------------------- step 3
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
KEEP_THRESHOLD = 0.55

KEEP_PROMPTS = [
    "a photo of a man's head showing his hairline",
    "a photo of the top of a balding man's head",
    "a close-up photo of a man's scalp and hair",
    "a photo of the back of a man's head",
    "a side profile photo of a man's head and hair",
    "a photo of a bald man",
]
REJECT_PROMPTS = [
    "a diagram or chart of hair loss stages",
    "a cartoon or illustration",
    "a screenshot with lots of text",
    "a bottle of shampoo or hair product",
    "a photo of a woman",
    "a photo of a child or teenager",
    "a group photo of many people",
    "a photo of hair transplant surgery with blood",
    "a photo with no person in it",
    "a before and after comparison collage",
]
VIEW_PROMPTS = {
    "FRONT": "a photo of a man's face and hairline from the front",
    "SIDE": "a side profile photo of a man's head",
    "BACK": "a photo of the back of a man's head",
    "TOP": "a photo looking down at the top of a man's head",
}

# ---------------------------------------------------------------- provenance text
WEB_LICENCE = "Unknown: web search result, copyright held by original owner"
WEB_RESTRICTIONS = ("Not licensed for reuse. Used only for non-commercial model training in a "
                    "university project under the Singapore Copyright Act 2021 computational "
                    "data analysis exception. Do not redistribute or publish the image.")
TERMS_URLS = {
    "bing": "https://www.microsoft.com/en-us/servicesagreement",
    "baidu": "https://www.baidu.com/duty/",
    "google": "https://policies.google.com/terms",
    "openverse": "https://docs.openverse.org/terms_of_service.html",
}
