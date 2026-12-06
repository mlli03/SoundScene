"""Text normalization and tokenization helpers."""
from __future__ import annotations

import hashlib
import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from . import config

# Suffixes removed before matching, applied to the lowercased string.
_SUFFIX_PATTERNS = [
    re.compile(r"\s*[\(\[][^\)\]]*remaster[^\)\]]*[\)\]]"),          # (remastered 2011), [2009 remaster]
    re.compile(r"\s+-\s+.*remaster.*$"),                               # - remastered 2011
    re.compile(r"\s*[\(\[]\s*(feat|ft|featuring)\b[^\)\]]*[\)\]]"),  # (feat. x)
    re.compile(r"\s+(feat|ft|featuring)\.?\s+.*$"),                    # feat. x
    re.compile(r"\s*[\(\[]\s*from\s+[\"“'].*?[\)\]]"),                 # (from "movie")
    re.compile(r"\s+-\s+from\s+[\"“'].*$"),                            # - from "movie"
]
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(ENGLISH_STOP_WORDS)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def normalize(s: object) -> str:
    """Lowercase, drop version suffixes, strip accents and punctuation, collapse spaces."""
    if s is None or (isinstance(s, float) and s != s):
        return ""
    text = str(s).lower().strip()
    for pattern in _SUFFIX_PATTERNS:
        text = pattern.sub("", text)
    text = strip_accents(text).replace("&", " and ")
    return _NON_ALNUM.sub(" ", text).strip()


def tokenize(s: object) -> list[str]:
    """Lowercase alphanumeric tokens with English stopwords removed, no stemming."""
    if s is None:
        return []
    text = strip_accents(str(s).lower())
    return [t for t in _TOKEN.findall(text) if t not in _STOPWORDS]


def track_id(artist: str, title: str) -> str:
    """sha1(norm_artist + "|" + norm_title)[:12]."""
    key = f"{normalize(artist)}|{normalize(title)}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def normalize_tag(tag: str) -> str:
    """Lowercase tag, collapse whitespace, and map synonyms from config."""
    t = " ".join(strip_accents(str(tag).lower()).split())
    if t in config.TAG_SYNONYMS:
        return config.TAG_SYNONYMS[t]
    t2 = t.replace("-", " ")
    return config.TAG_SYNONYMS.get(t2, t)


def parse_timestamp(value: object) -> float | None:
    """Parse H:MM:SS or MM:SS into seconds; None when blank or invalid."""
    if value is None or (isinstance(value, float) and value != value):
        return None
    parts = str(value).strip().split(":")
    if len(parts) not in (2, 3) or not all(p.strip().isdigit() for p in parts):
        return None
    nums = [int(p) for p in parts]
    if len(nums) == 2:
        nums = [0, *nums]
    h, m, s = nums
    return float(h * 3600 + m * 60 + s)
