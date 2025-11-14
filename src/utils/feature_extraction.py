#!/usr/bin/env python3

"""
URL Tightly-Bound Domain Feature Extractor (streaming & parallel)
With integrated lexical DGA score.

Usage:
  python url_feature_extractor.py --input urls.txt --output features.csv
  python url_feature_extractor.py --input labeled.csv --output out.csv --parquet out.parquet --workers 8
"""

import argparse
import csv
import math
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

try:
    import tldextract
except Exception:
    print("ERROR: Install: pip install tldextract")
    raise

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    HAS_ARROW = True
except Exception:
    HAS_ARROW = False

# -----------------------------------------------------------
# Default keyword lists
# -----------------------------------------------------------

DEFAULT_BRANDS = [
    "apple", "google", "microsoft", "amazon", "samsung", "coca-cola", "toyota", "mcdonald's", "nike", "mercedes-benz",
    "bmw", "visa", "intel", "facebook", "disney", "louis vuitton", "starbucks", "adidas", "netflix", "huawei",
    "audi", "porsche", "pepsi", "oracle", "ibm", "honda", "dell", "nissan", "sony", "ikea",
    "h&m", "volkswagen", "ford", "mastercard", "cisco", "ups", "zara", "gucci", "hyundai", "shell",
    "l'oréal", "abb", "panasonic", "philips", "cartier", "rolex", "prada", "tiffany & co.", "heineken", "budweiser",
    "fedex", "jpmorgan chase", "bank of america", "american express", "tencent", "alibaba", "dell technologies", "siemens", "ge", "kia",
    "mitsubishi", "lg", "accenture", "lenovo", "uber", "airbnb", "paypal", "ebay", "costco", "walmart",
    "target", "chanel", "hermès", "burberry", "subaru", "mazda", "black & decker", "ray-ban", "canon", "nikon",
    "asus", "acer", "spotify", "reddit", "twitch", "tiktok", "nestlé", "colgate", "unilever", "danone",
    "caterpillar", "3m", "peugeot", "john deere", "general motors", "johnson", "pfizer", "chevron", "exxonmobil"
]


DEFAULT_PHISHING_KEYWORDS = {
    "login","signin","verify","update","account","billing","password","reset",
    "secure","auth","support","wallet","bank","pay","invoice","alert","notice"
}

# -----------------------------------------------------------
# TLD classification helpers
# -----------------------------------------------------------

CC_TLD_2 = {
    "uk","us","in","ru","cn","de","fr","it","es","br","ca","au","jp","kr",
    "nl","se","no","fi","ch","pl","mx","ar","tr","sa","ae","sg","id","th",
    "vn","ng","ke","za","ro","cz","sk","hu","gr","pt","ie","dk","be","at",
    "il","nz","my","ph"
}

SPONSORED_TLDS = {
    "edu","gov","mil","museum","aero","asia","coop","int","jobs","post",
    "travel","tel","mobi","cat","pro","xxx"
}

COMMON_MULTI_LEVEL_SUFFIXES = {
    "co.uk","com.au","co.in","com.br","com.mx","co.jp","co.nz","com.sg",
    "com.tr","com.cn","co.za"
}

# -----------------------------------------------------------
# CSV header (final)
# -----------------------------------------------------------

# CSV_HEADER = [
#     "url","domain","subdomain","sld","tld","tld_category","tld_is_multi_level",
#     "domain_length","sld_length","tld_length","num_subdomains","longest_subdomain_len",
#     "num_digits","num_letters","num_hyphens","char_diversity","entropy","dga_score",
#     "token_count","vowel_ratio","consonant_ratio","contains_suspicious_keyword",
#     "contains_brand_keyword","is_punycode","min_brand_edit_distance","label"
# ]

CSV_HEADER = [
    "url",
    "tld_category",
    "domain_length",
    "sld_length",
    "tld_length",
    "num_subdomains",
    "longest_subdomain_len",
    "num_digits",
    "num_hyphens",
    "char_diversity",
    "entropy",
    "dga_score",
    "token_count",
    "vowel_ratio",
    "contains_suspicious_keyword",
    "contains_brand_keyword",
    "min_brand_edit_distance",
    "label"
]

# -----------------------------------------------------------
# Utilities
# -----------------------------------------------------------

VOWELS = set("aeiou")
SPLIT_TOKENS = re.compile(r"[-\.]+")

def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c/n) * math.log(c/n, 2) for c in counts.values())

# DGA scoring
def dga_score(domain: str) -> float:
    if not domain:
        return 0.0

    length = len(domain)
    digits = sum(c.isdigit() for c in domain)
    letters = [c.lower() for c in domain if c.isalpha()]
    n_letters = len(letters)

    # entropy normalized
    entropy = shannon_entropy(domain)
    unique_chars = len(set(domain)) or 1
    max_entropy = math.log(unique_chars, 2)
    entropy_norm = entropy / max_entropy if max_entropy > 0 else 0

    digit_ratio = digits / length
    vowel_ratio = (sum(c in VOWELS for c in letters) / n_letters) if n_letters > 0 else 0
    consonant_ratio = 1 - vowel_ratio if n_letters > 0 else 0
    char_diversity = unique_chars / length

    score = (           # add justification for this
        0.45 * entropy_norm +
        0.25 * digit_ratio +
        0.15 * consonant_ratio +
        0.15 * char_diversity
    )

    return float(f"{score:.6f}")

def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0: return lb
    if lb == 0: return la
    prev = list(range(lb + 1))
    for i in range(1, la+1):
        cur = [i] + [0]*lb
        ca = a[i-1]
        for j in range(1, lb+1):
            cb = b[j-1]
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + cost)
        prev = cur
    return prev[-1]

def tld_category(tld: str) -> str:
    if not tld:
        return "unknown"
    labels = tld.split(".")
    last = labels[-1].lower()
    if last in SPONSORED_TLDS:
        return "sTLD"
    if len(last) == 2 and last in CC_TLD_2:
        return "ccTLD"
    return "gTLD"

def is_multi_level_suffix(suffix: str) -> int:
    if not suffix:
        return 0
    s = suffix.lower()
    if s in COMMON_MULTI_LEVEL_SUFFIXES or "." in s:
        return 1
    return 0

# -----------------------------------------------------------
# Feature extraction for a single URL
# -----------------------------------------------------------

def extract_features_single(url: str, brands, keywords):
    url = (url or "").strip()
    if not url:
        return None

    extracted = tldextract.extract(url)
    subdomain = extracted.subdomain or ""
    sld = extracted.domain or ""
    tld = extracted.suffix or ""

    domain = f"{subdomain+'.' if subdomain else ''}{sld}"
    host = domain

    subdomains = [p for p in subdomain.split(".") if p] if subdomain else []
    num_subdomains = len(subdomains)
    longest_sub_len = max((len(s) for s in subdomains), default=0)

    num_digits = sum(c.isdigit() for c in host)
    num_letters = sum(c.isalpha() for c in host)
    num_hyphens = host.count("-")
    char_diversity = len(set(host)) if host else 0
    entropy = shannon_entropy(host)

    tokens = [tok for tok in SPLIT_TOKENS.split(host) if tok]
    token_count = len(tokens)

    letters = [c.lower() for c in host if c.isalpha()]
    n_letters = len(letters)
    if n_letters > 0:
        vowels = sum(c in VOWELS for c in letters)
        vowel_ratio = vowels / n_letters
        consonant_ratio = 1 - vowel_ratio
    else:
        vowel_ratio = 0.0
        consonant_ratio = 0.0

    contains_suspicious = 1 if (any(w in host for w in keywords) or any(t in keywords for t in tokens)) else 0
    contains_brand = 1 if any(b in host for b in brands) else 0

    is_puny = 1 if ("xn--" in subdomain or "xn--" in sld) else 0

    if sld:
        distances = [levenshtein(sld, b) for b in brands]
        min_brand_edit_distance = min(distances) if distances else 0
    else:
        min_brand_edit_distance = 0

    cat = tld_category(tld)
    multi = is_multi_level_suffix(tld)

    row = {
        "url": url,
        # "domain": domain,
        # "subdomain": subdomain,
        # "sld": sld,
        # "tld": tld,
        "tld_category": cat,
        # "tld_is_multi_level": multi,
        "domain_length": len(host),
        "sld_length": len(sld),
        "tld_length": len(tld),
        "num_subdomains": num_subdomains,
        "longest_subdomain_len": longest_sub_len,
        "num_digits": num_digits,
        # "num_letters": num_letters,
        "num_hyphens": num_hyphens,
        "char_diversity": char_diversity,
        "entropy": float(f"{entropy:.6f}"),
        "dga_score": dga_score(host),
        "token_count": token_count,
        "vowel_ratio": float(f"{vowel_ratio:.6f}"),
        # "consonant_ratio": float(f"{consonant_ratio:.6f}"),
        "contains_suspicious_keyword": contains_suspicious,
        "contains_brand_keyword": contains_brand,
        # "is_punycode": is_puny,
        "min_brand_edit_distance": min_brand_edit_distance,
    }
    return row

# -----------------------------------------------------------
# Input handling and batch processing
# -----------------------------------------------------------

def detect_input_mode(path):
    _, ext = os.path.splitext(path.lower())
    if ext == ".csv":
        return "labeled_csv"
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline()
        if "," in first and "url" in first.lower() and "label" in first.lower():
            return "labeled_csv"
    return "url_lines"

def iter_url_records(path, mode):
    if mode == "labeled_csv":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                url = row.get("url","").strip()
                lab = row.get("label","0").strip()
                try:
                    label = int(lab)
                except:
                    label = 0
                if url:
                    yield url, label
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                u = line.strip()
                if u:
                    yield u, 0

def batched(iterable, n):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= n:
            yield batch
            batch = []
    if batch:
        yield batch

def process_batch(batch, brands, keywords):
    rows = []
    for url, label in batch:
        feat = extract_features_single(url, brands, keywords)
        if feat:
            feat["label"] = label
            rows.append(feat)
    return rows

class ParquetAppender:
    def __init__(self, path):
        self.path = path
        self._writer = None
        self._schema = None

    def write_batch(self, rows, header):
        if not HAS_ARROW or not rows:
            return
        table = pa.Table.from_arrays(
            [pa.array([r[h] for r in rows]) for h in header], names=header
        )
        if self._writer is None:
            self._schema = table.schema
            self._writer = pq.ParquetWriter(self.path, self._schema, compression="snappy")
        self._writer.write_table(table)

    def close(self):
        if self._writer:
            self._writer.close()

# -----------------------------------------------------------
# Main
# -----------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Extract tightly bound domain features from URLs at scale.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--parquet", default=None)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count()//2))
    parser.add_argument("--chunksize", type=int, default=50000)
    parser.add_argument("--brands", type=str, default=",".join(sorted(DEFAULT_BRANDS)))
    parser.add_argument("--keywords", type=str, default=",".join(sorted(DEFAULT_PHISHING_KEYWORDS)))
    args = parser.parse_args()

    brands = set(b.strip().lower() for b in args.brands.split(",") if b.strip())
    keywords = set(k.strip().lower() for k in args.keywords.split(",") if k.strip())

    _ = tldextract.extract("https://example.com")

    mode = detect_input_mode(args.input)

    parquet_app = ParquetAppender(args.parquet) if (args.parquet and HAS_ARROW) else None

    tmp_csv = args.output + ".tmp"
    with open(tmp_csv, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=CSV_HEADER)
        writer.writeheader()

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = []
            for batch in batched(iter_url_records(args.input, mode), args.chunksize):
                futures.append(ex.submit(process_batch, batch, brands, keywords))

            for fut in as_completed(futures):
                rows = fut.result()
                if rows:
                    for r in rows:
                        writer.writerow(r)
                    if parquet_app:
                        parquet_app.write_batch(rows, CSV_HEADER)

    if parquet_app:
        parquet_app.close()

    os.replace(tmp_csv, args.output)
    print(f"Done. CSV saved to {args.output}")
    if args.parquet:
        print(f"Parquet saved to {args.parquet}")

if __name__ == "__main__":
    main()
