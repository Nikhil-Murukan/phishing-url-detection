import joblib
import pandas as pd
import tldextract
import re
import math
import os
from collections import Counter

# Paths
ROOT_DIR = r"c:\Users\newgn\OneDrive\Desktop\phish\phish-killer"
MODEL_PATH = os.path.join(ROOT_DIR, "models", "phish_model.pkl")
MAPPING_PATH = os.path.join(ROOT_DIR, "models", "category_mappings.pkl")

# Constants from feature_extraction.py
VOWELS = set("aeiou")
SPLIT_TOKENS = re.compile(r"[-\.]+")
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
# Copied full list of brands for accuracy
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

# Global cache
_model = None
_mappings = None

def load_resources():
    global _model, _mappings
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    if _mappings is None:
        _mappings = joblib.load(MAPPING_PATH)
    return _model, _mappings

def shannon_entropy(s: str) -> float:
    if not s: return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c/n) * math.log(c/n, 2) for c in counts.values())

def dga_score(domain: str) -> float:
    if not domain: return 0.0
    length = len(domain)
    digits = sum(c.isdigit() for c in domain)
    letters = [c.lower() for c in domain if c.isalpha()]
    n_letters = len(letters)
    entropy = shannon_entropy(domain)
    unique_chars = len(set(domain)) or 1
    max_entropy = math.log(unique_chars, 2)
    entropy_norm = entropy / max_entropy if max_entropy > 0 else 0
    digit_ratio = digits / length
    vowel_ratio = (sum(c in VOWELS for c in letters) / n_letters) if n_letters > 0 else 0
    consonant_ratio = 1 - vowel_ratio if n_letters > 0 else 0
    char_diversity = unique_chars / length
    score = (0.45 * entropy_norm + 0.25 * digit_ratio + 0.15 * consonant_ratio + 0.15 * char_diversity)
    return float(f"{score:.6f}")

def levenshtein(a: str, b: str) -> int:
    if a == b: return 0
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i in range(1, la+1):
        cur = [i] + [0]*lb
        for j in range(1, lb+1):
            cost = 0 if a[i-1] == b[j-1] else 1
            cur[j] = min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + cost)
        prev = cur
    return prev[-1]

def tld_category(tld: str) -> str:
    if not tld: return "unknown"
    last = tld.split(".")[-1].lower()
    if last in SPONSORED_TLDS: return "sTLD"
    if len(last) == 2 and last in CC_TLD_2: return "ccTLD"
    return "gTLD"

def extract_url_features(url: str):
    ext = tldextract.extract(url)
    subdomain, sld, tld = ext.subdomain or "", ext.domain or "", ext.suffix or ""
    
    # Redundant prefix stripping for better generalization
    if subdomain.lower().startswith("www."):
        subdomain = subdomain[4:]
    elif subdomain.lower() == "www":
        subdomain = ""
        
    host = f"{subdomain+'.' if subdomain else ''}{sld}"
    subdomains = [p for p in subdomain.split(".") if p]
    n_sub = len(subdomains)
    long_sub = max((len(s) for s in subdomains), default=0)
    
    letters = [c.lower() for c in host if c.isalpha()]
    n_letters = len(letters)
    v_ratio = (sum(c in VOWELS for c in letters) / n_letters) if n_letters > 0 else 0
    
    tokens = [tok for tok in SPLIT_TOKENS.split(host) if tok]
    
    contains_suspicious = 1 if (any(w in host for w in DEFAULT_PHISHING_KEYWORDS) or any(t in DEFAULT_PHISHING_KEYWORDS for t in tokens)) else 0
    contains_brand = 1 if any(b in host for b in DEFAULT_BRANDS) else 0
    min_dist = min([levenshtein(sld, b) for b in DEFAULT_BRANDS]) if sld else 0

    return {
        "tld_category": tld_category(tld),
        "domain_length": len(host),
        "sld_length": len(sld),
        "tld_length": len(tld),
        "num_subdomains": n_sub,
        "longest_subdomain_len": long_sub,
        "num_digits": sum(c.isdigit() for c in host),
        "num_hyphens": host.count("-"),
        "char_diversity": len(set(host)),
        "entropy": float(f"{shannon_entropy(host):.6f}"),
        "dga_score": dga_score(host),
        "token_count": len(tokens),
        "vowel_ratio": float(f"{v_ratio:.6f}"),
        "contains_suspicious_keyword": contains_suspicious,
        "contains_brand_keyword": contains_brand,
        "min_brand_edit_distance": min_dist
    }

def predict_url(url: str):
    model, mappings = load_resources()
    features = extract_url_features(url)
    
    # Encode categorical
    rev_mapping = {v: k for k, v in mappings["tld_category"].items()}
    features["tld_category"] = rev_mapping.get(features["tld_category"], rev_mapping.get("unknown", 0))
    
    # Column order
    feature_order = [
        "tld_category", "domain_length", "sld_length", "tld_length",
        "num_subdomains", "longest_subdomain_len", "num_digits",
        "num_hyphens", "char_diversity", "entropy", "dga_score",
        "token_count", "vowel_ratio", "contains_suspicious_keyword",
        "contains_brand_keyword", "min_brand_edit_distance"
    ]
    
    df = pd.DataFrame([[features[f] for f in feature_order]], columns=feature_order)
    prob = model.predict_proba(df)[0][1]
    prediction = "Malicious" if prob > 0.5 else "Legitimate"
    
    return {
        "url": url,
        "prediction": prediction,
        "probability": float(prob),
        "features": features
    }

if __name__ == "__main__":
    print(predict_url("https://google.com"))
    print(predict_url("www.google.com"))
    print(predict_url("google.com"))
    print(predict_url("http://secure-login-update-verify.top"))
