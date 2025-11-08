import ssl
import socket
import time
import requests
import tldextract
from urllib.parse import urlparse, urljoin
from bs4 import BeautifulSoup
from collections import Counter
import pandas as pd
from joblib import Parallel, delayed

# ---------- CONFIG ----------
REQUEST_TIMEOUT = 1
CONNECT_TIMEOUT = 1
CRAWL_DELAY = 1.0  # polite delay between requests
N_JOBS = 200  # number of parallel workers
# ----------------------------

# ========== Helper Functions ==========

def get_root_domain(url):
    ext = tldextract.extract(url)
    return f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain

def safe_get(url):
    """Safely fetch webpage content and cookies."""
    try:
        headers = {"User-Agent": "TBDF-Extractor/1.0"}
        resp = requests.get(url, timeout=REQUEST_TIMEOUT, headers=headers, allow_redirects=True)
        return resp.text, resp.cookies
    except Exception:
        return None, None

def get_cn_info(domain):
    """Extract Common Name (CN) from SSL certificate."""
    try:
        ctx = ssl.create_default_context()
        with ctx.wrap_socket(socket.socket(), server_hostname=domain) as s:
            s.settimeout(CONNECT_TIMEOUT)
            s.connect((domain, 443))
            cert = s.getpeercert()
        subject = dict(x[0] for x in cert["subject"])
        cn = subject.get("commonName", "")
        return cn.replace("*.", "").replace("www.", "").lower()
    except Exception:
        return None

def get_cookie_domain(cookies):
    """Find the most common domain in cookies."""
    try:
        domains = [c.domain for c in cookies if getattr(c, "domain", None)]
        if not domains:
            return None
        dom = Counter(domains).most_common(1)[0][0]
        return dom.lstrip(".").lower()
    except Exception:
        return None

def get_most_common_link_domain(html, base_url):
    if not html:
        return None
    soup = BeautifulSoup(html, "lxml")
    domains = []
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"])
        ext = tldextract.extract(href)
        if ext.suffix:
            domains.append(f"{ext.domain}.{ext.suffix}".lower())
    return Counter(domains).most_common(1)[0][0] if domains else None

def get_logo_domain(html, base_url):
    if not html:
        return None
    soup = BeautifulSoup(html, "lxml")
    logo_domains = []
    for img in soup.find_all("img", src=True):
        src = img["src"]
        if "logo" in src.lower():
            src_full = urljoin(base_url, src)
            ext = tldextract.extract(src_full)
            if ext.suffix:
                logo_domains.append(f"{ext.domain}.{ext.suffix}".lower())
    return Counter(logo_domains).most_common(1)[0][0] if logo_domains else None

def get_form_action_domain(html, base_url):
    if not html:
        return None
    soup = BeautifulSoup(html, "lxml")
    domains = []
    for form in soup.find_all("form", action=True):
        action = form["action"]
        full_action = urljoin(base_url, action)
        ext = tldextract.extract(full_action)
        if ext.suffix:
            domains.append(f"{ext.domain}.{ext.suffix}".lower())
    return Counter(domains).most_common(1)[0][0] if domains else None

def match_feature(value, root):
    """Encode features per paper logic."""
    if value is None or root is None:
        return 0
    return 1 if value == root else -1

def process_url(url, label):
    """Extract all 5 TBDF features for one URL."""
    time.sleep(CRAWL_DELAY)  # polite crawl
    result = {"url": url, "label": label}

    root = get_root_domain(url)
    result["root_domain"] = root

    html, cookies = safe_get(url)
    host = urlparse(url).hostname or root

    # Extract each feature
    cn = get_cn_info(host)
    cd = get_cookie_domain(cookies)
    mcld = get_most_common_link_domain(html, url)
    ld = get_logo_domain(html, url)
    fad = get_form_action_domain(html, url)

    # Raw values (for debugging)
    result.update({
        "CN_raw": cn,
        "CD_raw": cd,
        "MCLD_raw": mcld,
        "LD_raw": ld,
        "FAD_raw": fad
    })

    # Encoded (-1, 0, 1)
    result.update({
        "CN": match_feature(cn, root),
        "CD": match_feature(cd, root),
        "MCLD": match_feature(mcld, root),
        "LD": match_feature(ld, root),
        "FAD": match_feature(fad, root)
    })
    return result

# ========== Main Routine ==========

# Load your dataset
data = pd.read_csv("datasets/preprocessed/dataset_50_50.csv")

# Run parallel feature extraction
results = Parallel(n_jobs=N_JOBS)(delayed(process_url)(row.url, row.label) for _, row in data.iterrows())

# Save to file
out_df = pd.DataFrame(results)
out_df.to_csv('datasets/processed/dataset_50_50.csv', index=False)
print("Feature extraction complete! Saved as TBDF_features.csv")
