"""Trusted study sites, matched to what the student is reading.

Tavily searches only inside a short allow-list of sites that teach the
subject properly, so a topic like "for loop in Python" comes back with
w3schools and MDN instead of random blogs and videos.
"""

import os
from functools import lru_cache
from urllib.parse import urlparse

TRUSTED = {
    "برمجة": [
        "w3schools.com",
        "developer.mozilla.org",
        "realpython.com",
        "geeksforgeeks.org",
        "python.org",
        "cppreference.com",
    ],
    "ذكاء اصطناعي": [
        "scikit-learn.org",
        "pytorch.org",
        "tensorflow.org",
        "huggingface.co",
        "machinelearningmastery.com",
        "kaggle.com",
        "deeplearning.ai",
    ],
    "رياضيات": [
        "khanacademy.org",
        "mathworld.wolfram.com",
        "tutorial.math.lamar.edu",
    ],
    "بيانات": [
        "pandas.pydata.org",
        "numpy.org",
        "matplotlib.org",
        "seaborn.pydata.org",
        "realpython.com",
    ],
    "شبكات": [
        "cisco.com",
        "huawei.com",
        "cloudflare.com",
    ],
    "عام": [
        "wikipedia.org",
        "geeksforgeeks.org",
        "tutorialspoint.com",
    ],
}

KEYWORDS = {
    "برمجة": [
        "python", "java", "c++", "cpp", "loop", "function", "array", "list",
        "class", "object", "oop", "pointer", "recursion", "algorithm",
        "syntax", "variable", "string", "dictionary", "compile", "code",
    ],
    "ذكاء اصطناعي": [
        "neural", "network", "model", "training", "learning", "llm",
        "transformer", "regression", "classification", "clustering", "knn",
        "svm", "gradient", "overfitting", "precision", "recall", "dataset",
        "feature", "activation", "cnn", "rnn", "ai", "machine",
    ],
    "رياضيات": [
        "matrix", "derivative", "integral", "probability", "permutation",
        "combination", "logarithm", "vector", "eigen", "limit", "theorem",
    ],
    "بيانات": [
        "pandas", "numpy", "dataframe", "csv", "visualization", "plot",
        "statistics", "mean", "median", "correlation",
    ],
    "شبكات": [
        "tcp", "ip", "router", "subnet", "dns", "http", "protocol",
        "bandwidth", "packet", "firewall",
    ],
}

ALL_DOMAINS = sorted({d for domains in TRUSTED.values() for d in domains})


def detect_category(text):
    """Which allow-list fits this topic best."""

    words = set((text or "").lower().replace("_", " ").split())

    best = "عام"
    best_hits = 0

    for category, keywords in KEYWORDS.items():

        hits = sum(
            1 for word in words
            if any(keyword in word for keyword in keywords)
        )

        if hits > best_hits:
            best = category
            best_hits = hits

    return best


def domains_for(category):
    return TRUSTED.get(category) or TRUSTED["عام"]


def domain_of(url):
    return urlparse(url or "").netloc.replace("www.", "")


def is_trusted(url, domains=None):
    allowed = domains or ALL_DOMAINS
    host = domain_of(url)
    return any(host == d or host.endswith("." + d) for d in allowed)


def clean_results(results, domains, max_results=5):
    """Keep trusted, de-duplicated results with a usable one-line summary."""

    allowed = domains or ALL_DOMAINS
    seen = set()
    out = []

    for item in results or []:

        url = (item.get("url") or "").strip()

        if not url or not is_trusted(url, allowed):
            continue

        host = domain_of(url)

        if host in seen:
            continue

        seen.add(host)

        summary = " ".join((item.get("content") or "").split())

        out.append(
            {
                "title": (item.get("title") or url).strip(),
                "url": url,
                "domain": host,
                "summary": summary[:240],
            }
        )

        if len(out) >= max_results:
            break

    return out


@lru_cache(maxsize=128)
def _search(query, domains, max_results):
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

    response = client.search(
        query,
        max_results=max(max_results * 2, 8),
        search_depth="basic",
        include_domains=list(domains),
    )

    return tuple(response.get("results") or [])


def study_links(topic, category=None, max_results=5):
    """{"links": [...], "error": None or a message}."""

    topic = " ".join((topic or "").split())

    if not topic:
        return {"links": [], "error": "Empty topic."}

    if not os.getenv("TAVILY_API_KEY"):
        return {"links": [], "error": "TAVILY_API_KEY is missing."}

    category = category or detect_category(topic)
    domains = domains_for(category)

    try:
        raw = _search(topic.lower(), tuple(domains), max_results)
    except Exception as exc:
        return {"links": [], "error": f"فشل البحث: {exc}"}

    links = clean_results(raw, domains, max_results)

    if not links:
        return {
            "links": [],
            "error": "مفيش نتايج من المواقع الموثوقة للجزء ده. جرّب كلمات تانية.",
        }

    return {"links": links, "error": None}
