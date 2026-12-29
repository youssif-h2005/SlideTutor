"""Trusted study sites, matched to what the student is reading.

Tavily searches only inside a short allow-list of sites that teach the
subject properly, so a topic like "for loop in Python" comes back with
w3schools and MDN instead of random blogs and videos.
"""

import os
import re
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

# Single words that point at a subject. One word is weak evidence: "matrix"
# is inside "confusion matrix", which is classification, not linear algebra.
KEYWORDS = {
    "برمجة": [
        "python", "java", "c++", "cpp", "loop", "function", "array", "list",
        "class", "object", "oop", "pointer", "recursion", "algorithm",
        "syntax", "variable", "string", "dictionary", "compile", "code",
        "inheritance", "exception", "iterator", "decorator",
    ],
    "ذكاء اصطناعي": [
        "neural", "network", "model", "training", "learning", "llm",
        "transformer", "regression", "classification", "clustering", "knn",
        "svm", "gradient", "overfitting", "precision", "recall", "dataset",
        "feature", "activation", "cnn", "rnn", "ai", "machine",
        "backpropagation", "embedding", "attention", "epoch", "loss",
        "supervised", "unsupervised", "regularization",
    ],
    "رياضيات": [
        "matrix", "derivative", "integral", "probability", "permutation",
        "combination", "logarithm", "vector", "eigen", "eigenvalue",
        "eigenvector", "determinant", "limit", "theorem", "series", "bayes",
    ],
    "بيانات": [
        "pandas", "numpy", "dataframe", "csv", "visualization", "plot",
        "statistics", "mean", "median", "correlation", "histogram",
    ],
    "شبكات": [
        "tcp", "udp", "ip", "router", "subnet", "dns", "http", "protocol",
        "bandwidth", "packet", "firewall", "switch", "ethernet", "latency",
    ],
}

# Whole topics. A topic counts double, so the specific meaning of a phrase
# beats the single word it contains: "confusion matrix" is classification,
# "vandermonde matrix" is linear algebra.
TOPICS = {
    "ذكاء اصطناعي": [
        "confusion matrix",
        "precision and recall",
        "neural network",
        "deep learning",
        "machine learning",
        "gradient descent",
        "loss function",
        "activation function",
        "decision tree",
        "random forest",
        "support vector machine",
        "k nearest neighbours",
        "k nearest neighbors",
        "train test split",
        "feature engineering",
        "language model",
        "reinforcement learning",
        "computer vision",
        "pattern recognition",
        "hyperparameter tuning",
        "bias variance",
    ],
    "رياضيات": [
        "vandermonde matrix",
        "matrix multiplication",
        "matrix inverse",
        "linear algebra",
        "partial derivative",
        "taylor series",
        "probability distribution",
        "bayes theorem",
        "dot product",
        "cross product",
        "vector space",
        "eigenvalue problem",
    ],
    "برمجة": [
        "for loop",
        "while loop",
        "if statement",
        "data type",
        "object oriented",
        "linked list",
        "binary tree",
        "time complexity",
        "error handling",
        "file handling",
        "exception handling",
    ],
    "بيانات": [
        "data frame",
        "bar chart",
        "line chart",
        "scatter plot",
        "descriptive statistics",
        "standard deviation",
    ],
    "شبكات": [
        "ip address",
        "subnet mask",
        "osi model",
        "packet switching",
    ],
}

ALL_DOMAINS = sorted({d for domains in TRUSTED.values() for d in domains})

# Words that say nothing about a topic, so they never decide relevance.
STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can",
    "how", "why", "what", "when", "which", "who", "does", "did", "was",
    "were", "with", "from", "this", "that", "these", "those", "into",
    "about", "explain", "between", "their", "them", "then", "than", "have",
    "has", "had", "its", "our", "your", "his", "her", "will", "would",
    "should", "could", "more", "most", "some", "such", "use", "used",
    "using", "work", "works", "difference", "example", "examples",
    "من", "في", "على", "عن", "إلى", "الى", "هو", "هي", "هل", "ما", "ماذا",
    "لماذا", "كيف", "ايه", "إيه", "ده", "دي", "مع", "أن", "ان", "أو", "او",
    "ثم", "كل", "بس", "يعني", "امتى", "فين", "امتي", "دا", "كدا", "كده",
    "عشان", "اشرح", "وضح", "ليه", "ازاي", "إزاي",
}


def _tokens(text):
    """Lower-case words of a topic, punctuation dropped."""

    return re.findall(r"[a-z0-9+#]+", (text or "").lower().replace("_", " "))


def detect_category(text):
    """Which allow-list fits this topic best.

    Whole topics count double and single words count once, so a question
    about the "confusion matrix" goes to the machine-learning sites even
    though it contains the word "matrix".
    """

    words = _tokens(text)
    padded = " " + " ".join(words) + " "

    best = "عام"
    best_score = 0

    for category, keywords in KEYWORDS.items():

        score = sum(1 for word in set(words) if word in keywords)

        for phrase in TOPICS.get(category, ()):
            phrase_words = " ".join(_tokens(phrase))
            if phrase_words and f" {phrase_words} " in padded:
                score += 2

        if score > best_score:
            best = category
            best_score = score

    return best


def domains_for(category):
    return TRUSTED.get(category) or TRUSTED["عام"]


def domain_of(url):
    return urlparse(url or "").netloc.replace("www.", "")


def is_trusted(url, domains=None):
    allowed = domains or ALL_DOMAINS
    host = domain_of(url)
    return any(host == d or host.endswith("." + d) for d in allowed)


def _stem(word):
    """Enough of a stem for "vector"/"vectors" to meet."""

    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"

    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]

    return word


def _terms(text):
    words = re.findall(r"[a-z0-9+#]+|[\u0600-\u06FF]+", (text or "").lower())
    return [_stem(w) for w in words if len(w) > 2 and w not in STOPWORDS]


def is_relevant(query, title, summary):
    """Does this result really talk about the query?

    Either the query's own phrase appears in the page, or most of its
    content words do. This is what keeps a photography lesson on the
    "circle of confusion" out of a search about a confusion matrix.
    """

    terms = _terms(query)[:8]

    if not terms:
        return True

    doc = _terms(f"{title} {summary}")
    doc_words = set(doc)
    doc_bigrams = {f"{a} {b}" for a, b in zip(doc, doc[1:])}

    if any(f"{a} {b}" in doc_bigrams for a, b in zip(terms, terms[1:])):
        return True

    hits = sum(1 for term in terms if term in doc_words)

    # 2 words -> 2, 3 -> 2, 5 -> 3, 8 -> 5
    return hits >= max(1, -(-3 * len(terms) // 5))


def clean_results(results, domains, max_results=5, query=None):
    """Keep trusted, relevant, de-duplicated results with a summary.

    When a query is given, a result also has to be about that query: the
    allow-list alone let an unrelated page through just because its site was
    trusted.
    """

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

        summary = " ".join((item.get("content") or "").split())
        title = (item.get("title") or url).strip()

        if query and not is_relevant(query, title, summary):
            continue

        seen.add(host)

        out.append(
            {
                "title": title,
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

    links = clean_results(raw, domains, max_results, query=topic)

    if not links:
        return {
            "links": [],
            "error": "مفيش نتايج من المواقع الموثوقة للجزء ده. جرّب كلمات تانية.",
        }

    return {"links": links, "error": None}
