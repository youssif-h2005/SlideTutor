"""
SlideTutor (Streamlit app).

Pages (sidebar):
    Explain Topic - answers from your slides, the web, the AI, or a mix
    Quiz          - unlimited exam-style questions from your slides
    Flashcards    - key points with spaced-repetition review
    Summaries     - one structured summary per lecture
    Reference     - the key terms of each lecture, one line each
    Roadmap       - a study plan built from your quiz results
    My Library    - subjects and PDF uploads
    Dashboard     - progress and weakness analysis
    Review        - spaced repetition + retry mistakes
    Settings      - model provider (Groq / Gemini / Hugging Face), language, defaults

API keys: read from st.secrets (Streamlit Cloud), a .env file (local),
or typed into Settings (kept in the session only). No keys in the repo.

Run locally:
    python -m streamlit run app.py
"""

import os
import re
import html
import datetime as dt
import difflib
import json
import random
import time
import base64
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
from core.web_search import web_search, build_web_prompt
from core import library, store
from core import cards as store_cards
from core import chat_store
from core import bank as qbank
from core import generate, llm as llm_providers
from core import seed, backup, slides, planner, mindmap
from core import retrieval
from core import exam as exam_mod
from core import recording
from core import scan
from core import sources
from core import tutor
from core import progress as study_progress
from core import tenant
import streamlit.components.v1 as components


# =====================================================================
# Paths + settings
# =====================================================================

BASE_DIR = Path(__file__).parent
BANK_JSON = BASE_DIR / "question_bank.json"
ASSETS_DIR = BASE_DIR / "assets"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ALPHA = 0.5
TOP_K = 5
RERANK_POOL = 10  # candidates re-scored by the cross-encoder
N_QUIZ_QUESTIONS = 3

# Quiz page settings
QUIZ_TOP_K = 5
QUIZ_MAX_COUNT = 25

# Flashcard settings
FLASHCARD_TOP_K = 6
FLASHCARD_MAX_COUNT = 30
FLASHCARD_DEFAULT_COUNT = 10

EXAMPLE_QUESTIONS = [
    "What is this lecture about?",
    "Summarize the main ideas.",
    "Explain the key terms step by step.",
]


st.set_page_config(
    page_title="SlideTutor",
    page_icon=":material/school:",
    layout="wide",
)

load_dotenv(BASE_DIR / ".env", override=True)


# =====================================================================
# 0) A private workspace for this visitor
# =====================================================================
# The id lives in the page URL (?v=...), so it survives a reload and a
# rerun, and two people never share a library. It is random, so nobody can
# guess someone else's. On the free host the disk is wiped on restart: the
# folder is then recreated empty and clean, which is why nothing here may
# assume yesterday's files still exist.

if "visitor_id" not in st.session_state:
    _visitor_id = st.query_params.get("v", "")
    if not tenant.is_valid_id(_visitor_id):
        _visitor_id = tenant.new_id()
        st.query_params["v"] = _visitor_id
    st.session_state.visitor_id = _visitor_id

WORKSPACE = tenant.activate(st.session_state.visitor_id)


# =====================================================================
# 1) Load everything ONCE
# =====================================================================

@st.cache_resource(show_spinner="Loading the embedding model...")
def load_resources():
    try:
        # Use local model cache first
        dense_model = SentenceTransformer(
            MODEL_NAME,
            local_files_only=True
        )
    except OSError:
        # Download only if model is not already cached
        dense_model = SentenceTransformer(MODEL_NAME)

    # The question bank doubles as the style reference for new quizzes
    # (few-shot examples of an exam question style, content-free).
    bank = []
    bank_vectors = np.zeros((0, 1), dtype=np.float32)

    if BANK_JSON.exists():
        try:
            with open(BANK_JSON, encoding="utf-8") as f:
                bank = json.load(f)
            if bank:
                bank_vectors = dense_model.encode(
                    [q["question"] for q in bank],
                    normalize_embeddings=True,
                )
        except (OSError, ValueError, KeyError):
            bank = []
            bank_vectors = np.zeros((0, 1), dtype=np.float32)

    return {
        "dense_model": dense_model,
        "bank": bank,
        "bank_vectors": bank_vectors,
    }


@st.cache_resource(show_spinner="Loading the reranker (one time, ~90 MB)...")
def load_reranker():
    """Small cross-encoder that re-scores the best hybrid results.

    Free, local, no API key. Measured on this project's eval set:
    retrieval Hit@3 goes from 83% to 88%.
    """
    try:
        return CrossEncoder(RERANKER_NAME, local_files_only=True)
    except OSError:
        return CrossEncoder(RERANKER_NAME)


def _secret(name):
    """A value from st.secrets (Streamlit Cloud) or the environment (.env)."""
    try:
        value = st.secrets.get(name, "")
        if value:
            return value
    except Exception:
        pass
    return os.getenv(name, "")


def chosen_llm_choice():
    """The provider / model the student picked (sidebar or Settings).

    Choice order: session pick > saved setting > deployment default from
    secrets > the first provider. The saved setting keeps the choice
    across restarts, like the theme.
    """
    provider = (
        st.session_state.get("llm_provider")
        or store.get_setting("", "llm_provider")
        or _secret("APP_PROVIDER")
        or llm_providers.DEFAULT_PROVIDER
    )
    if provider not in llm_providers.PROVIDERS:
        provider = llm_providers.DEFAULT_PROVIDER
    info = llm_providers.PROVIDERS[provider]
    model = (
        st.session_state.get("llm_model")
        or store.get_setting("", "llm_model")
        or _secret("APP_MODEL")
        or info["models"][0]
    )
    return provider, model


def current_llm_config():
    """The provider / model / key actually used, plus a note.

    Key order: key typed in the app (session only) > st.secrets
    (Streamlit Cloud) > .env (local). If the chosen provider has no key
    but another provider does, that provider is used instead and the
    note says so.
    """
    provider, model = chosen_llm_choice()
    info = llm_providers.PROVIDERS[provider]
    key = st.session_state.get("llm_key") or _secret(info["key_name"])
    if key:
        return provider, model, key, None
    for alt, alt_info in llm_providers.PROVIDERS.items():
        if alt == provider:
            continue
        alt_key = _secret(alt_info["key_name"])
        if alt_key:
            note = (
                f"No key for {provider} yet - "
                f"using {alt} until you add one in Settings."
            )
            return alt, alt_info["models"][0], alt_key, note
    return provider, model, None, None


@st.cache_resource
def _cached_llms(provider, model, key):
    def make(temperature, json_mode=False):
        return llm_providers.make_llm(
            provider, model, key,
            temperature=temperature, json_mode=json_mode,
        )

    explain = make(0)
    quiz = make(0.7, json_mode=True)
    flashcard = make(0.4, json_mode=True)
    related = make(0.3, json_mode=True)
    coach = make(0.3)

    return explain, quiz, flashcard, related, coach


def load_llms():
    """The five LLM roles, or None when the selected provider has no key."""
    provider, model, key, _note = current_llm_config()
    if not key:
        return None
    return _cached_llms(provider, model, key)


def show_key_needed():
    provider, model, key, _note = current_llm_config()
    info = llm_providers.PROVIDERS[provider]
    st.warning(
        f"This page needs an API key for **{provider}**.\n\n"
        f"1. Get a key here: {info['signup']}\n"
        f"2. Paste it on the Settings page, or add `{info['key_name']}` "
        "to `.env` or `.streamlit/secrets.toml` locally / "
        "the app Secrets on Streamlit Cloud."
    )


# =====================================================================
# 2) Retrieval + explanation
# =====================================================================

def min_max(scores):

    if scores.max() == scores.min():
        return np.zeros_like(scores)

    return (
        (scores - scores.min())
        / (scores.max() - scores.min())
    )


def english_variants(
    question,
    expand_llm
):
    """English search phrases for an Arabic question (cached per session).

    The index is English: the embeddings and the TF-IDF vocabulary are
    English, so an Arabic question is asked a few times in English before
    searching. Cached because Streamlit reruns the whole script on every
    click and the phrasings for one question never change.
    """

    if expand_llm is None or not retrieval.has_arabic(question):
        return []

    cache = st.session_state.get("_query_variants")

    if cache is None:
        cache = {}
        st.session_state["_query_variants"] = cache

    key = " ".join(question.lower().split())

    if key in cache:
        return cache[key]

    try:
        reply = expand_llm.invoke(
            retrieval.build_expansion_prompt(question)
        ).content
        variants = retrieval.parse_variants(reply, question)
    except Exception:
        variants = []

    cache[key] = variants
    return variants


def hybrid_search(
    query,
    res,
    alpha=ALPHA,
    top_k=TOP_K,
    expand_llm=None
):
    """Hybrid search over the slides.

    One search for an ordinary question. For an Arabic question the model
    writes a few English phrasings, every phrasing is searched, the hits are
    merged (best score per slide) and the merged pool is reranked once.
    """

    index = res.get("user_index")

    if index is None:
        return []

    reranker = res.get("reranker")

    queries = retrieval.search_queries(
        query,
        english_variants(query, expand_llm)
    )

    if len(queries) == 1:

        qd = res["dense_model"].encode(
            [query],
            normalize_embeddings=True
        )[0]

        return library.search(
            index,
            query,
            qd,
            alpha=alpha,
            top_k=top_k,
            reranker=reranker,
        )

    pool = max(top_k, RERANK_POOL) if reranker is not None else top_k
    per_query = []

    for search_text in queries:

        qd = res["dense_model"].encode(
            [search_text],
            normalize_embeddings=True
        )[0]

        per_query.append(
            library.search(
                index,
                search_text,
                qd,
                alpha=alpha,
                top_k=pool,
                reranker=None,
            )
        )

    merged = retrieval.merge_hits(per_query, top_k=pool)

    if reranker is not None and merged:
        # Rerank against an English phrasing: the cross-encoder is English.
        anchor = queries[1]
        scores = reranker.predict(
            [(anchor, c["text"]) for c in merged]
        )
        merged = [merged[i] for i in np.argsort(scores)[::-1]]

    return merged[:top_k]


NOT_FOUND_ANSWER = "I don't know based on the lectures."


def is_not_in_lectures(answer):

    text = (
        answer
        .strip()
        .lower()
        .replace("’", "'")
    )

    return text.startswith(
        NOT_FOUND_ANSWER.lower().rstrip(".")
    )


NOT_IN_LECTURES_REASON = "This topic is not in the lectures."


def topic_in_lectures(
    topic,
    retrieved_chunks,
    explain_llm
):
    # Same check as the Explain page: ask for the grounded explanation and
    # see if the LLM says "I don't know based on the lectures."
    answer = explain_llm.invoke(
        build_prompt(
            topic,
            retrieved_chunks
        )
    ).content

    return not is_not_in_lectures(answer)


SOURCE_MODES = [
    "Lectures only",
    "Web only",
    "AI only",
    "Lectures + Web",
    "Lectures + Web + AI",
]


def build_prompt(
    query,
    retrieved_chunks
):

    context_parts = []

    for c in retrieved_chunks:

        context_parts.append(
            f"[{c['lecture']} p.{c['page']}]\n"
            f"{c['text']}"
        )

    context = "\n\n---\n\n".join(
        context_parts
    )

    return f"""You are a helpful tutor helping a student study an AI / Machine Learning course.

The context below contains the lecture slides most relevant to the question.

How to answer:
1. Find every sentence in the context related to the question, even if it uses different words.
2. Explain clearly using only those sentences. Do not add outside knowledge.
   Cite slides exactly with the lecture names and page numbers shown in the
   context, like [AI Introduction p.5], and never cite a slide that is not
   in the context.
3. Write like a tutor in a chat: go straight to the explanation, short
   paragraphs or bullets, usually 120-300 words. No long dumps.
4. Write math ONLY inside $...$ (inline) or $$...$$ (display). Never write
   LaTeX commands like \\rightarrow or \\nabla outside $ delimiters.
5. No Markdown tables and no HTML tags (no <br>): use short bullet lists.
   The pipe character | only ever appears inside $...$ math.
6. Slide text may contain OCR errors (garbled or reversed words). Never quote
   garbled text and never quote slide text verbatim beyond a few words:
   paraphrase the meaning, and skip unreadable fragments.
7. No opening or closing filler: no "Sure", no "I hope this helps",
   no "let me know", no summary of what you just said, no offers of
   further help. End after the last point.
8. If the slides cover the question only partly, explain what they cover,
   then add one line saying what they do not cover.
9. Reply "{NOT_FOUND_ANSWER}" ONLY if nothing in the context is related.
10. Ignore slides that are not related to the question, and cite only the
    slides you actually used, like [K-means p.12].

Context:
{context}

Question: {query}

Answer:"""


# =====================================================================
# 2b) Related concepts ("You may also want to learn")
# =====================================================================

RELATED_CONCEPTS_JSON_FORMAT = """{
  "concepts": ["...", "...", "..."]
}"""

MAX_RELATED_CONCEPTS = 5


def build_related_concepts_prompt(
    topic,
    retrieved_chunks
):

    slide_parts = []

    for c in retrieved_chunks:

        slide_parts.append(
            f"[{c['lecture']} p.{c['page']}]\n"
            f"{c['text']}"
        )

    slides = "\n\n---\n\n".join(
        slide_parts
    )

    return f"""You help a student decide what to study next in an AI / Machine Learning course.

The student just asked about:
{topic}

These are the lecture slides used to answer that question:
{slides}

Using ONLY these slides, list up to {MAX_RELATED_CONCEPTS} other concepts, terms,
or techniques that are mentioned or clearly implied in them, and that a student
would naturally want to learn about next.

Rules:
1. Do NOT repeat "{topic}" itself, or reword it.
2. Do NOT invent a concept that is not in the slides above.
3. Each concept is a short name (2-4 words), not a sentence, not a question.
4. If the slides genuinely do not suggest any other concept, return fewer items,
   or an empty list.

Return ONLY a JSON object in this format:

{RELATED_CONCEPTS_JSON_FORMAT}"""


def check_related_concept(
    concept,
    topic
):

    if not isinstance(concept, str):
        return False

    concept = concept.strip()

    if not concept or len(concept) > 60:
        return False

    if concept.lower() == topic.strip().lower():
        return False

    return True


def get_related_concepts(
    topic,
    retrieved_chunks,
    related_llm,
    n=MAX_RELATED_CONCEPTS
):

    prompt = build_related_concepts_prompt(
        topic,
        retrieved_chunks
    )

    response = related_llm.invoke(prompt)

    data = generate.parse_json_loose(response.content)

    if data is None:

        return []

    raw_concepts = (
        data.get("concepts")
        if isinstance(data, dict)
        else None
    )

    if not isinstance(raw_concepts, list):
        return []

    seen = set()
    concepts = []

    for raw in raw_concepts:

        if not check_related_concept(
            raw,
            topic
        ):
            continue

        cleaned = raw.strip()
        key = cleaned.lower()

        if key in seen:
            continue

        seen.add(key)
        concepts.append(cleaned)

        if len(concepts) >= n:
            break

    return concepts


# =====================================================================
# 2c) Explain flow (search + answer + related concepts)
# =====================================================================

def answer_question(
    question,
    res,
    explain_llm,
    related_llm
):
    """
    Runs the full Explain Topic flow for `question`: hybrid search,
    grounded explanation, and (if the topic was found in the lectures)
    related concepts. Updates st.session_state and returns True on
    success, False if the LLM call failed (an error is already shown
    to the user in that case).
    """

    with st.spinner(
        "Searching the slides and writing the explanation..."
    ):

        t0 = time.time()

        mode = st.session_state.get("source_mode", "Lectures only")
        web_results = []
        web_error = None

        chunks = []

        # Follow-ups ("explain more", "فهمني أكتر") only make sense with
        # the previous turns: search for the original topic, not the
        # follow-up words, and give the model the conversation as context.
        conv_turns = st.session_state.get("conv_turns") or []
        search_question = question
        if conv_turns and generate.is_followup(question, conv_turns):
            search_question = conv_turns[-1]["q"] + " - " + question
        history_block = (
            generate.build_history_block(conv_turns) if conv_turns else ""
        )

        if "Lectures" in mode:
            chunks = hybrid_search(
                search_question,
                res,
                expand_llm=explain_llm
            )

        st.session_state.web_notice = None

        if "Web" in mode:
            web = web_search(search_question)
            web_results = web["results"]
            web_error = web["error"]

            if mode == "Lectures + Web + AI":
                _fallback = "your slides and AI knowledge only"
            else:
                _fallback = "your slides only"
            if web_error:
                st.session_state.web_notice = (
                    f"Web search is unavailable ({web_error}). The answer "
                    f"below uses {_fallback}."
                )
            elif not web_results:
                st.session_state.web_notice = (
                    "Web search found nothing useful for this question. "
                    f"The answer below uses {_fallback}."
                )

        t1 = time.time()

        if mode == "Web only" and web_error:
            # No answer is rendered in this mode, so the info banner would
            # leak into the next answer from another mode: clear it.
            st.session_state.web_notice = None
            st.error(f"Web search failed: {web_error}")
            return False

        if mode == "Web only" and not web_results:
            st.session_state.web_notice = None
            st.error(
                "Web search found nothing useful for this question. "
                "Try rephrasing it or switch the Answer from mode."
            )
            return False

        if mode == "Lectures only":
            prompt = build_prompt(question, chunks)
        elif mode == "AI only":
            prompt = generate.build_ai_prompt(question)
        elif mode == "Lectures + Web + AI":
            prompt = generate.build_combined_prompt(
                question, chunks, web_results
            )
        else:
            prompt = build_web_prompt(question, chunks, web_results)

        if history_block and "Question:" in prompt:
            prompt = prompt.replace(
                "Question:", history_block + "Question:", 1
            )

        _rules = "\n".join(
            r for r in (style_rule(), length_rule(), language_rule()) if r
        )
        if _rules:
            prompt = "Rules for the answer:\n" + _rules + "\n\n" + prompt

        try:

            answer = clean_answer(explain_llm.invoke(prompt).content)
            if chunks:
                answer, _dropped_cites = generate.verify_citations(
                    answer, chunks
                )

        except Exception as e:

            st.error(
                f"The LLM call failed: {e}"
            )

            return False

        t2 = time.time()

        related_concepts = []

        if chunks and not is_not_in_lectures(answer):

            try:

                related_concepts = get_related_concepts(
                    question,
                    chunks,
                    related_llm
                )

            except Exception:

                # Related concepts are a bonus feature: never break
                # the explain flow if this call fails.
                related_concepts = []

        t3 = time.time()

    st.session_state.question = question
    st.session_state.answer = answer
    st.session_state.chunks = chunks

    conv_turns = conv_turns + [
        {"q": question, "a": answer, "mode": mode, "ts": time.time()}
    ]
    st.session_state.conv_turns = conv_turns
    try:
        st.session_state.conv_id = chat_store.save_conversation(
            st.session_state.get("active_subject"),
            st.session_state.get("conv_id"),
            conv_turns,
        )
    except Exception:
        pass
    st.session_state.web_results = web_results
    st.session_state.web_error = web_error

    try:
        store.log_explain(
            st.session_state.get("active_subject"), question, answer, mode
        )
    except Exception:
        pass
    st.session_state.related_concepts = related_concepts

    st.session_state.timing = {
        "search": t1 - t0,
        "answer": t2 - t1,
        "related": t3 - t2
    }

    # ---- session-wide concept map: remember topic -> concept edges ----

    for concept in related_concepts:

        edge = (question, concept)

        if edge not in st.session_state.concept_edges:

            st.session_state.concept_edges.append(edge)

    # Keep the map readable: only remember the most recent edges.
    st.session_state.concept_edges = (
        st.session_state.concept_edges[-40:]
    )

    return True


# =====================================================================
# 3) Quiz
# =====================================================================

QUIZ_JSON_FORMAT = """{
  "questions": [
    {
      "type": "single",
      "question": "...",
      "options": {
        "A": "...",
        "B": "...",
        "C": "...",
        "D": "..."
      },
      "answer": ["B"],
      "explanation": "...",
      "source": "one of the slide ids above"
    }
  ]
}"""


def get_style_examples(
    topic,
    res,
    n=3
):

    if not res["bank"]:
        return []

    topic_vector = res["dense_model"].encode(
        [topic],
        normalize_embeddings=True
    )[0]

    similarities = (
        res["bank_vectors"] @ topic_vector
    )

    top_positions = np.argsort(
        similarities
    )[::-1][:n]

    examples = []

    for pos in top_positions:
        examples.append(
            res["bank"][pos]
        )

    return examples


def build_quiz_prompt(
    retrieved_chunks,
    style_examples,
    n_questions=N_QUIZ_QUESTIONS,
    avoid_questions=None
):

    slide_parts = []

    for c in retrieved_chunks:

        slide_parts.append(
            f"[slide id: {c['id']}]\n"
            f"{c['text']}"
        )

    slides = "\n\n---\n\n".join(
        slide_parts
    )

    example_parts = []

    for q in style_examples:

        lines = [
            f"({q['type']}) {q['question']}"
        ]

        for letter, option_text in q["options"].items():

            lines.append(
                f"{letter}. {option_text}"
            )

        example_parts.append(
            "\n".join(lines)
        )

    examples = "\n\n".join(
        example_parts
    )

    avoid_text = ""

    if avoid_questions:

        avoid_lines = []

        for old_question in avoid_questions:

            avoid_lines.append(
                f"- {old_question}"
            )

        avoid_text = (
            "The student already answered these questions. "
            "Write NEW questions that test different facts "
            "or ideas from the slides, not the same ones reworded. "
            "This includes the multiple-choice question: build it "
            "from different facts too:\n"
            + "\n".join(avoid_lines)
            + "\n"
        )

    return f"""You write multiple-choice exam questions to help a student revise an AI / Machine Learning course.

Slides (the ONLY source of content you may use):
{slides}

Write the questions in the style of a clear university exam.

Rules:
1. Write exactly {n_questions} questions. Every question and every correct answer must come from the slides above. No outside knowledge.
2. Each question has exactly 4 options: A, B, C, D. Wrong options must be plausible but clearly wrong according to the slides.
3. "type" is "single" (exactly 1 correct letter) or "multiple" (2 or 3 correct letters, "select all that apply").
4. At least 1 question must be "multiple".
5. "answer" is always a list of letters, e.g. ["B"] or ["A", "C"].
6. "explanation": 1-2 sentences explaining the correct answer using the slides.
7. "source": the slide id the answer comes from.

{avoid_text}

{language_rule()}

Return ONLY a JSON object in this format:

{QUIZ_JSON_FORMAT}"""


def clean_source(source):

    if not isinstance(source, str):
        return source

    source = source.strip()
    source = source.strip("[]")
    source = source.replace(
        "slide id:",
        ""
    )

    return source.strip()


def check_question(
    q,
    allowed_ids
):

    if not isinstance(q, dict):
        return ["not a JSON object"]

    problems = []

    q_type = q.get("type")

    if q_type not in [
        "single",
        "multiple"
    ]:
        problems.append(
            f"bad type: {q_type}"
        )

    if not q.get("question"):
        problems.append(
            "empty question"
        )

    options = q.get("options")

    if not isinstance(options, dict):
        options = {}

    if sorted(options.keys()) != [
        "A",
        "B",
        "C",
        "D"
    ]:
        problems.append(
            "options must be exactly A, B, C, D"
        )

    for letter, option_text in options.items():

        if not isinstance(option_text, str) or not option_text.strip():

            problems.append(
                f"option {letter} must be non-empty text"
            )

    # The explanation is shown after Submit: a missing one would crash the page
    if not isinstance(q.get("explanation"), str) or not q.get("explanation").strip():

        problems.append(
            "empty explanation"
        )

    answer = q.get("answer")

    if not isinstance(answer, list) or len(answer) == 0:

        problems.append(
            "answer must be a non-empty list"
        )

        answer = []

    seen_letters = []

    for letter in answer:

        if (
            not isinstance(letter, str)
            or letter not in options
        ):
            problems.append(
                f"answer letter {letter} is not an option"
            )

        elif letter in seen_letters:

            problems.append(
                f"answer letter {letter} is repeated"
            )

        seen_letters.append(letter)

    if (
        q_type == "single"
        and len(answer) != 1
    ):
        problems.append(
            "single question must have exactly 1 answer"
        )

    if (
        q_type == "multiple"
        and len(answer) < 2
    ):
        problems.append(
            "multiple question must have 2+ answers"
        )

    if q.get("source") not in allowed_ids:

        problems.append(
            f"unknown source: {q.get('source')}"
        )

    return problems


def is_repeat(
    question,
    old_questions
):

    for old in old_questions:

        ratio = difflib.SequenceMatcher(
            None,
            question.lower(),
            old.lower()
        ).ratio()

        if ratio > 0.8:
            return True

    return False


def generate_quiz(
    query,
    retrieved_chunks,
    res,
    quiz_llm,
    n_questions=N_QUIZ_QUESTIONS,
    avoid_questions=None
):

    style_examples = get_style_examples(
        query,
        res
    )

    prompt = build_quiz_prompt(
        retrieved_chunks,
        style_examples,
        n_questions=n_questions,
        avoid_questions=avoid_questions
    )

    response = quiz_llm.invoke(prompt)

    data = generate.parse_json_loose(response.content)

    if data is None:

        return [], [
            "The LLM did not return valid JSON"
        ]

    if (
        not isinstance(data, dict)
        or not isinstance(
            data.get("questions"),
            list
        )
    ):

        return [], [
            "The JSON does not contain a 'questions' list"
        ]

    allowed_ids = [
        c["id"]
        for c in retrieved_chunks
    ]

    valid_questions = []
    reasons = []

    for i, q in enumerate(
        data["questions"],
        start=1
    ):

        if isinstance(q, dict):

            q["source"] = clean_source(
                q.get("source")
            )

        problems = check_question(
            q,
            allowed_ids
        )

        if (
            not problems
            and avoid_questions
            and is_repeat(
                q["question"],
                avoid_questions
            )
        ):
            problems = [
                "repeats a question from the last quiz"
            ]

        if problems:

            reasons.append(
                f"Dropped question {i}: {problems}"
            )

        else:

            valid_questions.append(q)

    return valid_questions, reasons


def grade_answer(
    chosen,
    answer
):

    return set(chosen) == set(answer)


# =====================================================================
# 4) FLASHCARDS
# =====================================================================

FLASHCARD_JSON_FORMAT = """{
  "flashcards": [
    {
      "point": "...",
      "source": "one of the slide ids above",
      "importance": "high"
    }
  ]
}"""


def build_flashcard_prompt(
    topic,
    retrieved_chunks,
    n_cards,
    difficulty,
    focus,
    include_formulas,
    include_examples
):

    slide_parts = []

    for c in retrieved_chunks:

        slide_parts.append(
            f"[slide id: {c['id']} | "
            f"{c['lecture']} p.{c['page']}]\n"
            f"{c['text']}"
        )

    slides = "\n\n---\n\n".join(
        slide_parts
    )

    formula_rule = (
        "Include important formulas when they appear in the slides."
        if include_formulas
        else "Do NOT include formula-based points."
    )

    example_rule = (
        "Include important examples when they appear in the slides."
        if include_examples
        else "Do NOT include example-based points."
    )

    return f"""You are creating study flashcards for an AI / Machine Learning student.

The student wants flashcards about this topic:

TOPIC:
{topic}

The slides below are the ONLY source of information.

SLIDES:
{slides}

FLASHCARD SETTINGS:

Number of cards:
{n_cards}

Difficulty:
{difficulty}

Information focus:
{focus}

Formula setting:
{formula_rule}

Example setting:
{example_rule}

IMPORTANT RULES:

1. Create exactly {n_cards} flashcards.
2. Each flashcard is NOT a question-and-answer pair. It is a single,
   self-contained piece of important information written as a clear,
   direct statement (a fact, a definition, a key principle, a step, a
   comparison, or a relationship) that the student should remember.
3. Use ONLY information explicitly contained in the provided slides.
4. Do NOT add outside knowledge.
5. Do NOT invent facts, formulas, examples, definitions, or explanations.
6. Prioritize important information such as:
   - definitions
   - key concepts
   - important principles
   - steps or processes
   - comparisons
   - relationships
   - formulas when allowed
   - important examples when allowed
7. Each flashcard should cover ONE main idea, written concisely
   (roughly 1-3 sentences).
8. Keep the wording clear and suitable for the selected difficulty.
9. Each flashcard MUST have a valid source slide id from the provided slides.
10. "importance" must be either "high" or "medium".
11. Avoid generating duplicate or almost-identical points.
12. Return ONLY JSON.

{language_rule()}

JSON FORMAT:

{FLASHCARD_JSON_FORMAT}
"""


def check_flashcard(
    card,
    allowed_ids
):

    if not isinstance(card, dict):
        return [
            "not a JSON object"
        ]

    problems = []

    if not card.get("point"):
        problems.append(
            "empty point"
        )

    if card.get("source") not in allowed_ids:
        problems.append(
            f"unknown source: {card.get('source')}"
        )

    if card.get("importance") not in [
        "high",
        "medium"
    ]:
        problems.append(
            "importance must be high or medium"
        )

    return problems


def generate_flashcards(
    topic,
    retrieved_chunks,
    flashcard_llm,
    n_cards,
    difficulty,
    focus,
    include_formulas,
    include_examples
):

    prompt = build_flashcard_prompt(
        topic=topic,
        retrieved_chunks=retrieved_chunks,
        n_cards=n_cards,
        difficulty=difficulty,
        focus=focus,
        include_formulas=include_formulas,
        include_examples=include_examples,
    )

    response = flashcard_llm.invoke(
        prompt
    )

    data = generate.parse_json_loose(response.content)

    if data is None:

        return [], [
            "The LLM did not return valid JSON."
        ]

    if (
        not isinstance(data, dict)
        or not isinstance(
            data.get("flashcards"),
            list
        )
    ):

        return [], [
            "The JSON does not contain a 'flashcards' list."
        ]

    allowed_ids = [
        c["id"]
        for c in retrieved_chunks
    ]

    valid_cards = []
    reasons = []

    for i, card in enumerate(
        data["flashcards"],
        start=1
    ):

        if isinstance(card, dict):

            card["source"] = clean_source(
                card.get("source")
            )

            card["point"] = (
                str(card.get("point", ""))
                .strip()
            )

        problems = check_flashcard(
            card,
            allowed_ids
        )

        # Check duplicate points
        if not problems:

            for old_card in valid_cards:

                similarity = difflib.SequenceMatcher(
                    None,
                    card["point"].lower(),
                    old_card["point"].lower()
                ).ratio()

                if similarity > 0.8:

                    problems.append(
                        "duplicate or very similar point"
                    )

                    break

        if problems:

            reasons.append(
                f"Dropped flashcard {i}: {problems}"
            )

        else:

            valid_cards.append(card)

    return valid_cards, reasons


def find_flashcard_source(
    card,
    retrieved_chunks
):

    for c in retrieved_chunks:

        if c["id"] == card["source"]:
            return c

    return None


def make_flashcards(
    res,
    flashcard_llm,
    explain_llm=None
):
    """explain_llm is given when the topic was typed on this page
    (not checked yet): then a topic outside the lectures gets no cards."""

    topic = st.session_state.flashcard_topic

    with st.spinner(
        "Searching the lectures and creating your flashcards..."
    ):

        # Retrieve more content than normal explanation
        retrieved_chunks = hybrid_search(
            topic,
            res,
            alpha=ALPHA,
            top_k=FLASHCARD_TOP_K,
            expand_llm=flashcard_llm
        )

        if explain_llm is not None:

            try:
                found = topic_in_lectures(topic, retrieved_chunks, explain_llm)
            except Exception as e:
                return [f"Flashcard generation failed: {e}"]

            if not found:
                st.session_state.flashcards = []
                st.session_state.flashcard_chunks = []
                return [NOT_IN_LECTURES_REASON]

        # Clear the old cards: if this try fails, they must not
        # stay on screen under the new topic
        st.session_state.flashcards = []
        st.session_state.flashcard_chunks = []

        try:

            cards, reasons = generate_flashcards(
                topic=topic,
                retrieved_chunks=retrieved_chunks,
                flashcard_llm=flashcard_llm,
                n_cards=st.session_state.flashcard_count,
                difficulty=st.session_state.flashcard_difficulty,
                focus=st.session_state.flashcard_focus,
                include_formulas=st.session_state.flashcard_formulas,
                include_examples=st.session_state.flashcard_examples,
            )

        except Exception as e:

            cards = []
            reasons = [
                f"Flashcard generation failed: {e}"
            ]

    if not cards:

        return reasons

    st.session_state.flashcards = cards
    st.session_state.flashcard_chunks = retrieved_chunks
    st.session_state.flashcard_index = 0

    try:
        _to_save = []
        for _c in cards:
            _src = find_flashcard_source(_c, retrieved_chunks)
            _to_save.append({
                "point": _c["point"],
                "lecture": _src["lecture"] if _src else "",
                "page": _src["page"] if _src else None,
                "importance": _c.get("importance"),
            })
        _new = store_cards.add_cards(
            st.session_state.get("active_subject"), topic, _to_save
        )
        if _new:
            st.toast(f"{_new} new cards added to Review")
    except Exception:
        pass

    return reasons


def flashcard_source_text(
    card,
    chunks
):

    source = find_flashcard_source(
        card,
        chunks
    )

    if source is None:
        return None

    return source


def show_flashcard():

    cards = st.session_state.flashcards

    if not cards:
        return

    index = st.session_state.flashcard_index

    # Safety
    if index < 0:
        index = 0

    if index >= len(cards):
        index = len(cards) - 1

    st.session_state.flashcard_index = index

    card = cards[index]

    # ---------------------------------------------------------------
    # Progress
    # ---------------------------------------------------------------

    st.markdown(
        f"<div style='text-align:center; font-size:15px; margin-bottom:10px;'>"
        f"Flashcard <b>{index + 1}</b> of <b>{len(cards)}</b>"
        f"</div>",
        unsafe_allow_html=True
    )

    progress = (index + 1) / len(cards)

    st.progress(progress)

    # ---------------------------------------------------------------
    # Key info card
    # ---------------------------------------------------------------

    importance = card.get(
        "importance",
        "medium"
    )

    badge_color = (
        "#e8734a"
        if importance == "high"
        else "#8a8a8a"
    )

    st.markdown(
        f"<div style='display:flex; justify-content:space-between; "
        f"align-items:center; margin-top:20px; margin-bottom:8px;'>"
        f"<span style='font-size:13px; opacity:0.7;'>KEY INFO</span>"
        f"<span style='font-size:11px; font-weight:600; text-transform:uppercase; "
        f"letter-spacing:0.03em; padding:3px 10px; border-radius:999px; "
        f"color:white; background:{badge_color};'>{importance}</span>"
        f"</div>",
        unsafe_allow_html=True
    )

    with st.container(border=True):

        st.markdown(
            f"<div style='font-size:22px; font-weight:600; line-height:1.6;'>"
            f"{html.escape(card['point'])}"
            f"</div>",
            unsafe_allow_html=True
        )

    # ---------------------------------------------------------------
    # Source
    # ---------------------------------------------------------------

    source = flashcard_source_text(
        card,
        st.session_state.flashcard_chunks
    )

    if source:

        st.caption(
            f"Source: {source['lecture']} · "
            f"p.{source['page']}"
        )

    # ---------------------------------------------------------------
    # Navigation
    # ---------------------------------------------------------------

    st.markdown("")

    col1, col2, col3 = st.columns(
        [1, 1, 1]
    )

    with col1:

        if st.button(
            "Previous",
                icon=":material/arrow_back:",
            disabled=(index == 0),
            width="stretch"
        ):

            st.session_state.flashcard_index -= 1
            st.rerun()

    with col2:

        if st.button(
            "Shuffle",
                icon=":material/shuffle:",
            width="stretch"
        ):

            import random

            random.shuffle(
                st.session_state.flashcards
            )

            st.session_state.flashcard_index = 0
            st.rerun()

    with col3:

        if st.button(
            "Next",
                icon=":material/arrow_forward:",
            disabled=(index == len(cards) - 1),
            width="stretch"
        ):

            st.session_state.flashcard_index += 1
            st.rerun()


def render_flashcards_page(
    res,
    flashcard_llm,
    explain_llm,
    n_lectures,
    n_slides
):

    # ---------------------------------------------------------------
    # Header
    # ---------------------------------------------------------------

    st.markdown(
        """
<div class="hero">

  <h1>
    Study With <span class="hl">Flashcards</span>
  </h1>

  <p>
    Choose exactly how you want your flashcards to be generated.
    Every point comes straight from your lecture slides.
  </p>

</div>
""",
        unsafe_allow_html=True
    )

    # ---------------------------------------------------------------
    # Settings
    # ---------------------------------------------------------------

    st.markdown("### Flashcard settings")

    col1, col2, col3 = st.columns(3)

    with col1:

        # A fixed key keeps what the student typed, even after a failed try
        # (with value=..., the box was rebuilt and went back to the old topic)
        if "flashcard_topic_input" not in st.session_state:
            st.session_state.flashcard_topic_input = st.session_state.flashcard_topic

        topic = st.text_input(
            "Topic",
            key="flashcard_topic_input",
            placeholder="e.g. K-means clustering"
        )

        count = st.number_input(
            "Number of flashcards",
            min_value=1,
            max_value=FLASHCARD_MAX_COUNT,
            value=FLASHCARD_DEFAULT_COUNT,
            step=1
        )

    with col2:

        difficulty = st.selectbox(
            "Difficulty",
            [
                "Easy",
                "Medium",
                "Hard",
                "Mixed"
            ],
            index=3
        )

        focus = st.selectbox(
            "Information focus",
            [
                "Core concepts only",
                "Core + supporting concepts"
            ]
        )

    with col3:

        st.caption(
            f"{n_lectures} lectures · "
            f"{n_slides} slides available"
        )

    st.markdown("#### Additional content")

    col1, col2 = st.columns(2)

    with col1:

        include_formulas = st.checkbox(
            "Include formulas",
            value=True
        )

    with col2:

        include_examples = st.checkbox(
            "Include examples",
            value=True
        )

    # ---------------------------------------------------------------
    # Generate
    # ---------------------------------------------------------------

    if st.button(
        "Generate flashcards",
            icon=":material/style:",
        type="primary",
        width="stretch"
    ):

        if not topic.strip():

            st.warning(
                "Please enter a topic first."
            )

        else:

            st.session_state.flashcard_topic = topic.strip()
            st.session_state.flashcard_count = int(count)
            st.session_state.flashcard_difficulty = difficulty
            st.session_state.flashcard_focus = focus
            st.session_state.flashcard_formulas = include_formulas
            st.session_state.flashcard_examples = include_examples

            reasons = make_flashcards(
                res,
                flashcard_llm,
                explain_llm
            )

            if reasons and st.session_state.flashcards:

                with st.expander(
                    "Generation details"
                ):

                    for reason in reasons:
                        st.caption(reason)

            if reasons == [NOT_IN_LECTURES_REASON]:

                st.info(
                    "This topic is not in the lectures, so there are no flashcards for it. "
                    "Try a topic from the course."
                )

            elif not st.session_state.flashcards:

                st.warning(
                    "I couldn't create flashcards from the retrieved lecture content. "
                    "Try a more specific topic."
                )

            else:

                st.rerun()

    # ---------------------------------------------------------------
    # Existing flashcards
    # ---------------------------------------------------------------

    if st.session_state.flashcards:

        st.divider()

        col1, col2 = st.columns(
            [3, 1]
        )

        with col1:

            st.markdown(
                f"### {st.session_state.flashcard_topic}"
            )

            st.caption(
                f"{len(st.session_state.flashcards)} flashcards · "
                f"{st.session_state.flashcard_difficulty}"
            )

        with col2:

            if st.button(
                "Clear cards",
            icon=":material/delete:",
                width="stretch"
            ):

                st.session_state.flashcards = []
                st.session_state.flashcard_chunks = []
                st.session_state.flashcard_index = 0
                st.rerun()

        show_flashcard()


# =====================================================================
# 5) UI helpers
# =====================================================================

def buddy_html():

    image_bytes = (
        ASSETS_DIR / "study_buddy.webp"
    ).read_bytes()

    encoded = base64.b64encode(
        image_bytes
    ).decode()

    return f"""
<div class="buddy">
<img src="data:image/webp;base64,{encoded}" alt="Study buddy">
<div class="thinking">
<span></span>
<span></span>
<span></span>
</div>
</div>
"""


_TAG_RE = re.compile(
    r"\[\s*(?:AI|artificial intelligence|general knowledge|model)"
    r"[^\]]{0,40}\]",
    re.I,
)
_FILLER_RE = re.compile(
    r"(hope this|let me know|feel free|happy to help|don'?t hesitate"
    r"|if you (?:have|want|need)|glad to|اتمنى|أتمنى|يسعدني|لا تتردد"
    r"|لو عايز|لو عندك)",
    re.I,
)
_ENTITY_RE = re.compile(r"&(?:amp;)?(lt|gt|amp|quot|nbsp);")


def clean_answer(text):
    """Deterministic cleanup of the raw model answer.

    Removes bracketed source tags the prompt bans but free models still
    emit ([AI knowledge]), unescapes stray HTML entities, and trims
    closing filler sentences.
    """
    if not text:
        return text
    text = _TAG_RE.sub("", text)
    text = _ENTITY_RE.sub(
        lambda m: {"lt": "<", "gt": ">", "amp": "&", "quot": '"', "nbsp": " "}[
            m.group(1)
        ],
        text,
    )
    lines = text.rstrip().splitlines()
    while lines:
        last = lines[-1].strip().strip("*_# ")
        if not last:
            lines.pop()
            continue
        words = last.split()
        if _FILLER_RE.search(last) and len(words) <= 25:
            lines.pop()
            continue
        break
    return "\n".join(lines).strip()


def highlight_citations(answer):

    return re.sub(
        r"\[([^\[\]]+? p\.\d+)\]",
        r"`\1`",
        answer
    )


def escape_dot_label(text):

    return (
        text
        .replace("\\", "\\\\")
        .replace('"', '\\"')
    )


def build_concept_graph_dot(edges):
    """
    Builds a DOT (graphviz) string for the session's concept map.
    Rendered with st.graphviz_chart, which needs no extra install:
    it draws the graph client-side from this text.
    """

    lines = [
        "digraph G {",
        "rankdir=LR;",
        "bgcolor=transparent;",
        "node [shape=box, style=\"rounded,filled\", "
        "fillcolor=\"#eef2ff\", color=\"#6366f1\", "
        "fontname=\"Helvetica\", fontsize=11];",
        "edge [color=\"#9ca3af\"];",
    ]

    for parent, child in edges:

        p = escape_dot_label(parent)
        c = escape_dot_label(child)

        lines.append(
            f'"{p}" -> "{c}";'
        )

    lines.append("}")

    return "\n".join(lines)


def top_bar(
    n_lectures,
    n_slides
):

    st.markdown(
        f"<div class='topbar'>"
        f"<div class='brand'>"
        f"<span class='logo'>AI</span>"
        f"<span>Study Assistant</span>"
        f"</div>"
        f"<div class='chip'>{n_lectures} lectures · {n_slides} slides</div>"
        f"</div>",
        unsafe_allow_html=True
    )


def task_card(
    title,
    lines,
    floating=False
):

    body = "<br>".join(lines)

    css_class = (
        "task-card floating"
        if floating
        else "task-card"
    )

    st.markdown(
        f"""
<div class="{css_class}">
  <div class="task-title">
    <span>Task</span> {title}
  </div>

  <div class="task-body">
    {body}
  </div>
</div>
""",
        unsafe_allow_html=True
    )


def show_sources(chunks):

    with st.expander(
        f"Slides used ({len(chunks)})"
    ):

        for c in chunks:

            st.markdown(
                f"""
**{c['lecture']} · p.{c['page']}**
<span class='score'>
score {c['score']:.2f}
</span>
""",
                unsafe_allow_html=True
            )

            slide_text = (
                c["text"]
                .split("\n", 1)[-1]
            )

            st.caption(
                slide_text[:500]
            )

            if c.get("source") and st.button(
                "View slide",
                key=f"view_slide_{c['id']}",
                icon=":material/slideshow:",
            ):
                st.session_state.view_slide = {
                    "slug": st.session_state.get("active_subject"),
                    "source": c["source"],
                    "page": c["page"],
                    "label": f"{c['lecture']} - p.{c['page']}",
                }
                st.rerun()

    vs = st.session_state.get("view_slide")
    if vs:
        try:
            _png = slides.render_slide(vs["slug"], vs["source"], vs["page"])
        except slides.SlideError as e:
            st.warning(str(e))
            st.session_state.view_slide = None
        else:
            with st.container(border=True):
                st.markdown(f"**{vs['label']}**")
                st.image(str(_png), width="stretch")
                if st.button("Close slide preview", key="close_view_slide"):
                    st.session_state.view_slide = None
                    st.rerun()


def question_title(
    number,
    q,
    mark=""
):

    if q["type"] == "single":

        badge = (
            "<span class='qtype single'>"
            "Single choice · pick 1"
            "</span>"
        )

    else:

        badge = (
            "<span class='qtype multiple'>"
            "Multi choice · select all that apply"
            "</span>"
        )

    st.markdown(
        f"<div class='qtitle'>{badge}"
        f"<div style='margin-top:10px;'>{mark} "
        f"<b>Q{number}. {html.escape(q['question'])}</b>"
        f"</div></div>",
        unsafe_allow_html=True
    )


def option_row(
    letter,
    text,
    css_class,
    tag
):

    tag_html = (
        f"<span class='opt-tag'>{tag}</span>"
        if tag
        else ""
    )

    return (
        f"<div class='opt {css_class}'>"
        f"<b>{letter}.</b> "
        f"{html.escape(text)}"
        f"{tag_html}"
        f"</div>"
    )


def show_answer_review(
    q,
    chosen
):

    rows = []

    for letter, text in q["options"].items():

        is_right = (
            letter in q["answer"]
        )

        is_chosen = (
            letter in chosen
        )

        if is_right and is_chosen:

            rows.append(
                option_row(
                    letter,
                    text,
                    "right",
                    "✓ Your answer"
                )
            )

        elif is_chosen:

            rows.append(
                option_row(
                    letter,
                    text,
                    "wrong",
                    "✗ Your answer"
                )
            )

        elif is_right:

            rows.append(
                option_row(
                    letter,
                    text,
                    "right missed",
                    "✓ Correct answer"
                )
            )

        else:

            rows.append(
                option_row(
                    letter,
                    text,
                    "",
                    ""
                )
            )

    st.markdown(
        "".join(rows),
        unsafe_allow_html=True
    )


def make_new_quiz_for_topic(
    res,
    quiz_llm
):

    quiz = []
    all_reasons = []

    n_questions = st.session_state.quiz_count

    with st.spinner(
        "Writing questions from these slides..."
    ):

        for attempt in [1, 2]:

            avoid = list(
                st.session_state.quiz_previous_questions
            )

            # Never repeat a question the student has already met,
            # in any earlier session (stored in the question bank).
            try:
                avoid += [
                    r["question"]
                    for r in qbank.questions(
                        st.session_state.get("active_subject"),
                        st.session_state.get("quiz_topic") or None,
                        limit=50,
                    )
                ]
            except Exception:
                pass

            for q in quiz:

                avoid.append(
                    q["question"]
                )

            try:

                new_questions, reasons = generate_quiz(
                    st.session_state.quiz_topic,
                    st.session_state.quiz_chunks,
                    res,
                    quiz_llm,
                    n_questions=n_questions,
                    avoid_questions=avoid
                )

            except Exception as e:

                new_questions = []

                reasons = [
                    f"Quiz generation failed: {e}"
                ]

            for reason in reasons:

                all_reasons.append(
                    f"Try {attempt}: {reason}"
                )

                print(
                    f"Try {attempt}: {reason}"
                )

            for q in new_questions:

                if len(quiz) < n_questions:

                    quiz.append(q)

            if len(quiz) >= n_questions:
                break

    if not quiz:

        return all_reasons

    for q in quiz:

        st.session_state.quiz_previous_questions.append(
            q["question"]
        )

    st.session_state.quiz = quiz
    st.session_state.quiz_round += 1
    st.session_state.quiz_submitted = False
    st.session_state.quiz_chosen = {}

    return []


def make_more_questions(
    res,
    quiz_llm
):
    """Append a fresh batch to the current quiz (unlimited drilling)."""

    existing = list(
        st.session_state.quiz
    )

    st.session_state.quiz = []

    reasons = make_new_quiz_for_topic(
        res,
        quiz_llm
    )

    if reasons:

        st.session_state.quiz = existing
        return reasons

    st.session_state.quiz = (
        existing + st.session_state.quiz
    )

    return []


def make_quiz(
    res,
    quiz_llm,
    explain_llm=None
):
    """explain_llm is given when the topic was typed on this page
    (not checked yet): then a topic outside the lectures gets no quiz."""

    topic = st.session_state.quiz_topic

    with st.spinner(
        "Searching the lectures..."
    ):

        chunks = hybrid_search(
            topic,
            res,
            alpha=ALPHA,
            top_k=QUIZ_TOP_K,
            expand_llm=quiz_llm
        )

        if explain_llm is not None:

            try:
                found = topic_in_lectures(topic, chunks, explain_llm)
            except Exception as e:
                return [f"Quiz generation failed: {e}"]

            if not found:
                st.session_state.quiz = []
                st.session_state.quiz_chunks = []
                st.session_state.quiz_submitted = False
                return [NOT_IN_LECTURES_REASON]

    # Clear the old quiz: if this one fails, the old questions must not
    # stay on screen under the new topic
    st.session_state.quiz = []
    st.session_state.quiz_submitted = False
    st.session_state.quiz_chunks = chunks
    st.session_state.quiz_previous_questions = []

    return make_new_quiz_for_topic(
        res,
        quiz_llm
    )


def show_quiz_error(
    reasons
):

    st.warning(
        "Could not generate a quiz this time. Please click again."
    )

    with st.expander(
        "Why? (details)"
    ):

        for reason in reasons:
            st.caption(reason)


def find_chunk_in(
    chunks,
    chunk_id
):

    for c in chunks:

        if c["id"] == chunk_id:
            return c

    return None


# =====================================================================
# 12d) TUTOR PAGE
# =====================================================================

TUTOR_DEFAULTS = {
    "tutor_log": [],
    "tutor_index": 0,
    "tutor_tries": 0,
    "tutor_question": "",
    "tutor_weak": [],
    "tutor_done": False,
    "tutor_started": False,
}

TUTOR_MODES = ["بالترتيب", "الضعيف بس", "مراجعة مختلطة"]

TUTOR_LANGS = ["عربي", "إنجليزي", "زي إعدادات التطبيق"]


def _tutor_language_rule():
    """One language for the whole session: explanation, question, grading."""

    pick = st.session_state.get("tutor_lang") or TUTOR_LANGS[0]

    if pick == "إنجليزي":
        return "Write everything in English."

    if pick == "زي إعدادات التطبيق":
        return language_rule()

    return (
        "Write everything in Arabic. Keep technical terms, formulas and "
        "product names in English. Use clear, simple Arabic a student can "
        "read fast, and never switch to English mid-sentence."
    )


def _tutor_llm_text(llm, prompt):
    """One plain-text reply from the model, or "" if the call failed."""

    try:
        reply = llm.invoke(prompt)
    except Exception:
        return ""

    return (getattr(reply, "content", "") or "").strip()


def _tutor_pick_question(text):
    """The question the tutor ended its message with, without the label."""

    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]

    if not lines:
        return ""

    last = lines[-1]

    for prefix in ("سؤال:", "سؤال :", "Question:", "question:"):

        if last.startswith(prefix):
            return last[len(prefix):].strip()

    return ""


def _tutor_reset():
    for key, value in TUTOR_DEFAULTS.items():
        st.session_state[key] = (
            list(value) if isinstance(value, list) else value
        )


def _tutor_finish(explain_llm):
    """Close the session with what still needs another pass."""

    st.session_state.tutor_done = True

    closing = _tutor_llm_text(
        explain_llm,
        tutor.summary_prompt(
            st.session_state.tutor_weak,
            _tutor_language_rule(),
        ),
    )

    st.session_state.tutor_log.append(
        {
            "role": "tutor",
            "text": closing or "خلصت. راجع السلايدات اللي فوق.",
        }
    )


def _tutor_advance(explain_llm, pool):
    """Move to the next slide, or close the session at the end."""

    st.session_state.tutor_index += 1
    st.session_state.tutor_tries = 0

    if st.session_state.tutor_index >= len(pool):
        _tutor_finish(explain_llm)
    else:
        _tutor_ask(explain_llm, pool, mode="normal")


def _tutor_ask(explain_llm, pool, mode="normal"):
    """Explain the current slide and ask one question about it.

    A slide the model marks as [SKIP] is a title page or course admin, so it
    is passed over without a word and the session starts on real content.
    """

    for _attempt in range(4):

        if st.session_state.tutor_index >= len(pool):
            _tutor_finish(explain_llm)
            return

        chunk = pool[st.session_state.tutor_index]

        text = _tutor_llm_text(
            explain_llm,
            tutor.lesson_prompt(chunk, _tutor_language_rule(), mode=mode),
        )

        if tutor.is_skip(text):
            st.session_state.tutor_index += 1
            st.session_state.tutor_tries = 0
            continue

        if not text:
            text = (
                "مش قادر أشرح السلايد دي دلوقتي. جرّب تاني، أو غيّر الموديل "
                "من الإعدادات."
            )

        st.session_state.tutor_question = _tutor_pick_question(text)

        st.session_state.tutor_log.append({"role": "tutor", "text": text})

        return

    st.session_state.tutor_log.append(
        {
            "role": "tutor",
            "text": "مش لاقي محتوى أشرحه في الجزء ده. جرّب محاضرة تانية.",
        }
    )


def _tutor_note(lecture, page, question, landed):
    """Remember this slide for the next session."""

    slug = st.session_state.get("active_subject")

    if not slug:
        return

    data = study_progress.load(library.data_dir(), slug)

    if landed:
        study_progress.mark_done(data, lecture, page)
    else:
        study_progress.add_weak(
            data,
            lecture,
            page,
            question,
            time.strftime("%Y-%m-%d %H:%M"),
        )

    study_progress.save(library.data_dir(), slug, data)


def render_tutor_page(res, explain_llm):

    st.markdown(
        """
        <div class="hero">
          <h1>
            Study With A <span class="hl">Tutor</span>
          </h1>

          <p>
            It explains one slide, asks you a question, grades your own
            words, and remembers what you got wrong.
          </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    index = res.get("user_index")

    if index is None:
        render_empty_state(
            ":material/school:",
            "No slides yet",
            "Add your PDFs in My Library first, then come back.",
        )
        return

    for key, value in TUTOR_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = (
                list(value) if isinstance(value, list) else value
            )

    all_chunks = tutor.usable_chunks(index)

    if not all_chunks:
        render_empty_state(
            ":material/school:",
            "No slides to teach",
            "Your PDFs have no readable text yet.",
        )
        return

    slug = st.session_state.get("active_subject")
    saved = study_progress.load(library.data_dir(), slug)

    lecture_names = []

    for chunk in all_chunks:
        if chunk["lecture"] not in lecture_names:
            lecture_names.append(chunk["lecture"])

    with st.sidebar:

        st.markdown("---")
        st.markdown("### Tutor")

        lecture_options = ["(كل المحاضرات)"] + lecture_names

        if st.session_state.get("tutor_lecture") not in lecture_options:
            st.session_state["tutor_lecture"] = lecture_options[0]

        picked = st.selectbox(
            "Lecture",
            lecture_options,
            key="tutor_lecture",
        )

        if st.session_state.get("tutor_mode") not in TUTOR_MODES:
            st.session_state["tutor_mode"] = TUTOR_MODES[0]

        mode = st.selectbox(
            "نمط المذاكرة",
            TUTOR_MODES,
            key="tutor_mode",
        )

        if st.session_state.get("tutor_lang") not in TUTOR_LANGS:
            st.session_state["tutor_lang"] = TUTOR_LANGS[0]

        st.selectbox(
            "لغة الشرح",
            TUTOR_LANGS,
            key="tutor_lang",
        )

        only_lecture = None if picked.startswith("(") else picked

        if mode == "الضعيف بس":

            pool = study_progress.weak_chunks(index, saved, only_lecture)

        elif mode == "مراجعة مختلطة":

            pool = study_progress.weak_chunks(index, saved, None)
            random.shuffle(pool)

        else:

            pool = tutor.usable_chunks(index, only_lecture)

        pool_key = f"{picked}|{mode}"

        if st.button(
            "ابدأ من الأول",
            icon=":material/restart_alt:",
            width="stretch",
        ):
            _tutor_reset()
            st.session_state["tutor_pool_key"] = pool_key
            st.rerun()

        if st.session_state.tutor_started and pool:

            done = min(st.session_state.tutor_index, len(pool))

            st.progress(
                done / len(pool),
                text=tutor.progress_line(done, len(pool)),
            )

        if saved["weak"]:
            st.caption(f"سلايدات ضعيفة محفوظة: {len(saved['weak'])}")

    if not pool:

        if mode == "بالترتيب":
            return

        render_empty_state(
            ":material/emoji_events:",
            "مفيش ضعيف محفوظ",
            "ذاكر بالترتيب الأول، والسلايدات اللي تغلط فيها هتتحفظ هنا لوحدها.",
        )
        return

    if st.session_state.get("tutor_pool_key") != pool_key:
        st.session_state["tutor_pool_key"] = pool_key
        _tutor_reset()

    total = len(pool)

    if not st.session_state.tutor_started:

        st.markdown(
            "هيبدأ بسلايد، يشرحها، ويسألك سؤال عليها. "
            "اكتب إجابتك بكلامك، وهو هيقولك الناقص، والسلايد اللي تغلط فيها بتتحفظ."
        )

        if st.button(
            "ابدأ",
            type="primary",
            icon=":material/play_arrow:",
        ):
            _tutor_reset()
            st.session_state.tutor_started = True
            _tutor_ask(explain_llm, pool, mode="normal")
            st.rerun()

        return

    answer = None

    if not st.session_state.tutor_done:
        answer = st.chat_input("اكتب إجابتك هنا...")

    if answer:

        chunk = pool[min(st.session_state.tutor_index, total - 1)]

        st.session_state.tutor_log.append(
            {"role": "student", "text": answer}
        )

        grade_text = _tutor_llm_text(
            explain_llm,
            tutor.grade_prompt(
                chunk,
                st.session_state.tutor_question,
                answer,
                _tutor_language_rule(),
            ),
        )

        verdict, feedback = tutor.parse_grade(grade_text)

        if not feedback:
            feedback = "مقدرتش أصحح الإجابة دي. جرّب تاني."

        st.session_state.tutor_log.append(
            {"role": "tutor", "text": feedback}
        )

        action = tutor.next_state(
            verdict,
            st.session_state.tutor_tries,
        )

        if action == "retry":

            st.session_state.tutor_tries += 1
            st.session_state.tutor_weak.append(
                {
                    "lecture": chunk["lecture"],
                    "page": chunk["page"],
                    "question": st.session_state.tutor_question,
                }
            )
            _tutor_note(
                chunk["lecture"],
                chunk["page"],
                st.session_state.tutor_question,
                landed=False,
            )
            _tutor_ask(explain_llm, pool, mode="simpler")

        else:

            if verdict == "GOOD":
                _tutor_note(
                    chunk["lecture"],
                    chunk["page"],
                    st.session_state.tutor_question,
                    landed=True,
                )

            _tutor_advance(explain_llm, pool)

    for message in st.session_state.tutor_log:

        with st.chat_message(
            "assistant" if message["role"] == "tutor" else "user"
        ):
            st.markdown(
                generate.fix_math(
                    highlight_citations(message["text"])
                )
            )

    if st.session_state.tutor_done:

        st.success("خلصت المحاضرة.", icon=":material/check_circle:")

        if st.button(
            "ابدأ من الأول",
            icon=":material/restart_alt:",
        ):
            _tutor_reset()
            st.rerun()

    else:

        col1, col2, col3 = st.columns(3)

        with col1:

            if st.button(
                "اشرحها أبسط",
                icon=":material/child_care:",
                width="stretch",
            ):
                _tutor_ask(explain_llm, pool, mode="simpler")
                st.rerun()

        with col2:

            if st.button(
                "اشرحها أعمق",
                icon=":material/unfold_more:",
                width="stretch",
            ):
                _tutor_ask(explain_llm, pool, mode="deeper")
                st.rerun()

        with col3:

            if st.button(
                "عدّي السلايد",
                icon=":material/skip_next:",
                width="stretch",
            ):
                _tutor_advance(explain_llm, pool)
                st.rerun()


# =====================================================================
# 12f) RECORDINGS PAGE
# =====================================================================

def _recording_dir(slug):
    folder = library.data_dir() / slug / "recordings"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _groq_key():
    """The Groq key, from the app, st.secrets or .env."""

    provider, _model, _key, _note = current_llm_config()

    if provider.startswith("Groq"):

        typed = st.session_state.get("llm_key")

        if typed:
            return typed

    return _secret("GROQ_API_KEY")


def _write_up(explain_llm, kind, transcript):
    """Turn a transcript into a script or notes, in parts if it is long."""

    parts = recording.split_for_llm(transcript)

    if not parts:
        return ""

    pieces = []

    for number, part in enumerate(parts, start=1):

        piece = _tutor_llm_text(
            explain_llm,
            recording.part_prompt(
                kind, part, number, len(parts), language_rule()
            ),
        )

        if piece:
            pieces.append(piece)

    if not pieces:
        return ""

    if len(pieces) == 1:
        return pieces[0]

    return _tutor_llm_text(
        explain_llm,
        recording.merge_prompt(kind, pieces, language_rule()),
    )


def render_recordings_page(res, explain_llm):

    st.markdown(
        """
        <div class="hero">
          <h1>
            Lecture <span class="hl">Recordings</span>
          </h1>

          <p>
            Drop the audio of a lecture. It writes the transcript, a script
            and study notes, and adds all three to this subject.
          </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    slug = st.session_state.get("active_subject")

    if not slug:
        render_empty_state(
            ":material/mic:",
            "Pick a subject first",
            "Open My Library, choose the subject, then come back here.",
        )
        return

    if explain_llm is None:
        show_key_needed()
        return

    key = _groq_key()

    if not key:
        st.warning(
            "التفريغ محتاج مفتاح Groq. حطه في الإعدادات، وهو مجاني.",
            icon=":material/key:",
        )

    uploaded = st.file_uploader(
        "تسجيل المحاضرة",
        type=[ext.lstrip(".") for ext in recording.AUDIO_EXTS],
        help=f"الحد {recording.MAX_AUDIO_MB} ميجا للملف.",
    )

    default_lecture = ""

    if uploaded is not None:
        default_lecture = Path(uploaded.name).stem.replace("_", " ").strip()

    lecture = st.text_input(
        "اسم المحاضرة",
        value=default_lecture,
        key="rec_lecture",
    )

    write_up = st.checkbox(
        "طلع اسكريبت وملاحظات بعد التفريغ",
        value=True,
        key="rec_write_up",
    )

    start = st.button(
        "ابدأ",
        type="primary",
        icon=":material/play_arrow:",
        disabled=(uploaded is None or not key),
    )

    if start and uploaded is not None:

        data = uploaded.getvalue()
        name = Path(uploaded.name).name
        stem = Path(name).stem
        lecture = (lecture or stem).strip()

        with st.spinner("بفرّغ التسجيل..."):

            try:
                result = recording.transcribe(data, name, key)
            except recording.RecordingError as exc:
                st.error(str(exc))
                return
            except Exception as exc:
                st.error(f"حصل خطأ في التفريغ: {exc}")
                return

        chunks = recording.transcript_chunks(
            result["segments"], lecture, name, stem
        )

        with st.spinner("بضيف النص على محتوى المحاضرة..."):

            try:
                library.add_recording(
                    slug, name, lecture, chunks, encode_for_library
                )
            except Exception as exc:
                st.error(f"مش قادر أضيف النص للموضوع: {exc}")
                return

        script = ""
        notes = ""

        if write_up:

            with st.spinner("بكتب الاسكريبت..."):
                script = _write_up(explain_llm, "script", result["text"])

            with st.spinner("بكتب الملاحظات..."):
                notes = _write_up(explain_llm, "notes", result["text"])

            extra = []

            if script:
                extra += recording.text_chunks(
                    script, f"{lecture} · اسكريبت", name, stem, "script"
                )

            if notes:
                extra += recording.text_chunks(
                    notes, f"{lecture} · ملاحظات", name, stem, "notes"
                )

            if extra:

                with st.spinner("بضيف الاسكريبت والملاحظات..."):

                    try:
                        library.add_recording(
                            slug, name, lecture, extra, encode_for_library
                        )
                    except Exception as exc:
                        st.warning(f"النص اتسجل، بس الاسكريبت ما اتضافش: {exc}")

        payload = {
            "file": name,
            "lecture": lecture,
            "added": time.strftime("%Y-%m-%d %H:%M"),
            "duration": result["duration"],
            "segments": result["segments"],
            "transcript": result["text"],
            "script": script,
            "notes": notes,
        }

        try:
            with open(_recording_dir(slug) / f"{stem}.json", "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
        except OSError:
            pass

        st.session_state["rec_last"] = payload
        st.success("خلص. النص والاسكريبت والملاحظات بقوا جزء من المحاضرة.")

    payload = st.session_state.get("rec_last")

    if payload:

        st.markdown("---")

        st.caption(
            f"{payload['lecture']} · {recording.minute_label(payload['duration'])}"
        )

        tabs = st.tabs(["الملاحظات", "الاسكريبت", "النص"])

        with tabs[0]:

            if payload.get("notes"):
                st.markdown(generate.fix_math(payload["notes"]))
                st.download_button(
                    "نزّل الملاحظات",
                    payload["notes"],
                    file_name=f"{payload['lecture']}-notes.md",
                    mime="text/markdown",
                    icon=":material/download:",
                )
            else:
                st.caption("مفيش ملاحظات.")

        with tabs[1]:

            if payload.get("script"):
                st.markdown(generate.fix_math(payload["script"]))
                st.download_button(
                    "نزّل الاسكريبت",
                    payload["script"],
                    file_name=f"{payload['lecture']}-script.md",
                    mime="text/markdown",
                    icon=":material/download:",
                )
            else:
                st.caption("مفيش اسكريبت.")

        with tabs[2]:

            st.markdown(payload.get("transcript", ""))
            st.download_button(
                "نزّل النص",
                payload.get("transcript", ""),
                file_name=f"{payload['lecture']}-transcript.txt",
                mime="text/plain",
                icon=":material/download:",
            )


# =====================================================================
# 12h) SCAN PAGE
# =====================================================================

OCR_MODEL = "gemini-3.8-flash"
OCR_PROVIDER = "Google Gemini (free)"


def _vision_llm():
    """A model that can read an image. Returns (llm, error_message)."""

    info = llm_providers.PROVIDERS.get(OCR_PROVIDER)

    if not info:
        return None, "موديل الصور مش متاح في الإعدادات."

    key = None
    provider, _model, typed, _note = current_llm_config()

    if provider.startswith("Google") and typed:
        key = typed

    if not key:
        key = _secret(info["key_name"])

    if not key:
        return None, (
            "قراءة الصور محتاجة مفتاح Gemini، وهو مجاني: "
            "aistudio.google.com/apikey ثم حطه في الإعدادات."
        )

    try:
        return llm_providers.make_llm(OCR_PROVIDER, OCR_MODEL, key), None
    except Exception as exc:
        return None, f"مش قادر أجهز موديل الصور: {exc}"


def _ocr_page(llm, png_bytes):
    """Text of one page image, or ("", error)."""

    try:
        reply = llm.invoke(scan.image_message(png_bytes))
    except Exception as exc:
        return "", f"فشل قراءة صفحة: {exc}"

    return (getattr(reply, "content", "") or "").strip(), None


def render_scan_page(res, explain_llm):

    st.markdown(
        """
        <div class="hero">
          <h1>
            Read <span class="hl">Handwriting</span>
          </h1>

          <p>
            A photo of a page or a scanned PDF becomes text, Arabic and
            English, and joins the subject you are studying.
          </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    slug = st.session_state.get("active_subject")

    if not slug:
        render_empty_state(
            ":material/document_scanner:",
            "Pick a subject first",
            "Open My Library, choose the subject, then come back here.",
        )
        return

    llm, problem = _vision_llm()

    if problem:
        st.warning(problem, icon=":material/key:")

    uploaded = st.file_uploader(
        "صورة أو PDF ممسوح",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
    )

    default_name = ""

    if uploaded is not None:
        default_name = Path(uploaded.name).stem.replace("_", " ").strip()

    lecture = st.text_input(
        "اسم المحاضرة أو الورقة",
        value=default_name,
        key="scan_lecture",
    )

    read_now = st.button(
        "اقرأ الصفحات",
        type="primary",
        icon=":material/document_scanner:",
        disabled=(uploaded is None or llm is None),
    )

    if read_now and uploaded is not None:

        data = uploaded.getvalue()
        name = Path(uploaded.name).name

        if scan.is_pdf(name, data):

            try:
                pages = scan.pdf_pages_to_png(data)
            except scan.ScanError as exc:
                st.error(str(exc))
                return

        else:

            pages = [data]

        texts = []
        problems = []

        with st.spinner(f"بقرا {len(pages)} صفحة..."):

            for number, png in enumerate(pages, start=1):

                text, error = _ocr_page(llm, png)

                if error:
                    problems.append(f"صفحة {number}: {error}")

                texts.append(text)

        if problems:
            st.warning(" / ".join(problems[:3]))

        st.session_state["scan_pages"] = texts
        st.session_state["scan_name"] = name
        st.session_state["scan_lecture_name"] = lecture or Path(name).stem

    texts = st.session_state.get("scan_pages")

    if texts:

        st.markdown("---")
        st.markdown("راجع النص وصحح الكلمات الناقصة قبل ما يتحفظ.")

        edited = []

        for number, text in enumerate(texts, start=1):

            edited.append(
                st.text_area(
                    f"صفحة {number}",
                    value=text,
                    height=180,
                    key=f"scan_page_{number}",
                )
            )

        if st.button(
            "أضف للمحتوى",
            type="primary",
            icon=":material/library_add:",
        ):

            name = st.session_state.get("scan_name", "scan")
            title = st.session_state.get("scan_lecture_name", "scan")
            stem = Path(name).stem

            chunks = scan.pages_to_chunks(edited, title, name, stem)

            if not chunks:
                st.warning("مفيش نص كفاية في الصفحات دي.")
                return

            try:
                library.add_recording(
                    slug, name, title, chunks, encode_for_library
                )
            except Exception as exc:
                st.error(f"مش قادر أضيف الصفحات: {exc}")
                return

            st.success(f"اتضاف {len(chunks)} صفحة لمحتوى الموضوع.")
            st.session_state.pop("scan_pages", None)


# =====================================================================
# 12j) SOURCES PAGE
# =====================================================================

def render_sources_page(res, explain_llm):

    st.markdown(
        """
        <div class="hero">
          <h1>
            Study <span class="hl">Sources</span>
          </h1>

          <p>
            The same topic, explained by the sites that teach it properly,
            not by whatever comes first in a search.
          </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    default_topic = (
        st.session_state.get("tutor_question")
        or st.session_state.get("question")
        or ""
    )

    topic = st.text_input(
        "الموضوع",
        value=default_topic,
        key="sources_topic",
        placeholder="مثال: gradient descent",
    )

    categories = ["(تلقائي)"] + list(sources.TRUSTED.keys())

    if st.session_state.get("sources_category") not in categories:
        st.session_state["sources_category"] = categories[0]

    picked = st.selectbox(
        "نوع المحتوى",
        categories,
        key="sources_category",
        help="سيبها تلقائي وهو هيختار المواقع المناسبة للموضوع.",
    )

    category = None if picked == categories[0] else picked

    guess = category or sources.detect_category(topic)

    st.caption("هيدوّر في: " + "، ".join(sources.domains_for(guess)))

    if st.button(
        "هات مصادر",
        type="primary",
        icon=":material/public:",
        disabled=not topic.strip(),
    ):

        with st.spinner("بدوّر في المواقع الموثوقة..."):

            found = sources.study_links(topic, category)

        st.session_state["sources_links"] = found

    found = st.session_state.get("sources_links")

    if not found:
        return

    if found.get("error"):
        st.info(found["error"], icon=":material/info:")
        return

    st.markdown("---")

    for link in found["links"]:

        st.markdown(f"**{link['title']}**")

        if link.get("summary"):
            st.caption(link["summary"])

        st.link_button(
            link["domain"],
            link["url"],
            icon=":material/open_in_new:",
        )


# =====================================================================
# 12l) HEALTH PAGE
# =====================================================================

def _health_row(rows, name, ok, detail=""):
    rows.append({"name": name, "ok": bool(ok), "detail": str(detail)[:200]})


def render_health_page(res, explain_llm):

    st.markdown(
        """
        <div class="hero">
          <h1>
            Check <span class="hl">Everything</span>
          </h1>

          <p>
            One page that tries every part of the app and says what works
            and what does not.
          </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if not st.button(
        "شغّل الفحص",
        type="primary",
        icon=":material/play_arrow:",
    ):

        st.caption(
            "بيختبر الموديل، الفهرس، ومفاتيح Groq و Tavily و Gemini. "
            "بياخد حوالي 15 ثانية."
        )
        return

    rows = []

    # ---- the search model ----
    try:
        model = res.get("dense_model")
        dim = model.get_sentence_embedding_dimension()
        _health_row(rows, "موديل البحث", True, f"شغال، {dim} بعد")
    except Exception as exc:
        _health_row(rows, "موديل البحث", False, exc)

    # ---- the index ----
    index = res.get("user_index")

    if index is None:
        _health_row(rows, "فهرس المحاضرات", False, "مفيش مادة مختارة أو مفيهاش سلايدات")
    else:
        lectures = {c["lecture"] for c in index["chunks"]}
        _health_row(
            rows,
            "فهرس المحاضرات",
            True,
            f"{len(index['chunks'])} جزء في {len(lectures)} محاضرة",
        )

    # ---- the reranker ----
    try:
        _health_row(
            rows,
            "إعادة الترتيب (reranker)",
            res.get("reranker") is not None,
            "شغال" if res.get("reranker") is not None else "مقفول من الإعدادات أو مش متحمل",
        )
    except Exception as exc:
        _health_row(rows, "إعادة الترتيب (reranker)", False, exc)

    # ---- the language model ----
    provider, model_name, key, note = current_llm_config()

    if not key:
        _health_row(rows, "موديل الشرح", False, "مفيش مفتاح")
    elif explain_llm is None:
        _health_row(rows, "موديل الشرح", False, "الموديل مش متحمل")
    else:
        try:
            reply = explain_llm.invoke("Reply with the single word: OK")
            text = (getattr(reply, "content", "") or "").strip()
            _health_row(rows, "موديل الشرح", "OK" in text.upper(), f"{provider} · {model_name} · {text[:40]}")
        except Exception as exc:
            _health_row(rows, "موديل الشرح", False, f"{provider} · {exc}")

    # ---- keys ----
    _health_row(
        rows,
        "مفتاح Groq (التفريغ)",
        bool(_groq_key()),
        "موجود" if _groq_key() else "ناقص، التفريغ مش هيشتغل",
    )

    gemini_key = _secret("GEMINI_API_KEY")
    _health_row(
        rows,
        "مفتاح Gemini (قراءة الصور)",
        bool(gemini_key),
        "موجود" if gemini_key else "ناقص، صفحة Scan مش هتشتغل",
    )

    _health_row(
        rows,
        "مفتاح Tavily (البحث)",
        bool(_secret("TAVILY_API_KEY")),
        "موجود" if _secret("TAVILY_API_KEY") else "ناقص، صفحة Sources مش هتشتغل",
    )

    # ---- web search, live ----
    try:
        probe = sources.study_links("what is a variable", None, 2)
        _health_row(
            rows,
            "البحث في المواقع الموثوقة",
            not probe.get("error"),
            probe.get("error") or f"{len(probe['links'])} نتيجة",
        )
    except Exception as exc:
        _health_row(rows, "البحث في المواقع الموثوقة", False, exc)

    # ---- writing to disk ----
    try:
        slug = st.session_state.get("active_subject")
        if slug:
            study_progress.save(library.data_dir(), slug, study_progress.load(library.data_dir(), slug))
            _health_row(rows, "الكتابة على القرص", True, "شغالة")
        else:
            _health_row(rows, "الكتابة على القرص", True, "مفيش مادة مختارة، اتخطى")
    except Exception as exc:
        _health_row(rows, "الكتابة على القرص", False, exc)

    # ---- report ----
    st.markdown("---")

    for row in rows:

        line = f"**{row['name']}**: {row['detail']}"

        if row["ok"]:
            st.success(line, icon=":material/check_circle:")
        else:
            st.error(line, icon=":material/cancel:")

    ok_count = sum(1 for row in rows if row["ok"])

    st.markdown(f"**{ok_count} من {len(rows)}** شغال.")

    report = "\n".join(
        f"{'OK  ' if row['ok'] else 'FAIL'} | {row['name']} | {row['detail']}"
        for row in rows
    )

    st.download_button(
        "نزّل التقرير",
        report,
        file_name="health-report.txt",
        mime="text/plain",
        icon=":material/download:",
    )

    with st.expander("انسخ التقرير من هنا"):
        st.code(report, language="text")

def render_quiz_page(
    res,
    quiz_llm,
    explain_llm,
    n_lectures,
    n_slides
):

    # ---------------------------------------------------------------
    # Header
    # ---------------------------------------------------------------

    st.markdown(
        """
        <div class="hero">
          <h1>
            Test Yourself With <span class="hl">Quizzes</span>
          </h1>

          <p>
            Pick a topic and get multiple-choice questions,
            written only from your lecture slides.
          </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ---------------------------------------------------------------
    # Settings
    # ---------------------------------------------------------------

    st.markdown("### Quiz settings")

    col1, col2 = st.columns(2)

    with col1:

        # A fixed key keeps what the student typed, even after a failed try
        # (with value=..., the box was rebuilt and went back to the old topic)
        if "quiz_topic_input" not in st.session_state:
            st.session_state.quiz_topic_input = st.session_state.quiz_topic

        topic = st.text_input(
            "Topic",
            key="quiz_topic_input",
            placeholder="e.g. K-means clustering"
        )

    with col2:

        count = st.number_input(
            "Number of questions",
            min_value=1,
            max_value=QUIZ_MAX_COUNT,
            value=st.session_state.quiz_count,
            step=1
        )

    if st.button(
        "Generate quiz",
            icon=":material/quiz:",
        type="primary",
        width="stretch"
    ):

        if not topic.strip():

            st.warning(
                "Please enter a topic first."
            )

        else:

            st.session_state.quiz_topic = topic.strip()
            st.session_state.quiz_count = int(count)

            reasons = make_quiz(
                res,
                quiz_llm,
                explain_llm
            )

            if reasons and st.session_state.quiz:

                with st.expander(
                    "Generation details"
                ):

                    for reason in reasons:
                        st.caption(reason)

            if reasons == [NOT_IN_LECTURES_REASON]:

                st.info(
                    "This topic is not in the lectures, so there is no quiz for it. "
                    "Try a topic from the course."
                )

            elif not st.session_state.quiz:

                st.warning(
                    "I couldn't create a quiz from the retrieved lecture content. "
                    "Try a more specific topic."
                )

            else:

                st.rerun()

    if not st.session_state.quiz:

        st.caption(
            f"{n_lectures} lectures · "
            f"{n_slides} slides available"
        )

        return

    st.divider()

    # ---------------------------------------------------------------
    # Quiz header + clear
    # ---------------------------------------------------------------

    col1, col2 = st.columns(
        [3, 1]
    )

    with col1:

        st.markdown(
            f"### {st.session_state.quiz_topic}"
        )

        lecture_names = []

        for c in st.session_state.quiz_chunks:

            if c["lecture"] not in lecture_names:

                lecture_names.append(
                    c["lecture"]
                )

        st.caption(
            f"{len(st.session_state.quiz)} questions · "
            "From: " + ", ".join(lecture_names)
        )

    with col2:

        if st.button(
            "Clear quiz",
            icon=":material/delete:",
            width="stretch"
        ):

            st.session_state.quiz = []
            st.session_state.quiz_chunks = []
            st.session_state.quiz_submitted = False
            st.session_state.quiz_chosen = {}
            st.rerun()

    # ---------------------------------------------------------------
    # QUIZ
    # ---------------------------------------------------------------

    if not st.session_state.quiz_submitted:

        with st.form(
            f"quiz_{st.session_state.quiz_round}"
        ):

            st.markdown(
                "#### Quiz"
            )

            for i, q in enumerate(
                st.session_state.quiz
            ):

                key = (
                    f"r{st.session_state.quiz_round}"
                    f"_q{i}"
                )

                question_title(
                    i + 1,
                    q
                )

                if q["type"] == "single":

                    st.radio(
                        "Choose one answer",
                        options=list(
                            q["options"].keys()
                        ),
                        format_func=lambda letter, q=q:
                            f"{letter}. {q['options'][letter]}",
                        index=None,
                        key=key,
                        label_visibility="collapsed",
                    )

                else:

                    for letter, option_text in q["options"].items():

                        st.checkbox(
                            f"{letter}. {option_text}",
                            key=f"{key}_{letter}"
                        )

            submitted = st.form_submit_button(
                "Submit answers",
                type="primary"
            )

        if submitted:

            chosen = {}

            for i, q in enumerate(
                st.session_state.quiz
            ):

                key = (
                    f"r{st.session_state.quiz_round}"
                    f"_q{i}"
                )

                if q["type"] == "single":

                    picked = st.session_state.get(
                        key
                    )

                    if picked is None:

                        chosen[i] = []

                    else:

                        chosen[i] = [
                            picked
                        ]

                else:

                    chosen[i] = []

                    for letter in q["options"]:

                        if st.session_state.get(
                            f"{key}_{letter}"
                        ):

                            chosen[i].append(
                                letter
                            )

            st.session_state.quiz_chosen = chosen

            try:
                _items = []
                for _i, _q in enumerate(st.session_state.quiz):
                    _slide = find_chunk_in(
                        st.session_state.quiz_chunks, _q["source"]
                    )
                    _items.append({
                        "qtype": _q["type"],
                        "question": _q["question"],
                        "options": _q["options"],
                        "correct": _q["answer"],
                        "chosen": chosen[_i],
                        "is_correct": grade_answer(chosen[_i], _q["answer"]),
                        "explanation": _q.get("explanation", ""),
                        "lecture": _slide["lecture"] if _slide else "",
                        "page": _slide["page"] if _slide else None,
                    })
                store.save_quiz_batch(
                    st.session_state.get("active_subject"),
                    st.session_state.get("quiz_topic", ""),
                    _items,
                )
                qbank.record(
                    st.session_state.get("active_subject"),
                    st.session_state.get("quiz_topic", ""),
                    _items,
                )
            except Exception:
                pass

            st.session_state.quiz_submitted = True

            st.rerun()

    # ---------------------------------------------------------------
    # RESULTS
    # ---------------------------------------------------------------

    if st.session_state.quiz_submitted:

        quiz = st.session_state.quiz

        score = 0

        for i, q in enumerate(quiz):

            if grade_answer(
                st.session_state.quiz_chosen[i],
                q["answer"]
            ):

                score += 1

        st.markdown(
            f"<div class='score-card'>Score <b>{score} / {len(quiz)}</b></div>",
            unsafe_allow_html=True
        )

        for i, q in enumerate(quiz):

            chosen = (
                st.session_state.quiz_chosen[i]
            )

            is_correct = grade_answer(
                chosen,
                q["answer"]
            )

            with st.container(
                border=True
            ):

                mark = (
                    "Correct"
                    if is_correct
                    else "Wrong"
                )

                question_title(
                    i + 1,
                    q,
                    mark
                )

                if not chosen:

                    st.caption(
                        "You did not answer this question."
                    )

                show_answer_review(
                    q,
                    chosen
                )

                if st.session_state.quiz_show_explanations:

                    st.caption(
                        q["explanation"]
                    )

                    if not is_correct:

                        slide = find_chunk_in(
                            st.session_state.quiz_chunks,
                            q["source"]
                        )

                        if slide is not None:

                            with st.expander(
                                f"Review this slide: "
                                f"{slide['lecture']} "
                                f"p.{slide['page']}"
                            ):

                                st.caption(
                                    slide["text"]
                                    .split("\n", 1)[-1]
                                )

        col_new, col_more = st.columns(2)

        with col_new:

            if st.button(
                "New quiz on this topic",
                icon=":material/refresh:",
                width="stretch"
            ):

                reasons = make_new_quiz_for_topic(
                    res,
                    quiz_llm
                )

                if reasons:

                    show_quiz_error(
                        reasons
                    )

                else:

                    st.rerun()

        with col_more:

            if st.button(
                "Add more questions",
                icon=":material/add:",
                width="stretch",
                help=(
                    "Write another batch on the same topic and add it to "
                    "this quiz. You can keep going as long as you like - "
                    "questions you have already met are never repeated."
                )
            ):

                reasons = make_more_questions(
                    res,
                    quiz_llm
                )

                if reasons:

                    show_quiz_error(
                        reasons
                    )

                else:

                    st.rerun()


# =====================================================================
# 6) Page setup
# =====================================================================

THEMES = {
    "Classic": "classic.css",
    "Dark": "dark.css",
    "Slate": "slate.css",
    "Ocean": "ocean.css",
    "Forest": "forest.css",
    "Original": "playful.css",
}

ACCENTS = {
    "Theme default": None,
    "Navy": "#1E3A5F",
    "Teal": "#0F766E",
    "Royal blue": "#2F5FD0",
    "Burgundy": "#8C2F39",
    "Amber": "#9A7B2D",
}


def current_theme():
    t = st.session_state.get("theme")
    if not t:
        try:
            t = store.get_setting("", "theme", "Classic")
        except Exception:
            t = "Classic"
    return t if t in THEMES else "Classic"


css_file = ASSETS_DIR / "themes" / THEMES[current_theme()]

if not css_file.exists():
    css_file = ASSETS_DIR / "style.css"

base_css_file = ASSETS_DIR / "themes" / "base.css"
css = ""
if base_css_file.exists():
    css += base_css_file.read_text(encoding="utf-8") + "\n"
css += css_file.read_text(
    encoding="utf-8"
)

_accent_hex = None
try:
    _accent_hex = ACCENTS.get(store.get_setting("", "accent", "Theme default"))
except Exception:
    _accent_hex = None

if _accent_hex:
    css += (
        f"\n:root {{ --navy: {_accent_hex}; "
        f"--navy-soft: color-mix(in srgb, {_accent_hex} 12%, var(--surface)); }}"
    )

st.markdown(
    f"<style>{css}</style>",
    unsafe_allow_html=True
)

st.markdown(
    """
<style>
/* Study Mode navigation: flat list look in every theme */
section[data-testid="stSidebar"] [data-testid="stButton"] > button {
    justify-content: flex-start;
    text-align: left;
    background: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
    min-height: 2.3rem;
    padding: 0.25rem 0.7rem;
    font-weight: 500;
}
section[data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
    background: rgba(128, 128, 128, 0.14);
    border-color: transparent;
    color: inherit;
}
section[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] {
    background: rgba(128, 128, 128, 0.18);
    color: inherit;
}
section[data-testid="stSidebar"] [data-testid="stButton"] > button p {
    font-size: 0.95rem;
}
</style>
""",
    unsafe_allow_html=True,
)


# =====================================================================
# 7) Session state
# =====================================================================

if "question" not in st.session_state:

    st.session_state.question = None
    st.session_state.answer = None
    st.session_state.chunks = []
    st.session_state.timing = {}

if "conv_turns" not in st.session_state:

    st.session_state.conv_turns = []
    st.session_state.conv_id = None


# ---------------- Related concepts / concept map state ----------------

if "related_concepts" not in st.session_state:

    st.session_state.related_concepts = []


if "concept_edges" not in st.session_state:

    st.session_state.concept_edges = []


# ---------------- Sidebar page selector state ----------------
# (has a key so buttons elsewhere in the app can switch the page
# programmatically, e.g. "Quiz me on this" from the Explain screen)

if "page_radio" not in st.session_state:

    st.session_state.page_radio = "Explain Topic"


if "pending_page" not in st.session_state:

    st.session_state.pending_page = None


# ---------------- Quiz page state ----------------

if "quiz_topic" not in st.session_state:

    st.session_state.quiz_topic = ""


if "quiz_count" not in st.session_state:

    st.session_state.quiz_count = N_QUIZ_QUESTIONS


if "quiz_chunks" not in st.session_state:

    st.session_state.quiz_chunks = []


if "quiz" not in st.session_state:

    st.session_state.quiz = []


if "quiz_round" not in st.session_state:

    st.session_state.quiz_round = 0


if "quiz_submitted" not in st.session_state:

    st.session_state.quiz_submitted = False


if "quiz_chosen" not in st.session_state:

    st.session_state.quiz_chosen = {}


if "quiz_previous_questions" not in st.session_state:

    st.session_state.quiz_previous_questions = []


if "quiz_show_explanations" not in st.session_state:

    st.session_state.quiz_show_explanations = True


# ---------------- Flashcard state ----------------

if "flashcards" not in st.session_state:

    st.session_state.flashcards = []


if "flashcard_chunks" not in st.session_state:

    st.session_state.flashcard_chunks = []


if "flashcard_index" not in st.session_state:

    st.session_state.flashcard_index = 0


if "flashcard_topic" not in st.session_state:

    st.session_state.flashcard_topic = ""


if "flashcard_count" not in st.session_state:

    st.session_state.flashcard_count = FLASHCARD_DEFAULT_COUNT


if "flashcard_difficulty" not in st.session_state:

    st.session_state.flashcard_difficulty = "Mixed"


if "flashcard_focus" not in st.session_state:

    st.session_state.flashcard_focus = (
        "Core + supporting concepts"
    )


if "flashcard_formulas" not in st.session_state:

    st.session_state.flashcard_formulas = True


if "flashcard_examples" not in st.session_state:

    st.session_state.flashcard_examples = True


# =====================================================================
# 8) API key
# =====================================================================

for _name in ("TAVILY_API_KEY",):

    # core.web_search reads the key from the environment;
    # bridge it from st.secrets when deployed.
    if not os.getenv(_name):

        _v = _secret(_name)

        if _v:
            os.environ[_name] = _v


# =====================================================================
# 9) Load resources
# =====================================================================

try:

    res = load_resources()

except Exception as e:

    st.error(
        "Could not load the embedding model.\n\n"
        f"{e}"
    )

    st.stop()


_llms = load_llms()

if _llms is None:

    explain_llm = quiz_llm = flashcard_llm = related_llm = coach_llm = None

else:

    explain_llm, quiz_llm, flashcard_llm, related_llm, coach_llm = _llms


# =====================================================================
# 9b) Subject selector (built-in lectures or the student's own PDFs)
# =====================================================================

BUILTIN_SUBJECT = None  # kept so older code still works: None = no subject
LIBRARY_PAGE = "My Library"
DASHBOARD_PAGE = "Dashboard"
REVIEW_PAGE = "Review"
SETTINGS_PAGE = "Settings"
SUMMARY_PAGE = "Summaries"
REFERENCE_PAGE = "Reference"
ROADMAP_PAGE = "Roadmap"
SUBJECT_RESET_KEYS = {
    "question": None, "answer": None, "chunks": [], "web_results": [],
    "related_concepts": [], "concept_edges": [], "quiz": [],
    "quiz_chunks": [], "quiz_submitted": False, "quiz_chosen": {},
    "quiz_previous_questions": [], "flashcards": [], "web_notice": None,
    "flashcard_chunks": [], "flashcard_index": 0,
}


def encode_for_library(texts):
    return base_res["dense_model"].encode(
        texts, normalize_embeddings=True, batch_size=32
    )


def make_subject_res(base, slug):
    stamp = (library.data_dir() / slug / "chunks.json").stat().st_mtime
    cache = st.session_state.get("_subject_cache")

    if cache and cache[0] == (slug, stamp):
        index = cache[1]
    else:
        index = library.load_index(slug)
        st.session_state["_subject_cache"] = ((slug, stamp), index)

    chunks = index["chunks"] if index else []

    return {
        "dense_model": base["dense_model"],
        "user_index": index,
        "stored_ids": [c["id"] for c in chunks],
        "stored_docs": [c["text"] for c in chunks],
        "stored_metas": [
            {"lecture": c["lecture"], "page": c["page"]} for c in chunks
        ],
        "bank": base.get("bank", []),
        "bank_vectors": base.get(
            "bank_vectors", np.zeros((0, 1), dtype=np.float32)
        ),
        "reranker": base.get("reranker"),
        "empty": index is None,
    }


if st.session_state.get("pending_subject") is not None:
    st.session_state.active_subject = st.session_state.pending_subject
    st.session_state.pending_subject = None

# ---------------------------------------------------------------------
# Auto-index lecture PDFs committed in the repo's data/ folder.
# Free hosting wipes the disk on restart; data/ is committed, so the
# materials are always there and get indexed again on boot.
# Runs once per session.
# ---------------------------------------------------------------------
if not st.session_state.get("_seed_synced"):
    st.session_state._seed_synced = True
    try:
        if seed.scan():
            # A new visitor starts with the sample lecture, already indexed.
            tenant.install_sample(WORKSPACE)
            with st.spinner("Indexing the sample lecture for your library (first visit only)..."):
                _seed_reports = seed.sync(
                    lambda texts: res["dense_model"].encode(
                        texts, normalize_embeddings=True, batch_size=32
                    )
                )
            tenant.save_sample(WORKSPACE)
        else:
            _seed_reports = []
    except Exception:
        _seed_reports = []
    if _seed_reports:
        st.session_state.seed_msgs = [
            ("success" if r["kind"] == "ok" else "error", r["text"])
            for r in _seed_reports
        ]

_subjects = library.list_subjects()
_names = {s["slug"]: f"{s['name']} ({s['n_chunks']} slides)" for s in _subjects}
_options = [s["slug"] for s in _subjects]

if st.session_state.get("active_subject") not in _options:
    st.session_state.active_subject = _options[0] if _options else None

st.sidebar.markdown("## Subject")

if _options:
    st.sidebar.selectbox(
        "Subject",
        _options,
        format_func=lambda s: _names[s],
        key="active_subject",
        label_visibility="collapsed",
    )
else:
    st.sidebar.caption("Your library is empty. Open My Library to upload your own slides.")

if st.session_state.get("_last_subject") != st.session_state.active_subject:
    for _k, _v in SUBJECT_RESET_KEYS.items():
        st.session_state[_k] = _v
    st.session_state._last_subject = st.session_state.active_subject

    _sub = st.session_state.active_subject
    if _sub:
        try:
            st.session_state.quiz_count = int(
                store.get_setting(_sub, "quiz_count", N_QUIZ_QUESTIONS)
            )
            st.session_state.flashcard_count = int(
                store.get_setting(_sub, "flashcard_count", FLASHCARD_DEFAULT_COUNT)
            )
        except Exception:
            pass

base_res = res

NO_SUBJECT_RES = {
    "dense_model": base_res["dense_model"],
    "user_index": None,
    "stored_ids": [],
    "stored_docs": [],
    "stored_metas": [],
    "bank": base_res.get("bank", []),
    "bank_vectors": base_res.get(
        "bank_vectors", np.zeros((0, 1), dtype=np.float32)
    ),
    "reranker": None,
    "empty": True,
}

if st.session_state.active_subject is None:
    res = NO_SUBJECT_RES
else:
    res = make_subject_res(base_res, st.session_state.active_subject)

# Reranker: free local cross-encoder, on by default (Settings can turn it off)
res["reranker"] = None

try:

    if bool(store.get_setting(
        st.session_state.get("active_subject"), "rerank", True
    )):

        try:
            res["reranker"] = load_reranker()
        except Exception:
            res["reranker"] = None

except Exception:
    pass


# =====================================================================
# 10) Basic statistics
# =====================================================================

n_slides = len(
    res["stored_ids"]
)

lectures = set()

for meta in res["stored_metas"]:

    lectures.add(
        meta["lecture"]
    )


# =====================================================================
# 11) Study Mode selector
# =====================================================================

st.sidebar.markdown(
    "## Study Mode"
)

# Apply any page switch requested by a button elsewhere in the app.

if st.session_state.pending_page is not None:

    st.session_state.page_radio = st.session_state.pending_page
    st.session_state.pending_page = None

NAV_PAGES = [
    "Tutor",
    "Recordings",
    "Scan",
    "Sources",
    "Health",
    "Explain Topic",
    "Quiz",
    "Exam",
    "Flashcards",
    SUMMARY_PAGE,
    REFERENCE_PAGE,
    ROADMAP_PAGE,
    "Planner",
    LIBRARY_PAGE,
    DASHBOARD_PAGE,
    REVIEW_PAGE,
    SETTINGS_PAGE,
]

NAV_ICONS = {
    "Health": ":material/health_and_safety:",
    "Sources": ":material/public:",
    "Scan": ":material/document_scanner:",
    "Recordings": ":material/mic:",
    "Tutor": ":material/psychology:",
    "Explain Topic": ":material/lightbulb:",
    "Quiz": ":material/quiz:",
    "Exam": ":material/fact_check:",
    "Planner": ":material/calendar_month:",
    "Flashcards": ":material/style:",
    "Summaries": ":material/summarize:",
    "Reference": ":material/menu_book:",
    "Roadmap": ":material/route:",
    "My Library": ":material/library_books:",
    "Dashboard": ":material/dashboard:",
    "Review": ":material/event_repeat:",
    "Settings": ":material/settings:",
}

if st.session_state.page_radio not in NAV_PAGES:
    st.session_state.page_radio = NAV_PAGES[0]

for _nav_page in NAV_PAGES:
    if st.sidebar.button(
        _nav_page,
        icon=NAV_ICONS[_nav_page],
        key=f"nav_{_nav_page}",
        width="stretch",
        type=(
            "primary"
            if st.session_state.page_radio == _nav_page
            else "secondary"
        ),
    ):
        st.session_state.page_radio = _nav_page
        st.rerun()

page = st.session_state.page_radio

st.sidebar.markdown("---")
st.sidebar.radio(
    "Answer from",
    SOURCE_MODES,
    key="source_mode",
    help=(
        "Lectures: cited from your slides. Web: cited from the internet. "
        "AI: the model's own knowledge (no sources). "
        "Combinations use several and mark each part."
    ),
)

_sb_provider, _sb_model, _sb_key, _sb_note = current_llm_config()
_sb_choice_provider, _sb_choice_model = chosen_llm_choice()
_sb_providers = list(llm_providers.PROVIDERS)
_sb_pick = st.sidebar.selectbox(
    "AI provider",
    _sb_providers,
    index=_sb_providers.index(_sb_choice_provider),
    key="sb_provider_pick",
    help="Groq and Gemini have free tiers. Get a key and paste it in Settings.",
)
_sb_info = llm_providers.PROVIDERS[_sb_pick]
_sb_models = _sb_info["models"] + [llm_providers.CUSTOM_MODEL]
_sb_model_now = (
    _sb_choice_model if _sb_choice_model in _sb_models else _sb_info["models"][0]
)
_sb_model_pick = st.sidebar.selectbox(
    "Model",
    _sb_models,
    index=_sb_models.index(_sb_model_now),
    key="sb_model_pick",
)
_sb_custom = ""
if _sb_model_pick == llm_providers.CUSTOM_MODEL:
    _sb_custom = st.sidebar.text_input(
        "Model id", value=_sb_choice_model, key="sb_model_custom"
    )

_sb_new_model = (
    _sb_custom.strip()
    if _sb_model_pick == llm_providers.CUSTOM_MODEL
    else _sb_model_pick
)
if _sb_pick != _sb_choice_provider or (
    _sb_new_model and _sb_new_model != _sb_choice_model
):
    st.session_state.llm_provider = _sb_pick
    if _sb_new_model:
        st.session_state.llm_model = _sb_new_model
    store.set_setting("", "llm_provider", _sb_pick)
    store.set_setting("", "llm_model", st.session_state.get("llm_model"))
    st.rerun()

if _sb_note:
    st.sidebar.caption(_sb_note)
if _sb_key:
    st.sidebar.caption(
        "Ready: " + _sb_provider.replace(" (free)", "") + " · " + _sb_model
    )
else:
    st.sidebar.caption(
        "No key for "
        + _sb_provider.replace(" (free)", "")
        + " yet - paste it in Settings, or add "
        + _sb_info["key_name"]
        + " to .env / app Secrets."
    )

_theme_now = current_theme()
_theme_pick = st.sidebar.selectbox(
    "Theme",
    list(THEMES),
    index=list(THEMES).index(_theme_now),
    key="theme_pick",
)

if _theme_pick != _theme_now:
    st.session_state.theme = _theme_pick
    try:
        store.set_setting("", "theme", _theme_pick)
    except Exception:
        pass
    st.rerun()

_accent_now = "Theme default"
try:
    _accent_now = store.get_setting("", "accent", "Theme default") or "Theme default"
except Exception:
    pass
if _accent_now not in ACCENTS:
    _accent_now = "Theme default"

_accent_pick = st.sidebar.selectbox(
    "Accent color",
    list(ACCENTS),
    index=list(ACCENTS).index(_accent_now),
    key="accent_pick",
)

if _accent_pick != _accent_now:
    try:
        store.set_setting("", "accent", _accent_pick)
    except Exception:
        pass
    st.rerun()

if page == "Explain Topic":

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Chats")

    if st.sidebar.button(
        "New chat",
        icon=":material/add:",
        width="stretch",
    ):
        st.session_state.conv_turns = []
        st.session_state.conv_id = None
        st.session_state.question = None
        st.session_state.answer = None
        st.session_state.chunks = []
        st.session_state.related_concepts = []
        st.rerun()

    _conv_slug = st.session_state.get("active_subject")

    def _open_past_chat():
        pick = st.session_state.get("conv_pick", "")
        cid = st.session_state.get("conv_pick_map", {}).get(pick)
        if not cid:
            return
        conv = chat_store.load_conversation(_conv_slug, cid)
        if not conv:
            return
        st.session_state.conv_id = conv["id"]
        st.session_state.conv_turns = conv.get("turns", [])
        if st.session_state.conv_turns:
            _last = st.session_state.conv_turns[-1]
            st.session_state.question = _last["q"]
            st.session_state.answer = _last["a"]
        st.session_state.chunks = []
        st.session_state.related_concepts = []
        st.session_state.conv_pick = "(open a past chat)"

    _convs = chat_store.list_conversations(_conv_slug)

    if not _convs and not st.session_state.get("conv_turns"):
        st.sidebar.caption("No saved chats yet. Ask a question and it is kept here.")

    if _convs:
        _conv_pick_map = {
            f"{c['title']} · {c['updated'][5:10]} · {c['id'][:4]}": c["id"]
            for c in _convs
        }
        st.session_state.conv_pick_map = _conv_pick_map
        st.sidebar.selectbox(
            "Past chats",
            ["(open a past chat)"] + list(_conv_pick_map),
            key="conv_pick",
            on_change=_open_past_chat,
            label_visibility="collapsed",
        )

    if st.session_state.get("conv_id"):
        if st.sidebar.button(
            "Delete this chat",
            icon=":material/delete:",
            width="stretch",
        ):
            chat_store.delete_conversation(
                _conv_slug, st.session_state.conv_id
            )
            st.session_state.conv_turns = []
            st.session_state.conv_id = None
            st.session_state.question = None
            st.session_state.answer = None
            st.session_state.chunks = []
            st.session_state.related_concepts = []
            st.rerun()

    if st.session_state.get("conv_turns"):
        _md_lines = []
        for _t in st.session_state.conv_turns:
            _md_lines.append(f"## Q: {_t['q']}")
            _md_lines.append("")
            _md_lines.append(_t["a"])
            _md_lines.append("")
        _subject_label = next(
            (s["name"] for s in library.list_subjects() if s["slug"] == _conv_slug),
            _conv_slug or "chat",
        )
        st.sidebar.download_button(
            "Export chat (.md)",
            data="\n".join(_md_lines),
            file_name=f"chat-{_subject_label.replace(' ', '-')}.md",
            mime="text/markdown",
            icon=":material/download:",
            width="stretch",
        )


if page == "Quiz":

    st.sidebar.markdown("---")

    st.session_state.quiz_show_explanations = st.sidebar.checkbox(
        "Show explanations after grading",
        value=st.session_state.quiz_show_explanations,
        help="Turn off to just see your score and which answers were right or wrong, without the explanation text."
    )


# =====================================================================
# 11b) MY LIBRARY PAGE
# =====================================================================

def render_empty_state(icon, title, text):
    """One calm empty state used across the app (see .empty-state in base.css)."""
    st.markdown(
        f'<div class="empty-state">'
        f'<div class="empty-icon"><span class="material-symbols-rounded"'
        f' style="font-size:30px">{icon}</span></div>'
        f'<div class="empty-title">{html.escape(title)}</div>'
        f'<div class="empty-text">{html.escape(text)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_library_page():

    st.title("My Library")
    st.caption(
        "This is your own space. The subjects you create and the PDFs you "
        "upload live here, and nobody else who opens this link can see or "
        "change them. Put in whatever material you want to study."
    )

    st.caption(
        f"Space used: {library.usage_bytes() / (1024 * 1024):.1f} MB of "
        f"{library.MAX_LIBRARY_MB} MB, in {len(library.list_subjects())} of "
        f"{library.MAX_SUBJECTS} subjects."
    )

    st.caption(
        "Note: on free hosting (Streamlit Cloud) uploads reset when the app "
        "sleeps or restarts. Download a backup from Settings if you want to "
        "bring your library back later."
    )

    if seed.scan():
        st.caption(
            "Your library starts with the sample lecture from the repo's data/ "
            "folder: "
            + ", ".join(sorted(seed.scan()))
            + ". It is yours to keep or delete: removing it never touches "
            "anyone else's library."
        )

    for _damaged in tenant.quarantined(WORKSPACE):
        st.warning(
            f"A subject that was only half-saved after a restart ({_damaged}) "
            "was set aside so it could not break your library. Upload its "
            "files again if you still need it."
        )

    for kind, text in st.session_state.pop("seed_msgs", []):
        getattr(st, kind)(text)

    for kind, text in st.session_state.pop("lib_msgs", []):
        getattr(st, kind)(text)

    with st.container(border=True):
        st.subheader("New subject")
        new_name = st.text_input(
            "Subject name", key="lib_new_name", placeholder="e.g. Machine Learning"
        )
        if st.button("Create subject"):
            try:
                slug = library.create_subject(new_name)
                st.session_state.pending_subject = slug
                st.session_state.pop("lib_new_name", None)
                st.session_state.lib_msgs = [("success", "Subject created. Now upload PDFs below.")]
                st.rerun()
            except library.LibraryError as e:
                st.error(str(e))

    slug = st.session_state.active_subject

    if slug == BUILTIN_SUBJECT:
        render_empty_state(
            "upload_file",
            "Your library is empty",
            "Create a subject above, then upload your own slides as PDF. "
            "Everything you add stays in your own space.",
        )
        return

    info = next(s for s in library.list_subjects() if s["slug"] == slug)

    with st.container(border=True):
        st.subheader(f"Upload to: {info['name']}")
        round_no = st.session_state.get("lib_upload_round", 0)
        files = st.file_uploader(
            "PDF files", type="pdf", accept_multiple_files=True,
            key=f"lib_uploader_{round_no}",
        )

        if files and st.button("Add to subject", type="primary"):
            msgs = []
            bar = st.progress(0.0)
            for i, f in enumerate(files):
                try:
                    report = library.add_pdf(
                        slug, f.name, f.getvalue(), encode_for_library,
                        progress=lambda done, total, i=i: bar.progress(
                            min(1.0, (i + done / max(total, 1)) / len(files))
                        ),
                    )
                    msgs.append(("success", f"{f.name}: {report['kept']} of {report['pages']} pages indexed."))
                    if report["warning"]:
                        msgs.append(("warning", f"{f.name}: {report['warning']}"))
                except library.LibraryError as e:
                    msgs.append(("error", f"{f.name}: {e}"))
            st.session_state.lib_msgs = msgs
            st.session_state.lib_upload_round = round_no + 1
            st.rerun()

    with st.container(border=True):
        st.subheader("Files in this subject")
        files_in = library.list_files(slug)
        if not files_in:
            render_empty_state(
                "draft",
                "No files yet",
                "Upload lecture PDFs above, or commit them in the repo's data/ folder.",
            )
        for f in files_in:
            c1, c2 = st.columns([5, 1])
            c1.write(f"**{f['source']}**  ({f['kept']} of {f['pages']} pages, added {f['added']})")
            if c2.button("Remove", key=f"lib_rm_{f['source']}"):
                try:
                    library.remove_file(slug, f["source"])
                    seed.mark_file_removed(slug, f["source"])
                    st.session_state.lib_msgs = [("success", f"Removed {f['source']}.")]
                except library.LibraryError as e:
                    st.session_state.lib_msgs = [("error", str(e))]
                st.rerun()

    with st.expander("Rename this subject"):
        rename_to = st.text_input(
            "New name", value=info["name"], key=f"lib_rename_{slug}"
        )
        if st.button("Rename", key=f"lib_rename_btn_{slug}"):
            try:
                library.rename_subject(slug, rename_to)
                st.session_state.lib_msgs = [("success", f"Renamed to: {rename_to.strip()}")]
            except library.LibraryError as e:
                st.session_state.lib_msgs = [("error", str(e))]
            st.rerun()

    with st.expander("Delete this subject"):
        st.warning("This deletes the subject and all its files. It cannot be undone.")
        sure = st.checkbox("Yes, delete it", key=f"lib_sure_{slug}")
        if st.button("Delete subject", disabled=not sure):
            seed.mark_subject_removed(info["name"])
            library.delete_subject(slug)
            store.reset_subject(slug)
            st.session_state.pending_subject = BUILTIN_SUBJECT
            st.session_state.lib_msgs = [("success", "Subject deleted.")]
            st.rerun()

    with st.expander("Clear my whole space"):
        st.warning(
            "This deletes every subject you uploaded, your progress and your "
            "saved chats. Nobody else's library is touched. It cannot be undone."
        )
        _sure_clear = st.checkbox("Yes, clear my space", key="lib_clear_space")
        if st.button("Clear my space", disabled=not _sure_clear):
            tenant.reset(WORKSPACE)
            st.session_state.pending_subject = BUILTIN_SUBJECT
            st.session_state._last_subject = None
            st.session_state._seed_synced = False
            st.session_state.lib_msgs = [("success", "Your space is empty again.")]
            st.rerun()


if st.session_state.active_subject is None:
    page = LIBRARY_PAGE

if page == LIBRARY_PAGE:

    render_library_page()
    st.stop()

# =====================================================================
# 11c) DASHBOARD PAGE
# =====================================================================

def render_dashboard_page(coach_llm=None):

    import pandas as pd

    slug = st.session_state.active_subject
    name = next(
        (s["name"] for s in library.list_subjects() if s["slug"] == slug), slug
    )

    st.title("Dashboard")
    st.caption(f"Subject: {name}")

    for kind, text in st.session_state.pop("dash_msgs", []):
        getattr(st, kind)(text)

    s = store.overall_stats(slug)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Questions answered", s["total"])
    c2.metric(
        "Accuracy",
        f"{round(100 * s['correct'] / s['total'])}%" if s["total"] else "-",
    )
    c3.metric("Quizzes taken", s["quizzes"])
    c4.metric("Topics explained", s["explains"])

    if s["last_ts"]:
        st.caption(f"Last quiz: {s['last_ts']}")

    try:
        st.caption(
            f"Question bank: {qbank.count(slug)} questions collected so far - "
            "new quizzes never repeat them."
        )
    except Exception:
        pass

    _exam_hist = store.get_setting(slug, "exam_history", []) or []
    if _exam_hist:
        _last_exam = _exam_hist[-1]
        st.caption(
            f"Last exam: {_last_exam['when']} - {_last_exam['score_pct']}%"
            + (
                f" - weakest: {_last_exam['weak']}"
                if _last_exam.get("weak") and _last_exam["weak"] != "none"
                else ""
            )
        )

    if not s["total"]:
        st.info("Take a quiz and your results will appear here.")
    else:
        topics = store.topic_stats(slug)
        weak = [t for t in topics if t["accuracy"] < 70]

        if weak:
            st.warning(
                "Needs work: "
                + ", ".join(f"{t['topic']} ({t['accuracy']}%)" for t in weak[:5])
            )

            col_wq, col_wa = st.columns(2)

            with col_wq:
                if st.button(
                    "Quiz me on my weakest topic",
                icon=":material/quiz:",
                    width="stretch",
                ):
                    weakest = weak[0]["topic"]
                    if weakest == "(no topic)":
                        weakest = ""
                    st.session_state.quiz_topic = weakest
                    st.session_state.quiz_topic_input = weakest
                    st.session_state.pending_page = "Quiz"
                    st.rerun()

            with col_wa:
                if st.button(
                    "Analyze my performance",
                icon=":material/analytics:",
                    width="stretch",
                ):
                    if coach_llm is None:
                        show_key_needed()
                    else:
                        with st.spinner("Analyzing your results..."):
                            try:
                                st.session_state.dash_advice = coach_llm.invoke(
                                    generate.build_weakness_prompt(
                                        name,
                                        topics,
                                        store.recent_mistakes(slug, 8),
                                    )
                                ).content
                            except Exception as e:
                                st.error(f"Analysis failed: {e}")
                                st.session_state.dash_advice = None
                        st.rerun()

            if st.session_state.get("dash_advice"):
                st.info(st.session_state.dash_advice)
        else:
            st.success("All your topics are at 70% or above. Keep going.")

        st.subheader("Accuracy by topic")
        df = pd.DataFrame(topics)
        st.dataframe(
            df.rename(columns={
                "topic": "Topic", "total": "Answered",
                "correct": "Correct", "accuracy": "Accuracy %",
            }),
            hide_index=True,
        )
        st.bar_chart(df.set_index("topic")["accuracy"])

        days = store.daily_stats(slug)
        if len(days) > 1:
            st.subheader("Progress over time")
            st.line_chart(
                pd.DataFrame(days).set_index("day")["accuracy"]
            )

        st.subheader("My mistakes")
        mistakes = store.recent_mistakes(slug, 30)

        if not mistakes:
            st.success("No mistakes recorded.")

        for m in mistakes:
            with st.expander(m["question"][:110]):
                for letter, text in m["options"].items():
                    tags = []
                    if letter in m["correct"]:
                        tags.append("correct")
                    if letter in m["chosen"]:
                        tags.append("your answer")
                    suffix = f"  ({', '.join(tags)})" if tags else ""
                    st.write(f"**{letter}.** {text}{suffix}")
                if m["explanation"]:
                    st.info(m["explanation"])
                if m["lecture"]:
                    st.caption(f"Source: {m['lecture']} p.{m['page']}")

    history = store.recent_explains(slug, 20)

    if history:
        with st.expander("Questions I asked in Explain Topic"):
            for h in history:
                st.write(f"{h['ts']}  -  {h['question']}")

    st.divider()
    st.subheader("Clean up")

    r = st.session_state.get("dash_round", 0)

    with st.container(border=True):
        st.write(
            "**Reset progress** deletes the quiz results and history of this "
            "subject. Your PDFs stay."
        )
        ok = st.checkbox("I understand", key=f"dash_ok_reset_{r}")
        if st.button("Reset progress", disabled=not ok):
            store.reset_progress_only(slug)
            st.session_state.dash_round = r + 1
            st.session_state.dash_msgs = [("success", "Progress reset.")]
            st.rerun()

    with st.container(border=True):
        st.write(
            "**Delete everything** removes ALL subjects, PDFs and progress. "
            "You start from zero."
        )
        ok2 = st.checkbox("Yes, delete everything", key=f"dash_ok_wipe_{r}")
        if st.button("Delete everything", disabled=not ok2):
            for sub in library.list_subjects():
                library.delete_subject(sub["slug"])
            store.wipe_all()
            st.session_state.pop("_subject_cache", None)
            st.session_state.dash_round = r + 1
            st.session_state.lib_msgs = [("success", "Everything was deleted.")]
            st.rerun()


if page == DASHBOARD_PAGE:

    render_dashboard_page(coach_llm)
    st.stop()

# =====================================================================
# 11d) REVIEW PAGE (spaced repetition + retry mistakes) and SETTINGS PAGE
# =====================================================================

LANGUAGE_CHOICES = ["Same as the question", "English", "Arabic"]
STYLE_CHOICES = ["Normal", "Simple (like I am a beginner)", "In depth"]
LENGTH_CHOICES = ["Short", "Normal", "Detailed"]


def _setting(key, default):
    return store.get_setting(st.session_state.get("active_subject"), key, default)


def language_rule():
    lang = _setting("language", LANGUAGE_CHOICES[0])
    if lang == "English":
        return "Write the whole answer in English."
    if lang == "Arabic":
        return (
            "Write the whole answer in Arabic. Keep technical terms, "
            "formulas, slide ids and citations in English."
        )
    return (
        "Answer in the same language the student used in the question. "
        "Keep technical terms, formulas, slide ids and citations in English."
    )


def style_rule():
    style = _setting("style", STYLE_CHOICES[0])
    if style == STYLE_CHOICES[1]:
        return "Explain very simply for a beginner, with one short everyday example."
    if style == STYLE_CHOICES[2]:
        return "Explain in depth: include every detail, step and formula found in the sources."
    return ""


def length_rule():
    length = _setting("length", LENGTH_CHOICES[1])
    if length == "Short":
        return "Keep the answer short: one tight paragraph or a few bullets, no filler."
    if length == "Detailed":
        return "Write a long, complete answer: cover every point the sources support, with structure."
    return ""


def _intervals():
    try:
        return store_cards.parse_intervals(
            ", ".join(str(n) for n in _setting("intervals", store_cards.DEFAULT_INTERVALS))
        )
    except ValueError:
        return list(store_cards.DEFAULT_INTERVALS)


def render_review_page():

    slug = st.session_state.active_subject

    st.title("Review")
    st.caption("Come back to what you studied, at the times you chose.")

    tab_cards, tab_mistakes = st.tabs(["Flashcards due", "Retry my mistakes"])

    # ---------------- spaced repetition ----------------
    with tab_cards:

        if not _setting("srs_enabled", True):
            st.info("Reminders are turned off. Turn them on in Settings.")
        else:
            intervals = _intervals()
            c = store_cards.counts(slug)
            m1, m2, m3 = st.columns(3)
            m1.metric("Cards saved", c["total"])
            m2.metric("Due now", c["due"])
            m3.metric("Next review", c["next_due"] or "-")

            if not c["total"]:
                st.info(
                    "Create flashcards in the Flashcards page and they are "
                    "saved here automatically."
                )
            else:
                due = store_cards.due_cards(slug, 1)

                if not due:
                    st.success("Nothing is due right now. Well done.")
                else:
                    card = due[0]
                    shown = st.session_state.get("rv_card") == card["id"] and st.session_state.get("rv_shown")

                    with st.container(border=True):
                        where = f"{card['lecture']} p.{card['page']}" if card["lecture"] else ""
                        st.caption(f"Topic: {card['topic'] or '-'}   |   {where}")
                        if not shown:
                            st.markdown("**Try to remember the key point from this topic.**")
                        else:
                            st.markdown(f"**{card['point']}**")

                    if not shown:
                        if st.button("Show answer", type="primary"):
                            st.session_state.rv_card = card["id"]
                            st.session_state.rv_shown = True
                            st.rerun()
                    else:
                        labels = {
                            "again": "Again",
                            "hard": "Hard",
                            "good": "Good",
                            "easy": "Easy",
                        }
                        cols = st.columns(4)
                        for col, grade in zip(cols, store_cards.GRADES):
                            _, days = store_cards.next_step(card["step"], grade, intervals)
                            when = "today" if days == 0 else f"{days}d"
                            if col.button(f"{labels[grade]} ({when})", key=f"rv_{grade}"):
                                store_cards.review(card["id"], grade, intervals)
                                st.session_state.rv_shown = False
                                st.rerun()

    # ---------------- retry mistakes ----------------
    with tab_mistakes:

        mistakes = store.recent_mistakes(slug, 10)
        result = st.session_state.get("rv_result")
        rnd = st.session_state.get("rv_round", 0)

        if result is not None:
            score = sum(1 for _, _, ok in result if ok)
            st.markdown(f"### Score {score} / {len(result)}")
            for m, picked, ok in result:
                with st.container(border=True):
                    st.markdown(("Correct: " if ok else "Wrong: ") + f"**{m['question']}**")
                    st.write("Your answer: " + (", ".join(picked) or "none"))
                    st.write("Right answer: " + ", ".join(m["correct"]))
                    if m["explanation"]:
                        st.info(m["explanation"])
            if st.button("Retry what is still wrong"):
                st.session_state.rv_result = None
                st.session_state.rv_round = rnd + 1
                st.rerun()

        elif not mistakes:
            st.success("No open mistakes. Take a quiz and the questions you miss appear here.")

        else:
            st.caption(
                f"{len(mistakes)} question(s) you got wrong. "
                "Answer them again, no AI needed."
            )
            picks = {}
            for i, m in enumerate(mistakes):
                st.markdown(f"**{i + 1}. {m['question']}**")
                letters = list(m["options"])
                if len(m["correct"]) > 1:
                    st.caption("Select all that apply")
                    picks[i] = [
                        L for L in letters
                        if st.checkbox(f"{L}. {m['options'][L]}", key=f"rv{rnd}_{i}_{L}")
                    ]
                else:
                    v = st.radio(
                        "Choose one",
                        letters,
                        format_func=lambda L, m=m: f"{L}. {m['options'][L]}",
                        index=None,
                        key=f"rv{rnd}_{i}",
                        label_visibility="collapsed",
                    )
                    picks[i] = [v] if v else []

            if st.button("Check my answers", type="primary"):
                out, items = [], []
                for i, m in enumerate(mistakes):
                    ok = set(picks[i]) == set(m["correct"])
                    out.append((m, picks[i], ok))
                    items.append({
                        "qtype": "multiple" if len(m["correct"]) > 1 else "single",
                        "question": m["question"], "options": m["options"],
                        "correct": m["correct"], "chosen": picks[i],
                        "is_correct": ok, "explanation": m["explanation"],
                        "lecture": m["lecture"], "page": m["page"],
                        "topic": m["topic"],
                    })
                store.save_quiz_batch(slug, "", items)
                try:
                    qbank.record(slug, "", items)
                except Exception:
                    pass
                st.session_state.rv_result = out
                st.rerun()


def render_settings_page():

    slug = st.session_state.active_subject
    name = next(
        (s["name"] for s in library.list_subjects() if s["slug"] == slug), slug
    )

    st.title("Settings")
    st.caption(f"These settings belong to the subject: {name}")
    st.caption(
        "Note: on free hosting (Streamlit Cloud) chat history, uploads and "
        "progress are kept while the app is running, but reset when it "
        "sleeps or restarts."
    )

    for kind, text in st.session_state.pop("set_msgs", []):
        getattr(st, kind)(text)

    def pick(options, value):
        return options.index(value) if value in options else 0

    with st.container(border=True):
        st.subheader("AI model")
        provider_names = list(llm_providers.PROVIDERS)
        cur_provider, cur_model = chosen_llm_choice()
        provider = st.selectbox(
            "Provider",
            provider_names,
            index=provider_names.index(cur_provider),
            key=f"set_provider_{slug}",
        )
        info = llm_providers.PROVIDERS[provider]
        model_choices = info["models"] + [llm_providers.CUSTOM_MODEL]
        default_model = (
            cur_model if cur_model in info["models"] else info["models"][0]
        )
        model_pick = st.selectbox(
            "Model",
            model_choices,
            index=model_choices.index(default_model),
            key=f"set_model_{slug}",
        )
        custom_model = ""
        if model_pick == llm_providers.CUSTOM_MODEL:
            custom_model = st.text_input(
                "Model id",
                value=cur_model,
                key=f"set_cmodel_{slug}",
            )
        st.caption(f"Get a key here: {info['signup']}")
        typed_key = st.text_input(
            f"{info['key_name']} (optional - used for this session only, never saved)",
            type="password",
            key=f"set_key_{slug}",
        )
        use_reranker = st.checkbox(
            "Rerank search results for better accuracy "
            "(free, runs on your own machine, no key needed)",
            value=bool(_setting("rerank", True)),
            key=f"set_rerank_{slug}",
        )

    with st.container(border=True):
        st.subheader("Answers")
        lang = st.selectbox(
            "Language of answers, quizzes and flashcards",
            LANGUAGE_CHOICES,
            index=pick(LANGUAGE_CHOICES, _setting("language", LANGUAGE_CHOICES[0])),
            key=f"set_lang_{slug}",
        )
        style = st.selectbox(
            "Explanation style",
            STYLE_CHOICES,
            index=pick(STYLE_CHOICES, _setting("style", STYLE_CHOICES[0])),
            key=f"set_style_{slug}",
        )
        length = st.selectbox(
            "Answer length",
            LENGTH_CHOICES,
            index=pick(LENGTH_CHOICES, _setting("length", LENGTH_CHOICES[1])),
            key=f"set_length_{slug}",
        )

    with st.container(border=True):
        st.subheader("Defaults")
        qn = st.number_input(
            "Quiz questions", 1, QUIZ_MAX_COUNT,
            int(_setting("quiz_count", N_QUIZ_QUESTIONS)), key=f"set_qn_{slug}",
        )
        fn = st.number_input(
            "Flashcards per topic", 1, FLASHCARD_MAX_COUNT,
            int(_setting("flashcard_count", FLASHCARD_DEFAULT_COUNT)), key=f"set_fn_{slug}",
        )

    with st.container(border=True):
        st.subheader("Review reminders")
        srs_on = st.checkbox(
            "Schedule my flashcards for review",
            value=bool(_setting("srs_enabled", True)), key=f"set_srs_{slug}",
        )
        iv_text = st.text_input(
            "Days between reviews",
            value=", ".join(str(n) for n in _setting("intervals", store_cards.DEFAULT_INTERVALS)),
            help="A card you know moves to the next number. Example: 1, 3, 7, 14, 30",
            key=f"set_iv_{slug}",
        )

    with st.container(border=True):
        st.subheader("Backup and restore")
        st.caption(
            "One zip file with everything: subjects, PDFs, progress and "
            "chat history. Download it after uploading new lectures, and "
            "restore it anytime - for example after the app restarted and "
            "forgot your uploads."
        )
        try:
            _backup_bytes = backup.export_zip()
        except backup.BackupError:
            _backup_bytes = None
        st.download_button(
            "Download backup",
            data=_backup_bytes or b"",
            file_name=backup.backup_filename(),
            mime="application/zip",
            icon=":material/download:",
            disabled=_backup_bytes is None,
        )
        _restore_file = st.file_uploader(
            "Restore from a backup zip", type="zip", key="set_restore_zip"
        )
        if _restore_file and st.button(
            "Restore backup", icon=":material/upload:"
        ):
            try:
                summary = backup.import_zip(_restore_file.getvalue())
            except backup.BackupError as e:
                st.session_state.set_msgs = [("error", str(e))]
            else:
                st.session_state.set_msgs = [(
                    "success",
                    f"Backup restored: {summary['subjects']} subject(s), "
                    f"{summary['files']} files.",
                )]
            st.session_state._last_subject = None
            st.rerun()

    c1, c2 = st.columns(2)

    if c1.button("Save settings", type="primary"):
        try:
            iv = store_cards.parse_intervals(iv_text)
        except ValueError as e:
            st.error(str(e))
        else:
            st.session_state.llm_provider = provider
            if model_pick == llm_providers.CUSTOM_MODEL:
                if custom_model.strip():
                    st.session_state.llm_model = custom_model.strip()
            else:
                st.session_state.llm_model = model_pick
            store.set_setting("", "llm_provider", provider)
            store.set_setting("", "llm_model", st.session_state.get("llm_model"))
            if typed_key.strip():
                st.session_state.llm_key = typed_key.strip()
            store.set_setting(slug, "rerank", bool(use_reranker))
            store.set_setting(slug, "language", lang)
            store.set_setting(slug, "style", style)
            store.set_setting(slug, "length", length)
            store.set_setting(slug, "quiz_count", int(qn))
            store.set_setting(slug, "flashcard_count", int(fn))
            store.set_setting(slug, "srs_enabled", bool(srs_on))
            store.set_setting(slug, "intervals", iv)
            st.session_state.quiz_count = int(qn)
            st.session_state.flashcard_count = int(fn)
            st.session_state.set_msgs = [("success", "Settings saved.")]
            st.rerun()

    if c2.button("Back to defaults"):
        for key in ("language", "style", "length", "quiz_count", "flashcard_count", "srs_enabled", "intervals", "rerank"):
            store.set_setting(slug, key, None)
        for key in ("llm_provider", "llm_model", "llm_key"):
            st.session_state.pop(key, None)
        store.set_setting("", "llm_provider", None)
        store.set_setting("", "llm_model", None)
        for key in list(st.session_state.keys()):
            if key.startswith("set_") and key.endswith(slug):
                del st.session_state[key]
        st.session_state.set_msgs = [("success", "Back to defaults.")]
        st.rerun()




def _exam_history(slug):
    hist = store.get_setting(slug, "exam_history", []) or []
    if hist:
        with st.expander(f"Past exams ({len(hist)})"):
            for h in reversed(hist[-8:]):
                st.markdown(
                    f"**{h['when']}** - **{h['score_pct']}%** "
                    f"({h['n_mcq']} MCQ, {h['n_short']} short) "
                    f"- weakest: {h['weak']}"
                )


def render_exam_page(res, coach_llm):

    slug = st.session_state.active_subject

    st.title("Exam mode")
    st.caption(
        "A timed mock exam built from your slides. Multiple choice is "
        "graded exactly by the app; short answers are graded by the AI "
        "and are always labelled as AI-graded."
    )

    if res.get("user_index") is None:
        render_empty_state(
            "fact_check", "No slides yet",
            "Upload lecture PDFs in My Library first, then come back.",
        )
        return

    lectures = library.list_lectures(res["user_index"])
    exam = st.session_state.get("exam")
    result = st.session_state.get("exam_result")

    # ---------------- results view ----------------
    if result is not None:
        st.subheader(f"Your score: {result['score_pct']}%")
        if result.get("late"):
            st.warning("This exam was submitted after the time limit.")
        st.caption(
            f"MCQ: {result['mcq_correct']} of {result['n_mcq']} correct. "
            + (
                f"Short answers (AI-graded): {result['short_avg']} average."
                if result["n_short"] else "No short-answer questions."
            )
        )

        if result["weak"]:
            st.markdown("#### Weak topics to revise")
            for row in result["weak"][:4]:
                st.progress(
                    row["pct"] / 100,
                    text=f"{row['lecture']}: {row['correct']}/{row['total']} correct",
                )
        else:
            st.success("No weak topics - every lecture scored well.")

        with st.expander("Question review"):
            for i, q in enumerate(result["review_mcq"]):
                mark = "Right" if q["ok"] else "Wrong"
                st.markdown(
                    f"**Q{i+1} ({q['lecture']}) - {mark}:** {q['question']}"
                )
                st.caption(
                    f"Your answer: {q['chosen'] or '(none)'} - "
                    f"Correct: {q['correct']}"
                )
            for i, q in enumerate(result["review_short"]):
                st.markdown(
                    f"**Short {i+1} ({q['lecture']}) - "
                    f"AI-graded: {q['score'] if q['score'] is not None else 'n/a'}/100**"
                )
                st.caption(f"Question: {q['question']}")
                st.caption(f"Your answer: {q['answer']}")
                st.caption(f"Model answer: {q['model_answer']}")
                if q["feedback"]:
                    st.caption(f"AI feedback: {q['feedback']}")

        if st.button("Build a new exam", type="primary", icon=":material/fact_check:"):
            st.session_state.exam_result = None
            st.rerun()
        return

    # ---------------- setup view ----------------
    if exam is None:
        with st.container(border=True):
            st.subheader("Build your exam")
            picked = st.multiselect(
                "Lectures to cover", lectures,
                default=lectures[: min(3, len(lectures))],
            )
            c1, c2, c3 = st.columns(3)
            n_mcq = c1.number_input("MCQ questions", 1, 15, 6)
            n_short = c2.number_input("Short answers", 0, 5, 2)
            minutes = c3.number_input("Minutes", 5, 180, 20)
            if st.button(
                "Generate exam", type="primary",
                icon=":material/fact_check:", width="stretch",
            ):
                if not picked:
                    st.error("Pick at least one lecture.")
                else:
                    texts = {
                        l: "\n".join(
                            c["text"]
                            for c in library.lecture_chunks(res["user_index"], l)
                        )
                        for l in picked
                    }
                    with st.spinner("Writing your exam from the slides..."):
                        try:
                            raw = coach_llm.invoke(
                                exam_mod.build_exam_prompt(
                                    texts, int(n_mcq), int(n_short)
                                )
                            ).content
                            data = exam_mod.parse_exam(raw)
                        except Exception as e:
                            st.error(f"Could not build the exam: {e}")
                        else:
                            st.session_state.exam = {
                                "data": data,
                                "start": time.time(),
                                "minutes": int(minutes),
                            }
                            st.rerun()

        _exam_history(slug)
        return

    # ---------------- taking the exam ----------------
    data = exam["data"]
    left = exam["minutes"] * 60 - (time.time() - exam["start"])
    left = max(0, int(left))

    components.html(
        f"""<div id="exam_timer" style="font:600 15px Inter, sans-serif;
        letter-spacing:0.3px;"></div>
        <script>
        var left = {left};
        var el = document.getElementById("exam_timer");
        function tick() {{
            var m = Math.floor(left / 60), s = left % 60;
            el.textContent = "Time left: " + m + ":" + (s < 10 ? "0" : "") + s;
            if (left > 0) {{ left--; setTimeout(tick, 1000); }}
            else {{ el.textContent = "Time is up - submit your exam."; }}
        }}
        tick();
        </script>""",
        height=30,
    )

    st.markdown("#### Multiple choice")
    for i, q in enumerate(data["mcq"]):
        st.radio(
            f"Q{i+1}. {q['question']}",
            q["choices"],
            index=None,
            key=f"exam_mcq_{i}",
        )

    if data["short"]:
        st.markdown("#### Short answers")
        st.caption("These are graded by the AI against the model answer.")
        for i, q in enumerate(data["short"]):
            st.text_area(
                f"S{i+1}. {q['question']}", key=f"exam_short_{i}", height=90
            )

    if st.button("Submit exam", type="primary", icon=":material/done_all:"):
        review_mcq = []
        mcq_flags = []
        for i, q in enumerate(data["mcq"]):
            chosen = st.session_state.get(f"exam_mcq_{i}")
            ok = bool(chosen) and chosen == q["choices"][q["answer"]]
            mcq_flags.append(ok)
            review_mcq.append({
                "question": q["question"], "lecture": q["lecture"],
                "chosen": chosen, "correct": q["choices"][q["answer"]],
                "ok": ok,
            })

        review_short = []
        short_scores = []
        for i, q in enumerate(data["short"]):
            ans = st.session_state.get(f"exam_short_{i}", "") or ""
            if not ans.strip():
                grade = {"score": 0, "feedback": "No answer given."}
            else:
                try:
                    grade = exam_mod.parse_short_grade(
                        coach_llm.invoke(
                            exam_mod.build_short_grading_prompt(
                                q["question"], q["model_answer"], ans
                            )
                        ).content
                    )
                except Exception:
                    grade = {"score": None, "feedback": ""}
            short_scores.append(grade["score"])
            review_short.append({
                "question": q["question"], "lecture": q["lecture"],
                "answer": ans, "model_answer": q["model_answer"],
                "score": grade["score"], "feedback": grade["feedback"],
            })

        n_mcq = len(data["mcq"])
        mcq_correct = sum(mcq_flags)
        graded_short = [s for s in short_scores if s is not None]
        short_avg = round(sum(graded_short) / len(graded_short)) if graded_short else 0

        mcq_pct = (100 * mcq_correct / n_mcq) if n_mcq else 0
        if data["short"]:
            score_pct = round((mcq_pct * n_mcq + short_avg * len(data["short"]))
                              / max(1, n_mcq + len(data["short"])))
        else:
            score_pct = round(mcq_pct)

        weak = exam_mod.weak_topics(data, mcq_flags, short_scores)
        weak = [w for w in weak if w["pct"] < 60]

        late = (time.time() - exam["start"]) > exam["minutes"] * 60

        st.session_state.exam_result = {
            "score_pct": score_pct,
            "n_mcq": n_mcq, "mcq_correct": mcq_correct,
            "n_short": len(data["short"]), "short_avg": short_avg,
            "weak": weak, "review_mcq": review_mcq,
            "review_short": review_short, "late": late,
        }
        st.session_state.exam = None

        hist = store.get_setting(slug, "exam_history", []) or []
        hist.append({
            "when": time.strftime("%Y-%m-%d %H:%M"),
            "score_pct": score_pct,
            "n_mcq": n_mcq, "n_short": len(data["short"]),
            "weak": ", ".join(w["lecture"] for w in weak[:3]) or "none",
        })
        store.set_setting(slug, "exam_history", hist[-15:])
        st.rerun()


def render_planner_page(res, coach_llm=None):

    slug = st.session_state.active_subject

    st.title("Study planner")
    st.caption(
        "Tell me the exam date and I spread the lectures over the days "
        "left. Check tasks off as you finish them."
    )

    if res.get("user_index") is None:
        render_empty_state(
            "calendar_month", "No slides yet",
            "Upload lecture PDFs in My Library first, then come back.",
        )
        return

    lectures = library.list_lectures(res["user_index"])
    plan = store.get_setting(slug, "study_plan", None)

    with st.container(border=True):
        c1, c2 = st.columns([2, 1])
        exam_day = c1.date_input(
            "Exam date",
            value=None,
            min_value=dt.date.today() + dt.timedelta(days=1),
        )
        c2.write("")
        c2.write("")
        if c2.button(
            "Build my plan", type="primary",
            icon=":material/calendar_month:", width="stretch",
        ):
            if not exam_day:
                st.error("Pick the exam date first.")
            else:
                try:
                    plan = planner.build_plan(lectures, exam_day)
                except ValueError as e:
                    st.error(str(e))
                else:
                    store.set_setting(slug, "study_plan", plan)
                    st.rerun()

    if not plan:
        render_empty_state(
            "calendar_month", "No plan yet",
            "Pick your exam date above and build your plan.",
        )
        return

    st.subheader(f"Exam on {plan['exam_date']}")
    _progress_slot = st.empty()

    changed = False
    for di, day in enumerate(plan["days"]):
        d = dt.date.fromisoformat(day["date"])
        label = d.strftime("%A, %d %b")
        is_today = d == dt.date.today()
        with st.container(border=True):
            st.markdown(
                f"**{label}**" + ("  (today)" if is_today else "")
            )
            for ii, item in enumerate(day["items"]):
                new_val = st.checkbox(
                    item["text"], value=bool(item.get("done")),
                    key=f"plan_{di}_{ii}",
                )
                if new_val != bool(item.get("done")):
                    item["done"] = new_val
                    changed = True

    if changed:
        store.set_setting(slug, "study_plan", plan)

    done, total = planner.plan_progress(plan)
    _progress_slot.progress(
        done / total if total else 0.0,
        text=f"{done} of {total} tasks done",
    )

    if st.button("Delete this plan", icon=":material/delete:"):
        store.set_setting(slug, "study_plan", None)
        st.rerun()


def _subject_display_name(slug):
    return next(
        (s["name"] for s in library.list_subjects() if s["slug"] == slug), slug
    )


def render_summaries_page(res, coach_llm):

    slug = st.session_state.active_subject

    st.title("Lecture summaries")
    st.caption(
        f"Subject: {_subject_display_name(slug)} - one structured summary "
        "per lecture, from the slides only."
    )

    index = res.get("user_index")

    if not index:
        st.info("This subject has no slides yet.")
        return

    if coach_llm is None:
        show_key_needed()
        return

    lectures = library.list_lectures(index)
    lecture = st.selectbox("Lecture", lectures, key="sum_lecture")

    cache_key = f"summary::{lecture}"
    cached = store.get_setting(slug, cache_key)

    label = "Regenerate summary" if cached else "Generate summary"

    if st.button(label, type="primary"):

        chunks = library.lecture_chunks(index, lecture)

        with st.spinner(
            f"Reading {len(chunks)} slides and writing the summary..."
        ):

            try:

                text = coach_llm.invoke(
                    generate.build_summary_prompt(lecture, chunks)
                ).content

                store.set_setting(slug, cache_key, {"text": text})
                cached = {"text": text}

            except Exception as e:
                st.error(f"Summary failed: {e}")

    if cached:

        st.download_button(
            "Download this summary (.md)",
            cached["text"],
            file_name=f"summary_{lecture}.md",
            mime="text/markdown",
            icon=":material/download:",
        )
        st.markdown(cached["text"])

    else:
        st.caption("No summary yet for this lecture. Generate one above.")


def render_reference_page(res, coach_llm):

    slug = st.session_state.active_subject

    st.title("Study reference")
    st.caption(
        "The key terms of each lecture, one line each, cited by page."
    )

    index = res.get("user_index")

    if not index:
        st.info("This subject has no slides yet.")
        return

    if coach_llm is None:
        show_key_needed()
        return

    lectures = library.list_lectures(index)

    with st.container(border=True):

        col1, col2 = st.columns([3, 1])

        with col1:
            lecture = st.selectbox(
                "Build the reference for", lectures, key="ref_lecture"
            )

        with col2:
            st.write("")
            build = st.button(
                "Build reference",
                type="primary",
                width="stretch",
            )

    if build:

        chunks = library.lecture_chunks(index, lecture)

        with st.spinner("Extracting the key terms..."):

            try:

                raw = coach_llm.invoke(
                    generate.build_glossary_prompt(lecture, chunks)
                ).content

                data = generate.parse_json_loose(raw)

                terms = []

                if isinstance(data, dict) and isinstance(data.get("terms"), list):
                    for t in data["terms"]:
                        if (
                            isinstance(t, dict)
                            and t.get("term")
                            and t.get("definition")
                        ):
                            terms.append({
                                "term": str(t["term"]).strip(),
                                "definition": str(t["definition"]).strip(),
                                "page": t.get("page"),
                                "lecture": lecture,
                            })

                if terms:
                    store.set_setting(
                        slug, f"glossary::{lecture}", {"terms": terms}
                    )
                    st.success(f"{len(terms)} terms saved.")
                else:
                    st.warning(
                        "The model did not return usable terms. Try again."
                    )

            except Exception as e:
                st.error(f"Failed: {e}")

    all_terms = []

    for lec in lectures:

        g = store.get_setting(slug, f"glossary::{lec}")

        if g and g.get("terms"):
            all_terms.extend(g["terms"])

    # ---------------- Formula sheet ----------------

    st.markdown("---")
    st.subheader("Formula sheet")
    st.caption(
        "Every formula from a lecture, with what each symbol means - "
        "ready for exam revision."
    )

    with st.container(border=True):

        colf1, colf2 = st.columns([3, 1])

        with colf1:
            f_lecture = st.selectbox(
                "Build the formula sheet for", lectures, key="fs_lecture"
            )

        with colf2:
            st.write("")
            f_build = st.button(
                "Build formula sheet",
                type="primary",
                width="stretch",
                icon=":material/functions:",
                key="fs_build",
            )

    if f_build:

        chunks = library.lecture_chunks(index, f_lecture)

        with st.spinner("Reading the slides and extracting the formulas..."):

            try:

                raw = coach_llm.invoke(
                    generate.build_formulas_prompt(f_lecture, chunks)
                ).content

                data = generate.parse_json_loose(raw)

                formulas = []

                if isinstance(data, dict) and isinstance(data.get("formulas"), list):
                    for t in data["formulas"]:
                        if isinstance(t, dict) and t.get("formula"):
                            formulas.append({
                                "name": str(t.get("name") or "Formula").strip(),
                                "formula": str(t["formula"]).strip().strip("$").strip(),
                                "meaning": str(t.get("meaning") or "").strip(),
                                "page": t.get("page"),
                                "lecture": f_lecture,
                            })

                store.set_setting(
                    slug, f"formulas::{f_lecture}", {"formulas": formulas}
                )

                if formulas:
                    st.success(f"{len(formulas)} formulas saved.")
                else:
                    st.info("No formulas found in this lecture.")

            except Exception as e:
                st.error(f"Failed: {e}")

    all_formulas = []

    for lec in lectures:

        fs = store.get_setting(slug, f"formulas::{lec}")

        if fs and fs.get("formulas"):
            all_formulas.extend(fs["formulas"])

    if all_formulas:

        md_lines = ["# Formula sheet", ""]

        for f in all_formulas:

            page = f" p.{f['page']}" if f.get("page") else ""

            with st.container(border=True):
                st.markdown(
                    f"**{f['name']}**  "
                    f"<span class='ref-src'>{f['lecture']}{page}</span>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"$${f['formula']}$$")
                if f.get("meaning"):
                    st.caption(f["meaning"])

            md_lines += [
                f"## {f['name']} ({f['lecture']}{page})",
                f"$${f['formula']}$$",
                f.get("meaning", ""),
                "",
            ]

        st.download_button(
            "Download the formula sheet (.md)",
            "\n".join(md_lines),
            file_name="formula_sheet.md",
            mime="text/markdown",
            icon=":material/download:",
        )



    # ---------------- Mind map ----------------

    st.markdown("---")
    st.subheader("Mind map")
    st.caption(
        "The lecture as a visual map: main topic, branches and key points. "
        "Download it as an SVG image or a Markdown outline."
    )

    with st.container(border=True):

        colm1, colm2 = st.columns([3, 1])

        with colm1:
            m_lecture = st.selectbox(
                "Build the mind map for", lectures, key="mm_lecture"
            )

        with colm2:
            st.write("")
            m_build = st.button(
                "Build mind map",
                type="primary",
                width="stretch",
                icon=":material/account_tree:",
                key="mm_build",
            )

    mm_key = f"mindmap::{m_lecture}"

    if m_build:

        chunks = library.lecture_chunks(index, m_lecture)

        with st.spinner("Reading the slides and drawing the map..."):

            try:

                raw = coach_llm.invoke(
                    mindmap.build_mindmap_prompt(m_lecture, chunks)
                ).content

                tree = mindmap.parse_mindmap(raw)

            except Exception as e:
                st.error(f"Could not build the mind map: {e}")
            else:
                store.set_setting(slug, mm_key, tree)
                st.rerun()

    mm_tree = store.get_setting(slug, mm_key)

    if mm_tree:

        svg = mindmap.render_svg(mm_tree)
        components.html(
            f'<div style="overflow:auto; background:var(--surface); '
            f'border:1px solid #E1DCD2; border-radius:10px; padding:8px">'
            f"{svg}</div>",
            height=min(640, 120 + 60 * len(mm_tree.get("children", [])) + 200),
            scrolling=True,
        )

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download as SVG",
            data=svg,
            file_name=f"mindmap-{m_lecture.replace(' ', '-')}.svg",
            mime="image/svg+xml",
            icon=":material/download:",
        )
        dl2.download_button(
            "Download as Markdown",
            data=mindmap.to_markdown(mm_tree),
            file_name=f"mindmap-{m_lecture.replace(' ', '-')}.md",
            mime="text/markdown",
            icon=":material/download:",
        )



    if not all_terms:
        st.info("No reference built yet. Pick a lecture above and build it.")
        return

    query = st.text_input("Filter terms", placeholder="e.g. clustering")

    shown = all_terms

    if query.strip():
        q = query.strip().lower()
        shown = [
            t for t in all_terms
            if q in t["term"].lower() or q in t["definition"].lower()
        ]

    st.caption(f"{len(shown)} of {len(all_terms)} terms")

    if all_terms:

        import csv
        import io as _io

        _buf = _io.StringIO()
        _w = csv.writer(_buf)
        _w.writerow(["term", "definition", "lecture", "page"])

        for t in all_terms:
            _w.writerow([t["term"], t["definition"], t["lecture"], t.get("page") or ""])

        st.download_button(
            "Download the whole reference (.csv)",
            _buf.getvalue(),
            file_name="study_reference.csv",
            mime="text/csv",
            icon=":material/download:",
        )

    for t in shown:

        page = f" p.{t['page']}" if t.get("page") else ""

        with st.container(border=True):
            st.markdown(
                f"**{t['term']}**  "
                f"<span class='ref-src'>{t['lecture']}{page}</span>",
                unsafe_allow_html=True,
            )
            st.write(t["definition"])

def render_roadmap_page(res, coach_llm):

    slug = st.session_state.active_subject

    st.title("Study roadmap")
    st.caption("A plan built from your lectures and your quiz results.")

    index = res.get("user_index")

    if not index:
        st.info("This subject has no slides yet.")
        return

    if coach_llm is None:
        show_key_needed()
        return

    lectures = library.list_lectures(index)

    if st.button("Build / refresh my roadmap", type="primary", icon=":material/route:"):

        with st.spinner("Analyzing your results and lectures..."):

            try:

                raw = coach_llm.invoke(
                    generate.build_roadmap_prompt(
                        _subject_display_name(slug),
                        lectures,
                        store.topic_stats(slug),
                        store.recent_mistakes(slug, 8),
                    )
                ).content

                data = generate.parse_json_loose(raw)

                if (
                    isinstance(data, dict)
                    and isinstance(data.get("steps"), list)
                    and data["steps"]
                ):
                    store.set_setting(slug, "roadmap", data)
                else:
                    st.warning(
                        "The model did not return a usable plan. Try again."
                    )

            except Exception as e:
                st.error(f"Failed: {e}")

    data = store.get_setting(slug, "roadmap")

    if not data:

        st.info(
            "No roadmap yet. Build one above - after a few quizzes it "
            "will also use your results."
        )
        return

    badges = {"high": "High priority", "medium": "Medium priority", "low": "Low priority"}

    for i, step in enumerate(data.get("steps", []), start=1):

        if not isinstance(step, dict):
            continue

        priority = str(step.get("priority", "medium")).lower()

        with st.container(border=True):
            st.markdown(
                f"**{i}. {step.get('lecture', '?')}**  ·  "
                f"{badges.get(priority, 'Medium priority')}"
            )
            if step.get("goal"):
                st.caption(step["goal"])

    if data.get("advice"):
        st.info(data["advice"])


if page == REVIEW_PAGE:

    render_review_page()
    st.stop()

if page == SETTINGS_PAGE:

    render_settings_page()
    st.stop()



if res.get("empty"):

    st.info(
        "This subject has no slides yet. "
        "Open My Library in the sidebar and upload a PDF."
    )
    st.stop()


# =====================================================================
# 12) QUIZ PAGE
# =====================================================================

if page == "Quiz":

    if quiz_llm is None:

        show_key_needed()
        st.stop()

    render_quiz_page(
        res=res,
        quiz_llm=quiz_llm,
        explain_llm=explain_llm,
        n_lectures=len(lectures),
        n_slides=n_slides
    )

    # IMPORTANT:
    # Stop here so Explain Topic does not also execute.
    st.stop()


# =====================================================================
# 12b) FLASHCARD PAGE
# =====================================================================

if page == "Flashcards":

    if flashcard_llm is None:

        show_key_needed()
        st.stop()

    render_flashcards_page(
        res=res,
        flashcard_llm=flashcard_llm,
        explain_llm=explain_llm,
        n_lectures=len(lectures),
        n_slides=n_slides
    )

    # IMPORTANT:
    # Stop here so Explain Topic does not also execute.
    st.stop()


# =====================================================================
# 12e) TUTOR PAGE
# =====================================================================

if page == "Tutor":

    if explain_llm is None:

        show_key_needed()
        st.stop()

    render_tutor_page(res, explain_llm)

    st.stop()


# =====================================================================
# 12g) RECORDINGS PAGE
# =====================================================================

if page == "Recordings":

    render_recordings_page(res, explain_llm)

    st.stop()


# =====================================================================
# 12i) SCAN PAGE
# =====================================================================

if page == "Scan":

    render_scan_page(res, explain_llm)

    st.stop()


# =====================================================================
# 12k) SOURCES PAGE
# =====================================================================

if page == "Sources":

    render_sources_page(res, explain_llm)

    st.stop()


# =====================================================================
# 12m) HEALTH PAGE
# =====================================================================

if page == "Health":

    render_health_page(res, explain_llm)

    st.stop()


# =====================================================================
# 12c) SUMMARIES / REFERENCE / ROADMAP PAGES
# =====================================================================

for _new_page, _renderer in (
    ("Exam", render_exam_page),
    ("Planner", render_planner_page),
    (SUMMARY_PAGE, render_summaries_page),
    (REFERENCE_PAGE, render_reference_page),
    (ROADMAP_PAGE, render_roadmap_page),
):

    if page == _new_page:

        _renderer(res, coach_llm)
        st.stop()


# =====================================================================
# 13) EXPLAIN TOPIC PAGE
# =====================================================================


top_bar(
    len(lectures),
    n_slides
)


# =====================================================================
# 14) Input
# =====================================================================

typed_question = st.chat_input(
    "Ask about a lecture topic...",
    accept_file=False,
    accept_audio=False,
)

new_question = typed_question


# =====================================================================
# 15) Home screen
# =====================================================================

if st.session_state.question is None:

    st.markdown(
        """
<div class="hero">

  <h1>
    Turn Your <span class="hl">Lectures</span> Into<br>
    Clear <span class="hl">Answers</span>
  </h1>

  <p>
    Explained from your slides, cited by page.
    Head to the Quiz page to test yourself after.
  </p>

</div>
""",
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
<div class="stage">

  {buddy_html()}

</div>
""",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='try-label'>Try one:</div>",
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(
        3,
        gap="small"
    )

    for col, example in zip(
        [col1, col2, col3],
        EXAMPLE_QUESTIONS
    ):

        if col.button(example, width="stretch"):

            new_question = example

    task_card(
        "Ready",
        [
            f"{len(lectures)} lectures indexed",
            "Ask in English or Arabic"
        ],
        floating=True
    )


# =====================================================================
# 16) New question
# =====================================================================

if new_question:

    if explain_llm is None:

        show_key_needed()

    elif answer_question(
        new_question,
        res,
        explain_llm,
        related_llm
    ):

        st.rerun()


# =====================================================================
# 17) Answer screen
# =====================================================================

if st.session_state.question is not None:

    left, right = st.columns(
        [1, 2.3],
        gap="large"
    )

    # ---------------------------------------------------------------
    # Left
    # ---------------------------------------------------------------

    with left:

        st.markdown(
            f"<div class='stage small'>{buddy_html()}</div>",
            unsafe_allow_html=True
        )

        lecture_names = []

        for c in st.session_state.chunks:

            if c["lecture"] not in lecture_names:

                lecture_names.append(
                    c["lecture"]
                )

        not_found = is_not_in_lectures(
            st.session_state.answer
        )

        if not_found:

            task_card(
                "Not in the lectures",
                [
                    "Try a topic from the course",
                    f"{len(lectures)} lectures indexed"
                ]
            )

        elif st.session_state.chunks:

            task_card(
                "Explain",
                [
                    f"{len(st.session_state.chunks)} slides found",
                    "From: " + ", ".join(lecture_names)
                ]
            )

    # ---------------------------------------------------------------
    # Right
    # ---------------------------------------------------------------

    with right:

        _past_turns = (st.session_state.get("conv_turns") or [])[:-1]

        for _t in _past_turns[-6:]:

            with st.container(border=True):
                st.markdown(f"**{_t['q']}**")
                st.markdown(generate.fix_math(highlight_citations(_t["a"])))

        st.markdown(
            f"""
<div class='question-bubble'>
    {html.escape(st.session_state.question)}
</div>
""",
            unsafe_allow_html=True
        )

        with st.container(
            border=True
        ):

            st.markdown(
                generate.fix_math(
                    highlight_citations(
                        st.session_state.answer
                    )
                )
            )

            if st.session_state.get("web_notice"):
                st.info(st.session_state.web_notice, icon=":material/travel_explore:")

            st.download_button(
                "Save as a note (.md)",
                f"# {st.session_state.question}\n\n"
                + st.session_state.answer,
                file_name="note.md",
                mime="text/markdown",
                icon=":material/download:",
            )

            if not not_found:

                show_sources(
                    st.session_state.chunks
                )

        # -----------------------------------------------------------
        # No topic found
        # -----------------------------------------------------------

        if not_found:

            st.info(
                "This topic is not in the lectures. "
                "Ask about a topic from the course."
            )

        else:

            # ---------------------------------------------------
            # Related concepts ("You may also want to learn")
            # ---------------------------------------------------

            if st.session_state.related_concepts:

                st.markdown(
                    "<div class='try-label'>"
                    "You may also want to learn:"
                    "</div>",
                    unsafe_allow_html=True
                )

                concepts = st.session_state.related_concepts

                for row_start in range(0, len(concepts), 3):

                    row = concepts[row_start:row_start + 3]

                    concept_cols = st.columns(3)

                    for col, concept in zip(concept_cols, row):

                        if col.button(
                            f"{concept}",
                            icon=":material/chevron_right:",
                            key=f"concept_{concept}",
                            width="stretch"
                        ):

                            if answer_question(
                                concept,
                                res,
                                explain_llm,
                                related_llm
                            ):

                                st.rerun()

            # ---------------------------------------------------
            # Jump straight into a quiz or flashcards on this
            # same topic, using the question just asked.
            # ---------------------------------------------------

            st.markdown("")

            qcol, fcol = st.columns(2)

            with qcol:

                if st.button(
                    "Quiz me on this",
                    icon=":material/quiz:",
                    width="stretch"
                ):

                    st.session_state.quiz_topic = (
                        st.session_state.question
                    )
                    st.session_state.quiz_topic_input = (
                        st.session_state.question
                    )
                    st.session_state.quiz_count = N_QUIZ_QUESTIONS

                    reasons = make_quiz(
                        res,
                        quiz_llm
                    )

                    if not st.session_state.quiz:

                        show_quiz_error(reasons)

                    else:

                        st.session_state.pending_page = "Quiz"
                        st.rerun()

            with fcol:

                if st.button(
                    "Flashcards on this",
                    icon=":material/style:",
                    width="stretch"
                ):

                    st.session_state.flashcard_topic = (
                        st.session_state.question
                    )
                    st.session_state.flashcard_topic_input = (
                        st.session_state.question
                    )
                    st.session_state.flashcard_count = (
                        FLASHCARD_DEFAULT_COUNT
                    )

                    reasons = make_flashcards(
                        res,
                        flashcard_llm
                    )

                    if not st.session_state.flashcards:

                        st.warning(
                            "I couldn't create flashcards for this "
                            "topic. Try asking about it differently."
                        )

                        with st.expander(
                            "Why? (details)"
                        ):

                            for reason in reasons:
                                st.caption(reason)

                    else:

                        st.session_state.pending_page = "Flashcards"
                        st.rerun()

    # ---------------------------------------------------------------
    # Timing
    # ---------------------------------------------------------------

    timing = (
        st.session_state.timing
    )

    st.markdown(
        f"""
<div class='stats'>
    Search {timing.get('search', 0):.2f}s
    ·
    Answer {timing.get('answer', 0):.2f}s
</div>
""",
        unsafe_allow_html=True
    )

    # ---------------------------------------------------------------
    # Concept map (session-wide, built from every topic the student
    # asked about and the related concepts each one surfaced)
    # ---------------------------------------------------------------

    if st.session_state.concept_edges:

        with st.expander(
            "Concept map (this session)"
        ):

            dot = build_concept_graph_dot(
                st.session_state.concept_edges
            )

            st.graphviz_chart(
                dot,
                width="stretch"
            )

            if st.button(
                "Clear map"
            ):

                st.session_state.concept_edges = []
                st.rerun()