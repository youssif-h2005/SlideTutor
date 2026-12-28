# HCIA-AI Study Assistant

A retrieval-augmented study assistant for the HCIA-AI course. It indexes your lecture
PDFs, answers questions strictly from the slides and cites the page each answer came
from, then turns the same index into quizzes, flashcards, summaries, a reference, a
formula sheet, mind maps and an exam-mode report.

![Home screen of the Study Assistant](assets/screenshot_home.png)

**Live demo:** https://hcia-ai-study-assistant-bnjr4krss9dayf2jktd973.streamlit.app/

Built by **[Youssif Elkomy](https://github.com/youssif-h2005)** as the final project of the
NTI / Huawei Egyptian Talent Academy AI track, and used for the HCIA-AI course.

---

## Why it exists

- The course is **24 PDFs, 1,105 pages**. Finding the slide that explains one idea means scrolling through hundreds of pages.
- A general chatbot answers from the internet, not from the slides, and can be confidently wrong.

So retrieval does the finding, and the model is only allowed to answer from what was retrieved.

## What it does

| Page | What it does |
| --- | --- |
| **Explain Topic** | Hybrid search (dense + TF-IDF, with a free local cross-encoder reranker) over the slides, then a grounded answer with citations like `[K-means p.21]` and a viewer for the cited slide. Answer sources are your choice: **Lectures only**, **Web only**, **AI only**, **Lectures + Web**, or **Lectures + Web + AI**, each section marked. |
| **Quiz** | 1–25 multiple-choice questions per batch, written only from the slides in the HCIA-AI exam style (few-shot from the real question bank). "Add more" keeps generating new batches and never repeats a question you have already met, across sessions. |
| **Flashcards** | Key points from the slides, with spaced-repetition review. |
| **Summaries** | One structured summary per lecture (overview, main ideas, key terms, exam points), cited by page. |
| **Reference** | The key terms of each lecture with one-line definitions and page numbers. |
| **Roadmap** | An ordered study plan built from the lectures and your quiz results. |
| **Dashboard** | Accuracy per topic, progress over time, your mistakes, weakness analysis, and a one-click "quiz me on my weakest topic". |
| **Settings** | AI provider and model, answer language (English / Arabic), style, quiz and flashcard defaults. |

## Accuracy (measured, not guessed)

- **Retrieval Hit@3** on 24 hand-labelled questions: **83%** hybrid, **88% with the reranker** (paraphrased questions: 69% → 77%). The reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) is free and runs locally on CPU.
- **Bank evaluation** (`bank_eval_results.json`, 129 real HCIA questions): 76 correct (58.9%), 9 wrong (7.0%), 44 not covered by the lectures (34.1%); of the 85 attempted, **89.4% correct**.
- Re-run the bank evaluation with any provider: `python eval_bank.py`.

## How it works

1. Create a subject and upload lecture PDFs in **My Library**. Each page becomes one chunk; a local embedding model (`BAAI/bge-small-en-v1.5`) indexes them.
2. Retrieval is hybrid: 0.5 dense + 0.5 TF-IDF over the top candidates, then a cross-encoder reranks the top 10 (optional, on by default).
3. The LLM answers only from the retrieved slides and cites them, or from the sources you picked.
4. `Study_Assistant_Pipeline.ipynb` documents the original indexing pipeline, the EDA and the evaluations on the course's 24 PDFs.

## Models: free, and your choice

Groq and Google Gemini have free tiers and need only an API key:

| Provider | Example free-tier models | Key |
| --- | --- | --- |
| Groq | `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` | [console.groq.com/keys](https://console.groq.com/keys) |
| Google Gemini | `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.1-flash-lite` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| Hugging Face | any Inference Providers model (needs a paid account) | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |

You can also type any other model id, or paste your own key in Settings for the session only
(it is never written to disk). Web search uses [Tavily](https://app.tavily.com) (free tier) and
is only needed for the web modes.

No API key is stored in this repository. Keys are read from `.streamlit/secrets.toml`
locally (git-ignored) or from the app's Secrets on Streamlit Community Cloud; see
`.streamlit/secrets.toml.example`.

## Run it locally

```
pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then add one key
python -m streamlit run app.py
```

## Deploy it for free

1. Fork or clone this repo.
2. On [share.streamlit.io](https://share.streamlit.io), create an app from the repo with `app.py` as the main file.
3. In the app's **Settings → Secrets**, paste the lines from `.streamlit/secrets.toml.example` with your key.

Streamlit Community Cloud wipes the disk when an app sleeps, so uploaded PDFs disappear.
Two free ways around it, both built in:

1. **Commit the PDFs:** put them in `data/<Subject Name>/` and push. On startup the app indexes any PDF it has not seen yet.
2. **Backup and restore:** Settings → Backup and restore exports one zip with subjects, PDFs, progress and chat history.

## Project layout

```
app.py                          the Streamlit app
core/                           library, storage, retrieval, LLM providers, generators
assets/                         theme, screenshots, evaluation charts
.streamlit/config.toml          theme
.streamlit/secrets.toml.example the keys to fill in
eval_bank.py                    re-run the HCIA question-bank evaluation
tests/                          unit tests for the answer modes, chat store, exam tools, seed/backup
Study_Assistant_Pipeline.ipynb  build and evaluation notebook
```

---

Built by [Youssif Elkomy](https://github.com/youssif-h2005) · [LinkedIn](https://www.linkedin.com/in/youssif-elkomy-35985b308)
