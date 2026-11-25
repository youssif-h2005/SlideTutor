# HCIA-AI Study Assistant

A study assistant built on our NTI lecture slides.
Upload your lecture PDFs, ask about any topic and get an answer from your slides (with the page it came from), the web, the AI, or a mix you choose.
Then test yourself with unlimited exam-style quizzes, flashcards with spaced repetition, lecture summaries, a study reference, and a roadmap built from your own results.

NTI AI graduation project · Kareem · Basmala · Youssif

![Home screen of the Study Assistant](assets/screenshot_home.png)

---

## What the app does

Pages in the sidebar:

| Page | What it does |
| --- | --- |
| **Explain Topic** | Hybrid search (meaning + words, with a free local reranker) over your slides, then a grounded answer with citations like `[K-means p.21]`. Answer sources are your choice: **Lectures only**, **Web only**, **AI only**, **Lectures + Web**, or **Lectures + Web + AI** (each part is marked). |
| **Quiz** | 1–25 multiple-choice questions per batch, written only from your slides, in the HCIA-AI exam style (few-shot from the real question bank). "Add more questions" keeps generating new batches — questions you have already met are never repeated, across sessions. |
| **Flashcards** | Key points from the slides, with spaced-repetition review on the Review page. |
| **Summaries** | One structured summary per lecture (overview, main ideas, key terms, exam points), cited by page. |
| **Reference** | The key terms of each lecture with one-line definitions and page numbers, filterable. |
| **Roadmap** | An ordered study plan built from your lectures and your quiz results, with priorities. |
| **Dashboard** | Accuracy per topic, progress over time, your mistakes, weakness analysis, and one-click "quiz me on my weakest topic". |
| **Settings** | Pick the AI provider and model, answer language (English / Arabic), style, quiz and flashcard defaults. |

## Models: free, and your choice

Groq and Google Gemini have a free tier and need only an API key
(Hugging Face is also supported, but it has no free tier: it needs a PRO account or purchased credits):

| Provider | Free-tier models (verified November 2026) | Key |
| --- | --- | --- |
| Groq (free) | `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` | [console.groq.com/keys](https://console.groq.com/keys) |
| Google Gemini (free) | `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.1-flash-lite` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| Hugging Face (paid) | any Inference Providers model | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |

You can also type any other model id, or paste your own key in Settings (session only, never saved).
Web search uses [Tavily](https://app.tavily.com) (free tier) and is only needed for the "Web" modes.

## Accuracy (measured, not guessed)

- **Retrieval Hit@3** on 24 hand-labeled questions: 83% hybrid, **88% with the reranker** (paraphrased questions 69% → 77%). The reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) is free and runs locally on CPU.
- **Bank evaluation** (`bank_eval_results.json`, 129 real HCIA questions): 76 correct (58.9%), 9 wrong (7.0%), 44 not in lectures (34.1%); of the attempted 85, 89.4% correct.
- Re-run the bank evaluation with any provider: `python eval_bank.py` (see the file's docstring).

## Run it

Locally:

```
pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # add your key
python -m streamlit run app.py
```

On Streamlit Community Cloud (free):

1. Push this repo to GitHub (it can stay **Private**).
2. On [share.streamlit.io](https://share.streamlit.io), create an app from the repo, main file `app.py`.
3. In the app's **Settings → Secrets**, paste the lines from `.streamlit/secrets.toml.example` with your key.

No API key is ever stored in the repo.

## Keeping your lectures on free hosting

Streamlit Community Cloud wipes the disk when the app sleeps or restarts, so uploaded PDFs disappear. Two free ways to never lose them:

1. **Commit them in the repo (recommended):** put your PDFs in `data/<Subject Name>/` (one folder per subject) and push. On every startup the app indexes any PDF it has not seen yet, automatically. Deleting a subject or file in the app stays deleted - syncing never brings it back.
2. **Backup and restore:** in **Settings -> Backup and restore**, download one zip with everything (subjects, PDFs, progress, chat history) and restore it anytime.

## What's inside

- **Explain Topic**: ask anything; answers cite the slide pages, understand follow-up questions, and every chat is saved (reopen, continue, delete, export as Markdown). "View slide" under any answer shows the actual slide image.
- **Quiz + Exam mode**: quick quizzes per topic, or a timed mock exam from the lectures you pick (MCQ graded exactly by the app, short answers AI-graded and labelled, weak-topic report, exam history).
- **Flashcards + Review**: spaced repetition with your own schedule.
- **Summaries, Reference, Formula sheet, Mind maps**: per lecture, one click each. Mind maps export as SVG or Markdown.
- **Study planner**: pick the exam date, get the lectures spread over the days left, check tasks off.
- **Themes**: Classic, Dark, Slate, Ocean, Forest, Original, plus an accent color picker.
- **Library**: multiple subjects, rename, delete, per-subject settings.

## How it works

1. You create a subject and upload lecture PDFs (**My Library**). Each page becomes one chunk; a local embedding model (`BAAI/bge-small-en-v1.5`) indexes them.
2. Retrieval is hybrid: 0.5 dense + 0.5 TF-IDF, then a cross-encoder reranks the top 10 (optional, on by default).
3. The LLM answers only from the retrieved slides (and cites them), or from the sources you picked.
4. The notebook `Study_Assistant_Pipeline.ipynb` documents the original indexing pipeline, EDA and evaluations on the course's 24 PDFs (`pages.json`, `rag_db/`, `question_bank.json`).

## Project layout

```
app.py                      ← the Streamlit app
core/                       ← library, storage, flashcards, bank, LLM providers, generators
assets/                     ← theme, screenshots, evaluation charts
.streamlit/config.toml      ← theme
eval_bank.py                ← re-run the HCIA bank evaluation
Study_Assistant_Pipeline.ipynb  ← build + evaluation notebook
```
