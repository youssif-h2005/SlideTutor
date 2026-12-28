# HCIA-AI Study Assistant

A study assistant that answers from your own lecture slides and shows the page it came from. Upload the PDFs of a course, ask questions in English or Arabic, and get an answer grounded in the slides, the web, the model's own knowledge, or a mix you choose. Then test yourself: quizzes, a timed exam, flashcards with spaced repetition, summaries, a reference of key terms, and a study plan built from your results.

**Live demo:** https://hcia-ai-study-assistant-bnjr4krss9dayf2jktd973.streamlit.app/

![Home screen of the Study Assistant](assets/screenshot_home.png)

Built by **[Youssif Elkomy](https://github.com/youssif-h2005)** as the final project of the NTI / Huawei Egyptian Talent Academy AI track.

---

## What it does

| Page | What it does |
| --- | --- |
| **Explain Topic** | Hybrid search (meaning + words, with a free local reranker) over your slides, then an answer with citations like `[K-means p.21]`. Sources are your choice: **Lectures only**, **Web only**, **AI only**, **Lectures + Web**, or **Lectures + Web + AI**, with each part marked. Every chat is saved, and "View slide" shows the actual slide. |
| **Quiz** | 1 to 25 multiple-choice questions per batch, written only from your slides in the HCIA-AI exam style. "Add more questions" keeps going, and questions you have already met never repeat. |
| **Exam** | A timed mock exam from the lectures you pick. Multiple choice is graded by the app, short answers are graded by the model and labelled as such, and you get a weak-topic report and exam history. |
| **Flashcards** | Key points from the slides, with a spaced-repetition schedule and an Anki export. |
| **Summaries** | One structured summary per lecture: overview, main ideas, key terms, exam points, cited by page. |
| **Reference** | The key terms of each lecture with one-line definitions and page numbers, filterable. |
| **Roadmap** | An ordered study plan built from your lectures and your quiz results. |
| **Planner** | Pick the exam date and the lectures are spread over the days left, with tasks to tick off. |
| **My Library** | Several subjects, PDF uploads, rename, delete, per-subject settings. |
| **Dashboard** | Accuracy per topic, progress over time, your mistakes, weakness analysis, and one-click "quiz me on my weakest topic". |
| **Review** | Due flashcards and the questions you got wrong. |
| **Settings** | Provider and model, answer language (English or Arabic), style, quiz and flashcard defaults, backup and restore. |

Also included: formula sheets, mind maps (SVG or Markdown export), six themes with an accent colour picker, and a concept map of everything you asked in a session.

## Bring your own lectures

The app starts with one **sample lecture** so you can try every page immediately. It is written for this project and released under CC BY 4.0 (see [Licence](#licence)).

For a real course, add your own PDFs in two ways:

1. **Upload in My Library.** Each page becomes one searchable chunk. This is the normal path, and nothing leaves the machine except the slide text sent to the model provider you picked.
2. **Commit them in the repo** under `data/<Subject Name>/*.pdf`. Free hosting wipes the disk when the app sleeps, so the PDFs in the repo are indexed again on every start. A subject or file you delete in the app stays deleted; syncing never brings it back.

Your course material stays yours. The licence below covers the code and the sample lecture only.

## Models: free, and your choice

Groq and Google Gemini both have a free tier and need only an API key. Hugging Face is supported but not free: it needs a PRO account or purchased credits.

| Provider | Free-tier models (checked December 2026) | Key |
| --- | --- | --- |
| Groq (free) | `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` (preview) | [console.groq.com/keys](https://console.groq.com/keys) |
| Google Gemini (free) | `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.1-flash-lite` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| Hugging Face (paid) | any Inference Providers model | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |

You can also type any other model id, or paste your own key in Settings (session only, never saved). Web search uses [Tavily](https://app.tavily.com) (free tier) and is only needed for the Web modes.

## Accuracy

Measured, not estimated. Every number below can be reproduced with a script in this repo.

| Measurement | When | Result | Reproduce with |
| --- | --- | --- | --- |
| Real HCIA-AI exam bank, 129 questions, full course indexed | Nov 2026 | 76 correct (58.9%), 9 wrong (7.0%), 44 answered "not in lectures" (34.1%). Of the 85 it attempted, 89.4% were correct. | `python eval_bank.py` |
| Retrieval on a 24-question labelled set | Nov 2026 | Hit@3 83% hybrid, 88% with the reranker | notebook `Study_Assistant_Pipeline.ipynb` |
| Retrieval on 16 paraphrased questions | Dec 2026 | Keyword-only Hit@3 88%. Dense + reranker: Hit@1 94%, Hit@3 100%. | `python eval_retrieval.py --mode full` |

How to read them:

- The bank evaluation asks the real exam questions. A third coming back as "not in lectures" is the main quality gap: either retrieval misses the slide or the model is too quick to refuse. Wrong answers are rare (7%).
- The 16-question set is a smoke set, not a benchmark: one question is worth 6 points, so treat it as a floor, not a score. The questions are paraphrased, not copied from the slides, so shared keywords alone do not find the page.
- CI runs the keyword-only retrieval eval with a floor, so a change that breaks retrieval fails the build. Run `--mode full` yourself after touching retrieval, chunking or the embedding model.

The retrieval path in short: each slide page is one chunk, embedded with `BAAI/bge-small-en-v1.5`. A query is scored 0.5 dense + 0.5 TF-IDF, the top 10 are re-scored by the free `cross-encoder/ms-marco-MiniLM-L-6-v2` running on CPU, and the top 3 to 5 go to the model. Citations the model invents are dropped before the answer is shown. An Arabic question is first rewritten by the model into a few English search phrases, each is searched, and the hits are merged and reranked once, because the index itself is English.

## Run it locally

```
pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml
python -m streamlit run app.py
```

Python 3.11. Add at least one API key to `.streamlit/secrets.toml` (or `.env`). The first start downloads two small models: the embedding model (about 130 MB) and the reranker (about 90 MB). Both then load from cache.

## Deploy on Streamlit Community Cloud (free)

1. Push the repo to GitHub. It can stay private; Streamlit only needs read access to it.
2. On [share.streamlit.io](https://share.streamlit.io), create an app from the repo, branch `feature/study-system`, main file `app.py`, Python 3.11.
3. In the app's **Settings, Secrets**, add the lines from `.streamlit/secrets.toml.example` with your keys.
4. Open the app once and wait for the first start: it loads the models and indexes anything in `data/`.

No API key is ever stored in the repo. Keys are read from the app Secrets, a local `.env`, or the key a visitor pastes in Settings for their own session.

### Keeping lectures on free hosting

Streamlit Community Cloud wipes the disk when the app sleeps or restarts, so uploaded PDFs disappear. Two free ways to keep them: commit them in `data/<Subject>/` as described above, or use **Settings, Backup and restore** to download one zip with everything (subjects, PDFs, progress, chat history) and restore it later.

## Tests and CI

```
python tests/test_answer_modes.py
python tests/test_chat.py
python tests/test_exam_tools.py
python tests/test_seed_backup.py
python tests/test_retrieval.py
python eval_retrieval.py --mode tfidf
```

The tests need `reportlab` (it draws the PDFs the tests index). GitHub Actions runs all of them on every push and pull request, plus the keyword-only retrieval eval with a floor.

## Project layout

```
app.py                     the Streamlit app
core/                      library, storage, retrieval, LLM providers, generators
  retrieval.py             Arabic query expansion and result merging
  library.py               subjects, PDF indexing, hybrid search
  store.py, cards.py       SQLite progress and the spaced-repetition schedule
  generate.py, exam.py     prompts and parsing for answers, quizzes, exams
assets/                    theme, screenshots, evaluation charts
data/                      lecture PDFs committed for free hosting (one sample lecture ships)
.streamlit/                theme and the secrets example
tests/                     test scripts and the retrieval eval labels
eval_bank.py               re-run the exam-bank evaluation with any provider
eval_retrieval.py          retrieval Hit@1 / Hit@3 on labelled questions
Study_Assistant_Pipeline.ipynb  the original build and evaluation notebook
```

## Licence

The code is released under the [MIT licence](LICENSE).

The sample lecture in `data/Sample Lecture/` is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Lecture PDFs you add yourself are not covered by either licence: they stay under whatever rights their author gives them.