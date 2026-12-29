# SlideTutor

SlideTutor turns a course's lecture slides into a study tool: ask a question and get an
answer grounded in the slides with the page it came from, then test yourself with quizzes,
a timed exam, flashcards with spaced repetition, summaries, a reference of key terms and a
study plan built from your own results. It answers in English or Arabic.

**Live demo:** https://slidetutor-yk.streamlit.app/

![Home screen of SlideTutor](assets/screenshot_home.png)

SlideTutor started as a three-person graduation project, built with **Kareem Mostafa** and
**Basmala Mohamed**. This repository is Youssif Elkomy's own continued version of it: the RAG
work, the tutor, recordings, scanning and the deployment were built on top of that shared
starting point.

SlideTutor is an independent project by **[Youssif Elkomy](https://github.com/youssif-h2005)**.
It is a personal project: it is not affiliated with, endorsed by, or sponsored by Huawei, NTI,
or any course it has been used with. The only course material in this repository is the sample
lecture in `data/`, which was written for the project and is released under CC BY 4.0.

---

## What it does

| Page | What it does |
| --- | --- |
| **Explain Topic** | Hybrid search (meaning + words, with a free local reranker) over your slides, then an answer with citations like `[K-means p.21]`. Sources are your choice: **Lectures only**, **Web only**, **AI only**, **Lectures + Web**, or **Lectures + Web + AI**, with each part marked. Every chat is saved, and "View slide" shows the actual slide. |
| **Quiz** | 1 to 25 multiple-choice questions per batch, written only from your slides. "Add more questions" keeps going, and questions you have already met never repeat. |
| **Exam** | A timed mock exam from the lectures you pick. Multiple choice is graded by the app, short answers are graded by the model and labelled as such, and you get a weak-topic report and exam history. |
| **Flashcards** | Key points from the slides, with a spaced-repetition schedule and an Anki export. |
| **Summaries** | One structured summary per lecture: overview, main ideas, key terms, exam points, cited by page. |
| **Reference** | The key terms of each lecture with one-line definitions and page numbers, filterable. |
| **Roadmap** | An ordered study plan built from your lectures and your quiz results. |
| **Planner** | Pick the exam date and the lectures are spread over the days left, with tasks to tick off. |
| **My Library** | Your own private library: several subjects, PDF uploads, rename, delete, per-subject settings. |
| **Review** | Due flashcards and the questions you got wrong. |
| **Settings** | Provider and model, answer language (English or Arabic), style, quiz and flashcard defaults, backup and restore. |

Also included: formula sheets, mind maps (SVG or Markdown export), six themes with an accent
colour picker, and a concept map of everything you asked in a session.

## Bring your own lectures

The app starts with one **sample lecture** so every page can be tried immediately. It was
written for this project and is released under CC BY 4.0 (see [Licence](#licence)).

Every visitor gets a **private library of their own**. The app gives each browser a random
visitor id, kept in the page URL (`?v=...`), and everything that visitor does is stored under
`user_data/visitors/<visitor id>/`: their subjects and PDFs, the search index, their quiz
answers and progress, their saved chats. Two people who open the same link never see or
change each other's work, and the sample lecture is copied into each new library, where the
visitor can delete it without affecting anyone else.

A library has a budget (50 MB and 12 subjects per visitor) and old visitor folders are
dropped once the disk budget is reached, so one visitor cannot fill the free host.

For a real course, add your own PDFs in two ways:

1. **Upload in My Library.** Each page becomes one searchable chunk. This is the normal path, and nothing leaves the machine except the slide text sent to the model provider you picked.
2. **Commit them in the repo** under `data/<Subject Name>/*.pdf`. Free hosting wipes the disk when the app sleeps, so the PDFs in the repo are indexed again on every start. A subject or file you delete in the app stays deleted; syncing never brings it back.

Your course material stays yours. The licence below covers the code and the sample lecture only.

## Models: free, and your choice

Groq and Google Gemini both have a free tier and need only an API key. Hugging Face is
supported but not free: it needs a PRO account or purchased credits.

| Provider | Free-tier models (checked December 2026) | Key |
| --- | --- | --- |
| Groq (free) | `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` (preview) | [console.groq.com/keys](https://console.groq.com/keys) |
| Google Gemini (free) | `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.1-flash-lite` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| Hugging Face (paid) | any Inference Providers model | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |

You can also type any other model id, or paste your own key in Settings (session only, never
saved). Web search uses [Tavily](https://app.tavily.com) (free tier) and is only needed for
the Web modes.

## How retrieval works

Each slide page is one chunk, embedded with `BAAI/bge-small-en-v1.5`. A query is scored
0.5 dense + 0.5 TF-IDF, the top 10 are re-scored by the free
`cross-encoder/ms-marco-MiniLM-L-6-v2` running on CPU, and the top 3 to 5 go to the model.
Citations the model invents are dropped before the answer is shown. An Arabic question is
first rewritten by the model into a few English search phrases, each is searched, and the
hits are merged and reranked once, because the index itself is English.

## Accuracy

Measured during development on a 24-question hand-labelled set: retrieval **Hit@3 83%**
hybrid, **88% with the reranker** (paraphrased questions 69% → 77%).

That labelled set points at a private course index and is not in this repository, so the
number is reported rather than reproducible here. CI runs the same eval on the sample
lecture instead (`--corpus sample`, 12 slides, 12 labelled questions): **Hit@3 100%, Hit@1
83%** with the keyword half alone, held to a floor of 90% so a change that breaks retrieval
fails the build. With `pages.json` present, `--corpus course` scores the private set.

## Run it locally

Python 3.11.

```
pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # add one API key
python -m streamlit run app.py
```

The first start downloads two small models: the embedding model (about 130 MB) and the
reranker (about 90 MB). Both then load from cache.

## Deploy on Streamlit Community Cloud (free)

1. Push the repo to GitHub. It can stay private; Streamlit only needs read access to it.
2. On [share.streamlit.io](https://share.streamlit.io), create an app from the repo, branch `feature/study-system`, main file `app.py`, Python 3.11.
3. In the app's **Settings, Secrets**, add the lines from `.streamlit/secrets.toml.example` with your keys.
4. Open the app once and wait for the first start: it loads the models and indexes anything in `data/`.

No API key is stored in the repo. Keys are read from the app Secrets, a local `.env`, or the
key a visitor pastes in Settings for their own session.

### Keeping lectures on free hosting

Streamlit Community Cloud wipes the disk when the app sleeps or restarts, so uploaded PDFs
disappear. Two free ways to keep them: commit them in `data/<Subject>/` as described above,
or use **Settings, Backup and restore** to download one zip with everything (subjects, PDFs,
progress, chat history) and restore it later.

## Tests and CI

```
pip install numpy scikit-learn pypdf pymupdf tavily-python python-dotenv reportlab
for f in tests/test_*.py; do python "$f"; done
python eval_retrieval.py --mode tfidf --corpus sample --require-corpus --floor 0.9
```

`.github/workflows/tests.yml` runs every `tests/test_*.py` and the retrieval gate on every
push and pull request. The gate is real: the sample lecture is committed, so the corpus is
always there, and `--require-corpus` turns a missing corpus into an error instead of a
silent pass. `--corpus course` scores the private set when `pages.json` is present.

## Project layout

```
app.py                          the Streamlit app
core/                           library, storage, retrieval, LLM providers, generators
assets/                         theme, screenshots
data/Sample Lecture/            one CC BY 4.0 sample lecture so the app is never empty
.streamlit/config.toml          theme
.streamlit/secrets.toml.example the keys to fill in
eval_retrieval.py               retrieval eval (sample lecture in CI, course set locally)
tests/                          unit tests
```

## Licence

The code is released under the [MIT licence](LICENSE).

The sample lecture in `data/Sample Lecture/` is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Lecture PDFs you add yourself are not covered by either licence: they stay under whatever
rights their author gives them.

---

Built by [Youssif Elkomy](https://github.com/youssif-h2005) · [LinkedIn](https://www.linkedin.com/in/youssif-elkomy-35985b308)
