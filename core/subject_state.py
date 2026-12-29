"""The session state that belongs to the subject that is open.

Everything a student builds inside one subject lives in session state: the
question and its answer, the quiz, the flashcards, an exam in progress, a
scanned page, the last recording, the sources list, the slide viewer, the
dashboard advice, the review round, the chat and the tutor session.

Switching subject has to wipe all of it. Before this module existed the reset
list covered only the Explain and Quiz keys, so an exam built on one subject
could be submitted into another, a scanned page could be indexed into the
wrong subject, and yesterday's dashboard advice stayed on screen.

Pure Python (no Streamlit) so the key set can be tested on its own.
"""

import copy

# The tutor session. Also used by the Tutor page to open a fresh session.
TUTOR_STATE = {
    "tutor_log": [],
    "tutor_index": 0,
    "tutor_tries": 0,
    "tutor_question": "",
    "tutor_weak": [],
    "tutor_done": False,
    "tutor_started": False,
}

SUBJECT_RESET_KEYS = {
    # Explain / answer screen
    "question": None,
    "answer": None,
    "chunks": [],
    "web_results": [],
    "web_error": None,
    "web_notice": None,
    "timing": {},
    "_query_variants": None,
    "related_concepts": [],
    "concept_edges": [],
    # Quiz
    "quiz": [],
    "quiz_chunks": [],
    "quiz_topic": "",
    "quiz_topic_input": "",
    "quiz_round": 0,
    "quiz_submitted": False,
    "quiz_chosen": {},
    "quiz_previous_questions": [],
    "quiz_show_explanations": True,
    # Flashcards
    "flashcards": [],
    "flashcard_chunks": [],
    "flashcard_index": 0,
    "flashcard_topic": "",
    "flashcard_topic_input": "",
    "flashcard_difficulty": "Mixed",
    "flashcard_focus": "Core + supporting concepts",
    "flashcard_formulas": True,
    "flashcard_examples": True,
    # Exam mode (an exam must never cross into another subject)
    "exam": None,
    "exam_result": None,
    # Scan a page
    "scan_pages": [],
    "scan_name": None,
    "scan_lecture_name": None,
    # Recordings
    "rec_last": None,
    # Sources
    "sources_links": None,
    "sources_category": None,
    # Slide viewer
    "view_slide": None,
    # Dashboard
    "dash_advice": None,
    "dash_round": 0,
    "dash_msgs": [],
    # Review
    "rv_shown": False,
    "rv_result": None,
    "rv_round": 0,
    "rv_card": None,
    # Chat
    "conv_turns": [],
    "conv_id": None,
    "conv_pick": "(open a past chat)",
    "conv_pick_map": {},
    # Tutor (its own defaults plus the cached question pool)
    "tutor_pool_key": None,
    **TUTOR_STATE,
}


def reset_subject_state(session_state):
    """Point every subject-scoped key back at its empty value.

    Values are deep-copied: the app appends to these lists and dicts in
    place, so handing out the template's own objects would carry the old
    subject's contents into the next reset.
    """

    for key, value in SUBJECT_RESET_KEYS.items():
        session_state[key] = copy.deepcopy(value)
