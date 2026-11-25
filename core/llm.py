"""LLM providers for the Study Assistant.

Every supported provider speaks the OpenAI chat-completions API, so one
client class (langchain_openai.ChatOpenAI) covers all of them; only the
base URL, the model id and the API key change.

The student picks the provider and model in Settings. Keys come from
st.secrets (Streamlit Cloud), a .env file (local), or a key the student
types into the Settings page (kept in the session only, never saved).
"""

import os

from langchain_openai import ChatOpenAI

PROVIDERS = {
    "Groq (free)": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_name": "GROQ_API_KEY",
        # Verified against Groq's docs (Nov 2026): only these are on the
        # self-serve free tier (30 RPM / 1,000 requests per day each).
        # The Llama 3.x models are Enterprise-only now.
        "models": [
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
        ],
        "signup": "https://console.groq.com/keys",
    },
    "Google Gemini (free)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_name": "GEMINI_API_KEY",
        # Verified free tier on the official pricing page (Nov 2026).
        "models": [
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-3.1-flash-lite",
        ],
        "signup": "https://aistudio.google.com/apikey",
    },
    # NOTE: not free. HF free accounts get no monthly inference credits
    # (PRO or purchased credits required, per HF's pricing page Nov 2026).
    # Kept for students who already have a PRO account or credits.
    "Hugging Face": {
        "base_url": "https://router.huggingface.co/v1",
        "key_name": "HF_TOKEN",
        "models": [
            "meta-llama/Meta-Llama-3-8B-Instruct:featherless-ai",
            "deepseek-ai/DeepSeek-V4.1-Flash:cheapest",
            "deepseek-ai/DeepSeek-V4.1-Flash:novita",
        ],
        "signup": "https://huggingface.co/settings/tokens",
    },
}

DEFAULT_PROVIDER = "Groq (free)"
CUSTOM_MODEL = "(type my own model id)"


def get_key(provider, session_key=None, secrets=None):
    """Resolve the API key for a provider.

    Order: key typed in the app (session only) > st.secrets > environment.
    """
    if session_key:
        return session_key

    info = PROVIDERS.get(provider, {})
    name = info.get("key_name", "")

    if secrets is not None:
        try:
            value = secrets.get(name)
            if value:
                return value
        except Exception:
            pass

    return os.getenv(name)


def make_llm(provider, model, api_key, temperature=0.0, json_mode=False):
    info = PROVIDERS[provider]
    llm = ChatOpenAI(
        model=model,
        temperature=temperature,
        base_url=info["base_url"],
        api_key=api_key,
        # Free tiers can stall or rate-limit: fail with an error message
        # instead of leaving the app greyed out on a hung request.
        request_timeout=90,
        max_retries=2,
    )
    if json_mode:
        try:
            return llm.bind(response_format={"type": "json_object"})
        except Exception:
            return llm
    return llm
