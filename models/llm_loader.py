# models/llm_loader.py
# ─────────────────────────────────────────────────────────────────
# Loads the Groq-hosted LLM.
#
# Why Groq instead of local model?
#   Your machine has 8GB RAM — not enough for a quality local LLM.
#   Groq runs Llama 3 on their servers and gives free API access.
#   Result: zero RAM usage on your machine, high quality answers.
#
# Why llama-3.1-8b-instant?
#   Fast response time, free tier, good instruction following.
#   Upgrade to llama-3.3-70b-versatile for production use.
# ─────────────────────────────────────────────────────────────────

from langchain_groq import ChatGroq
from config import LLM_MODEL, TEMPERATURE, MAX_TOKENS, GROQ_API_KEY


def load_llm() -> ChatGroq:
    """
    Initialize and return the Groq LLM client.
    Raises a clear error if API key is missing.
    """
    if not GROQ_API_KEY:
        raise EnvironmentError(
            "\n[LLM] ❌ GROQ_API_KEY not found!\n"
            "Fix: Add GROQ_API_KEY=your_key to your .env file\n"
            "Get a free key at: https://console.groq.com\n"
        )

    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        api_key=GROQ_API_KEY
    )

    print(f"[LLM] Groq ready — model: {LLM_MODEL}\n")
    return llm