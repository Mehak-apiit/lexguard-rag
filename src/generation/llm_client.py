"""
LexGuard RAG — Day 5: Provider-Agnostic LLM Client (`src/generation/llm_client.py`)

Kaam (Purpose):
Ek clean wrapper jo `.env` ke `LLM_PROVIDER` setting ke basis par
Groq (free tier, super fast!) ya Google Gemini (free tier) ko call karta hai.
Baaki code ko pata hi nahi hona chahiye ki peeche kaunsa LLM chal raha hai!
"""

import time

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_settings


class LLMClient:
    """Simple wrapper returning (response_text, latency_ms)."""

    def __init__(self) -> None:
        settings = get_settings()
        self.provider = settings.llm_provider
        self.model_name = settings.llm_model
        self.temperature = settings.llm_temperature

        if self.provider == "groq":
            if not settings.groq_api_key or "your_groq" in settings.groq_api_key:
                raise ValueError(
                    "GROQ_API_KEY missing in `.env`! Get a free key from console.groq.com "
                    "and paste it in your `.env` file."
                )
            from langchain_groq import ChatGroq

            self.llm = ChatGroq(
                api_key=settings.groq_api_key,
                model=self.model_name,
                temperature=self.temperature,
            )

        elif self.provider == "gemini":
            if not settings.google_api_key or "your_google" in settings.google_api_key:
                raise ValueError(
                    "GOOGLE_API_KEY missing in `.env`! Get a free key from Google AI Studio "
                    "and paste it in your `.env` file."
                )
            from langchain_google_genai import ChatGoogleGenerativeAI

            self.llm = ChatGoogleGenerativeAI(
                google_api_key=settings.google_api_key,
                model=self.model_name,
                temperature=self.temperature,
            )

        else:
            raise ValueError(
                f"Unsupported LLM_PROVIDER='{self.provider}' in Day 5. Use 'groq' or 'gemini'."
            )

    def generate(self, system_prompt: str, user_prompt: str) -> tuple[str, float]:
        """Send system + user messages to the LLM and return (answer_text, latency_ms)."""
        t0 = time.perf_counter()
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        response = self.llm.invoke(messages)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return str(response.content).strip(), latency_ms


if __name__ == "__main__":
    # Quick standalone test: `python -m src.generation.llm_client`
    client = LLMClient()
    text, ms = client.generate(
        system_prompt="You are a concise assistant.",
        user_prompt="Say 'LexGuard LLM connected!' in one short line.",
    )
    print(f"[{client.provider} | {ms} ms] {text}")