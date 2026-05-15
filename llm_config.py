import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

DEEPSEEK_API_KEY  = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"

MODEL_CLASSIFIER = "deepseek-v4-flash"  # all pipeline phases
MODEL_JUDGE      = "deepseek-v4-pro"    # LLM-as-Judge only (Eval-B, not this stage)


def get_classifier_llm(timeout: int = 30) -> ChatOpenAI:
    return ChatOpenAI(
        model=MODEL_CLASSIFIER,
        openai_api_key=DEEPSEEK_API_KEY,
        openai_api_base=DEEPSEEK_BASE_URL,
        temperature=0,
        request_timeout=timeout,
    )


def get_judge_llm(timeout: int = 60) -> ChatOpenAI:
    return ChatOpenAI(
        model=MODEL_JUDGE,
        openai_api_key=DEEPSEEK_API_KEY,
        openai_api_base=DEEPSEEK_BASE_URL,
        temperature=0,
        request_timeout=timeout,
    )
