import os

from langchain_ollama import ChatOllama


def get_llm():

    provider = os.getenv(
        "OPSMIND_LLM_PROVIDER", "ollama"
    )

    # 云端模型

    if provider == "deepseek":

        from langchain_deepseek import ChatDeepSeek

        return ChatDeepSeek(
            model=os.getenv(
                "DEEPSEEK_MODEL", "deepseek-flash"
            ),
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url="https://api.deepseek.com",
            temperature=0,
            max_tokens=2048,
            timeout=120,
            max_retries=0,
            extra_body={
                "thinking": {
                    "type": "disabled"
                }
            }
        )

    # 本地模型

    if provider == "ollama":

        return ChatOllama(
            model="qwen3:8b",
            base_url=os.getenv(
                "OLLAMA_BASE_URL",
                "http://127.0.0.1:11434"
            ),
            temperature=0,
            reasoning=False,
            num_ctx=4096,
            num_predict=2048,
            client_kwargs={
                "trust_env": False,
                "timeout": 120.0
            }
        )

    raise ValueError(
        f"Unknown LLM provider: {provider}"
    )