from openai import OpenAI
import os

# —— 统一按官方手册：/llm/v1 —— #
_BASE_URL = os.getenv("LLM_BASE_URL", "http://aigc.gdeia.com:31300/llm/v1")
_API_KEY  = os.getenv("LLM_API_KEY",  "h0TRM2WrOB4y7aEb")

# 对话/补全
client = OpenAI(base_url=_BASE_URL, api_key=_API_KEY)

# 嵌入：同一 base_url（也允许用环境变量单独覆盖）
_EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", _BASE_URL)
_EMBED_API_KEY  = os.getenv("EMBED_API_KEY",  _API_KEY)
embed_client = OpenAI(base_url=_EMBED_BASE_URL, api_key=_EMBED_API_KEY)

# 便于调试
LLM_BASE_URL   = _BASE_URL
EMBED_BASE_URL = _EMBED_BASE_URL
