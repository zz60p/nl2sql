#!/usr/bin/env python
# -*- coding: utf-8 -*-

from openai import OpenAI
import os

# 支持环境变量覆盖，未设置则回退默认值（以官方评测地址为准）
_BASE_URL = os.getenv("LLM_BASE_URL", "http://aigc.gdeia.com:31300/llm/v1")
_API_KEY  = os.getenv("LLM_API_KEY",  "h0TRM2WrOB4y7aEb")

# 官方提供接口：选手需从比赛官网获取 api-key
client = OpenAI(base_url=_BASE_URL, api_key=_API_KEY)

