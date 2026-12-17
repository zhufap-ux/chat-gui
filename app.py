"""ChatGPT 风格聊天应用后端：代理 AI Builder Space 的模型接口。

隐私说明：不记录会话内容、不落盘、不打印任何对话正文；所有 /api 响应禁缓存。
会话数据只存在浏览器 localStorage，服务端完全无状态。
"""
import json
import os

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

API_BASE = "https://space.ai-builders.com/backend/v1"
TIMEOUT = 120.0

# 用户要求的三个模型 + 平台实际可用性（2026-12-17 实测）
# Qwen 4.5 当前在 AI Builder Space 的模型列表中不存在，明确标注不可用，
# 不伪装成可调用——点了会给友好提示。
MODELS = [
    {
        "id": "deepseek-v4-flash",
        "name": "DeepSeek V4 Flash",
        "available": True,
        "note": "响应快，适合日常对话",
    },
    {
        "id": "deepseek-v4-pro",
        "name": "DeepSeek V4 Pro",
        "available": True,
        "note": "更强推理，适合复杂问题",
    },
    {
        "id": "qwen-4.5",
        "name": "Qwen 4.5",
        "available": False,
        "note": "当前 AI Builder Space 未提供该模型",
    },
]
MODEL_MAP = {m["id"]: m for m in MODELS}

app = FastAPI(title="Chat GUI")


@app.middleware("http")
async def no_store(request: Request, call_next):
    resp = await call_next(request)
    if request.url.path.startswith("/api"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/health")
async def health():
    return {"ok": True, "token_injected": bool(os.getenv("AI_BUILDER_TOKEN", ""))}


@app.get("/api/models")
async def models():
    return {"models": MODELS}


def _sanitize_messages(raw):
    """只保留 role/content，限制长度，避免把任意字段透传给上游。"""
    out = []
    if not isinstance(raw, list):
        return out
    for m in raw:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role not in ("user", "assistant", "system"):
            continue
        content = m.get("content", "")
        if not isinstance(content, str):
            content = str(content)
        out.append({"role": role, "content": content[:20000]})
    return out[-40:]  # 最多保留最近 40 条，防止请求体过大


async def _upstream_error(response):
    try:
        body = await response.aread()
        txt = body.decode("utf-8", "ignore")
    except Exception:
        txt = ""
    detail = ""
    try:
        d = json.loads(txt)
        detail = (d.get("detail") or d.get("error") or {}).get("message", "") if isinstance(d.get("detail") or d.get("error"), dict) else str(d.get("detail") or d.get("error") or "")
    except Exception:
        detail = txt[:300]
    return f"上游返回 HTTP {response.status_code}" + (f"：{detail}" if detail else "")


@app.post("/api/chat")
async def chat(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "请求体不是合法 JSON"}, status_code=400)

    model = body.get("model", "deepseek-v4-flash")
    if model not in MODEL_MAP:
        return JSONResponse({"error": f"不支持的模型：{model}"}, status_code=400)
    if not MODEL_MAP[model]["available"]:
        return JSONResponse(
            {"error": MODEL_MAP[model]["note"] + "，请换一个模型"},
            status_code=400,
        )

    messages = _sanitize_messages(body.get("messages"))
    if not messages:
        return JSONResponse({"error": "消息不能为空"}, status_code=400)

    token = os.getenv("AI_BUILDER_TOKEN", "")
    if not token:
        return JSONResponse({"error": "服务端未配置 AI_BUILDER_TOKEN"}, status_code=500)

    payload = {"model": model, "messages": messages, "stream": True}
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    url = API_BASE + "/chat/completions"

    # 流式：把上游 SSE 的 delta.content 原样转发给浏览器
    async def gen():
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                async with client.stream("POST", url, json=payload, headers=headers) as resp:
                    if resp.status_code >= 400:
                        msg = await _upstream_error(resp)
                        yield "data: " + json.dumps({"error": msg}, ensure_ascii=False) + "\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            yield "data: [DONE]\n\n"
                            return
                        try:
                            obj = json.loads(data)
                        except Exception:
                            continue
                        delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            yield "data: " + json.dumps(
                                {"content": piece, "model": obj.get("model", model)},
                                ensure_ascii=False,
                            ) + "\n\n"
                    yield "data: [DONE]\n\n"
        except httpx.ReadTimeout:
            yield "data: " + json.dumps({"error": "上游响应超时，请重试"}, ensure_ascii=False) + "\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield "data: " + json.dumps({"error": f"请求失败：{type(e).__name__}"}, ensure_ascii=False) + "\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


# 静态页面挂到最后，避免路由抢占
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
