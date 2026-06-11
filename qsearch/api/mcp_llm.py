"""MCP server — generic LLM assistant for OpenAI-compatible & Anthropic-compatible APIs.

Reads provider config from environment or .env file.
Supports any OpenAI-compatible (DeepSeek/Kimi/GLM/MiMo) or Anthropic-compatible
(MiniMax/Qwen via Messages API) provider.

Env vars (LLM_* preferred, DEEPSEEK_* fallback):
    LLM_API_KEY        or DEEPSEEK_API_KEY
    LLM_BASE_URL       or DEEPSEEK_BASE_URL or DEEPSEEK_API_BASE
    LLM_MODEL          or DEEPSEEK_MODEL

Anthropic-compatible models (detected by model name):
    registed in ANTHROPIC_MODEL_PATTERNS below.

Usage:
    python -m qsearch.api.mcp_llm
"""

import json
import os
import re
import sys
from typing import Any

import httpx

# ── Read config from env (LLM_* prefixed preferred, DEEPSEEK_* fallback) ──
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_env_path = os.path.join(_project_root, ".env")
if os.path.exists(_env_path):
    with open(_env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                # BUG-AUDIT (2026-06-08, BUG-MCP-ENV-QUOTES): strip
                # surrounding double/single quotes so ``LLM_API_KEY="abc def"``
                # is loaded as ``abc def`` rather than ``"abc def"`` (with
                # the literal quote characters). The CLI helper
                # ``qsearch.cli.factors`` does the same thing on line
                # 26; this file was the only path that omitted the
                # quote-strip and was silently shipping invalid
                # ``Bearer "abc def"`` headers to the LLM provider.
                v = v.strip().strip('"\'')
                os.environ.setdefault(k.strip(), v)

LLM_API_KEY = os.environ.get("LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL") or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
_raw_base = (
    os.environ.get("LLM_BASE_URL")
    or os.environ.get("DEEPSEEK_BASE_URL")
    or os.environ.get("DEEPSEEK_API_BASE")
    or "https://api.deepseek.com"
)
LLM_BASE_URL = _raw_base.rstrip("/").removesuffix("/v1")

# ── Model routing ───────────────────────────────────────────────────

ANTHROPIC_MODEL_PATTERNS = [
    "qwen", "anthropic", "claude",
]


def _is_anthropic_model(model_name: str) -> bool:
    lowered = model_name.lower()
    return any(p in lowered for p in ANTHROPIC_MODEL_PATTERNS)


# ── API calls ───────────────────────────────────────────────────────


def _call_openai(
    prompt: str,
    model: str,
    system: str = "",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """OpenAI-compatible /v1/chat/completions."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    resp = httpx.post(
        f"{LLM_BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    choice = data["choices"][0]

    reasoning = choice["message"].get("reasoning_content") or ""
    content = choice["message"].get("content") or ""
    if not content and reasoning:
        content = reasoning
        reasoning = ""

    # Strip reasoning tags used by some models (e.g. MiniMax <think>)
    content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
    reasoning = re.sub(r'<think>.*?</think>', '', reasoning, flags=re.DOTALL).strip()

    result: dict[str, Any] = {
        "content": content,
        "model": data.get("model", model),
        "usage": data.get("usage", {}),
    }
    if reasoning:
        result["reasoning"] = reasoning
    return result


def _call_anthropic(
    prompt: str,
    model: str,
    system: str = "",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """Anthropic-compatible /v1/messages."""
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if system:
        body["system"] = system

    resp = httpx.post(
        f"{LLM_BASE_URL}/v1/messages",
        headers={
            "x-api-key": LLM_API_KEY,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        json=body,
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()

    # Anthropic response: content is a list of blocks
    text_parts = []
    for block in data.get("content", []):
        if block.get("type") == "text":
            text_parts.append(block.get("text", ""))
    content = "\n".join(text_parts)
    usage = data.get("usage", {})

    # Normalise token keys to openai-style for downstream compatibility
    usage_norm = {}
    if "input_tokens" in usage:
        usage_norm["prompt_tokens"] = usage["input_tokens"]
    if "output_tokens" in usage:
        usage_norm["completion_tokens"] = usage["output_tokens"]

    return {
        "content": content,
        "model": data.get("model", model),
        "usage": usage_norm,
    }


def _call_llm(
    prompt: str,
    model: str | None = None,
    system: str = "",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    if not LLM_API_KEY:
        return {"error": "LLM_API_KEY not set in environment"}

    effective_model = model or LLM_MODEL

    try:
        if _is_anthropic_model(effective_model):
            return _call_anthropic(prompt, effective_model, system, temperature, max_tokens)
        return _call_openai(prompt, effective_model, system, temperature, max_tokens)
    except httpx.HTTPStatusError as exc:
        return {"error": f"HTTP {exc.response.status_code}: {exc.response.text[:500]}"}
    except Exception as exc:
        return {"error": str(exc)}


# ── MCP tool definition ──

TOOLS = [
    {
        "name": "ask_deepseek",
        "description": (
            "Send a prompt to LLM (DeepSeek / MiniMax / Kimi / Qwen / GLM, etc.). "
            "OpenAI- and Anthropic-compatible backends are auto-detected by model name. "
            "Configurable via LLM_MODEL / LLM_BASE_URL env vars."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The user prompt to send",
                },
                "model": {
                    "type": "string",
                    "description": "Model name (default: LLM_MODEL from env)",
                    "default": "",
                },
                "system": {
                    "type": "string",
                    "description": "Optional system prompt",
                    "default": "",
                },
                "temperature": {
                    "type": "number",
                    "description": "Sampling temperature (0-2)",
                    "default": 0.7,
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Max output tokens",
                    "default": 4096,
                },
            },
            "required": ["prompt"],
        },
    }
]


# ── MCP request handler ──


def _handle_request(req: dict) -> dict | None:
    method = req.get("method", "")
    rid = req.get("id")

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "llm-mcp", "version": "1.2.0"},
            },
        }

    if method == "notifications/initialized":
        return None

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}

    if method == "tools/call":
        params = req.get("params", {})
        tool_name = params.get("name", "")
        args = params.get("arguments", {})

        if tool_name == "ask_deepseek":
            result = _call_llm(
                prompt=args.get("prompt", ""),
                model=args.get("model", None),
                system=args.get("system", ""),
                temperature=args.get("temperature", 0.7),
                max_tokens=args.get("max_tokens", 4096),
            )
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": rid,
            "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": rid, "result": {}}

    return {
        "jsonrpc": "2.0",
        "id": rid,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = _handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
