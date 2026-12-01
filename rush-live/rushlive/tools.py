"""Rush Live tools: web search via Zhipu's GLM Coding Plan MCP server (webSearchPrime), spoken answer by GLM.

Key: the user's GLM Coding Plan key, read at runtime only — $ZHIPU_API_KEY / $GLM_API_KEY, else the
ANTHROPIC_AUTH_TOKEN of ~/.claude/settings.json when its ANTHROPIC_BASE_URL is open.bigmodel.cn. Never stored, never
logged. Queries (the user's transcribed words) are sent to Zhipu; nothing else leaves the machine.

MCP transport: streamable HTTP JSON-RPC 2.0 (initialize -> notifications/initialized -> tools/list -> tools/call),
replies as JSON or SSE. The tool's input schema is read from tools/list (Zhipu's page does not document it).
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

MCP_URL = "https://open.bigmodel.cn/api/mcp/web_search_prime/mcp"
GLM_URL = "https://open.bigmodel.cn/api/anthropic/v1/messages"
GLM_MODEL = os.environ.get("RUSH_GLM_MODEL", "glm-5.3-flash")

# Spoken requests that need fresh facts. Deliberately specific: a bare 今天 / 价格 is usually small talk.
WEB_TRIGGER = re.compile(
    r"天气|气温|下雨|下雪|台风|空气质量|新闻|热搜|最新|股价|股票|股市|美股|A股|港股|大盘|纳斯达克|标普|汇率|比分|赛程|油价|金价|币价|比特币|加密货币|限行|航班|路况|票房"
    r"|搜索|搜索引擎|搜一下|搜搜|查一下|查查|帮我查|上网|网上|联网|今天几号|今天星期几|现在几点|几点了")
FRESH = re.compile(r"天气|气温|下雨|下雪|台风|空气质量|今天|现在|几点|股价|股票|股市|美股|A股|港股|大盘|汇率|比分|油价|金价|币价|路况|航班|限行")
FILLER = "我帮你查一下。"
UNAVAILABLE = "这个需要联网才能查到，可联网搜索还没开启。在设置里填上智谱的 key 就能用了。"
ANSWER_SYSTEM = ("你是语音助手 Rush 的联网搜索模块。根据给出的搜索结果，用一到两句自然、口语化的中文直接回答用户的问题，"
                 "不超过 60 个字。不要列表、不要链接、不要 markdown、不要说“根据搜索结果”。结果里没有答案就简短说没查到。")


def needs_web(text: Optional[str]) -> bool:
    return bool(text) and bool(WEB_TRIGGER.search(text))


def load_glm_key() -> str:
    for k in ("ZHIPU_API_KEY", "GLM_API_KEY", "BIGMODEL_API_KEY"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    settings = os.environ.get("RUSH_GLM_SETTINGS", str(Path.home() / ".claude" / "settings.json"))
    if not settings:  # the Mac app sets RUSH_GLM_SETTINGS="" : keys come only from its Keychain
        return ""
    p = Path(settings)
    try:
        env = json.loads(p.read_text(encoding="utf-8")).get("env", {})
        if "bigmodel.cn" in str(env.get("ANTHROPIC_BASE_URL", "")):
            return str(env.get("ANTHROPIC_AUTH_TOKEN", "")).strip()
    except Exception:
        pass
    return ""


class MCPClient:
    """Minimal streamable-HTTP MCP client (one server, sequential calls)."""

    def __init__(self, url: str, key: str, timeout: float = 10.0) -> None:
        self.url, self.key, self.timeout = url, key, timeout
        self.sid: Optional[str] = None
        self.tools: dict = {}
        self._id = 0
        self._lock = threading.Lock()

    def _post(self, msg: dict) -> Optional[dict]:
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                   "Authorization": f"Bearer {self.key}", "MCP-Protocol-Version": "2025-03-26"}
        if self.sid:
            headers["Mcp-Session-Id"] = self.sid
        req = urllib.request.Request(self.url, data=json.dumps(msg, ensure_ascii=False).encode("utf-8"),
                                     headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            self.sid = r.headers.get("Mcp-Session-Id") or self.sid
            if "id" not in msg:
                return None
            if "text/event-stream" in (r.headers.get("Content-Type") or ""):
                data: List[str] = []
                for raw in r:  # stop at our reply; the stream may stay open
                    line = raw.decode("utf-8", "replace").rstrip("\r\n")
                    if line.startswith("data:"):
                        data.append(line[5:].strip())
                    elif not line and data:
                        m = json.loads("\n".join(data))
                        data = []
                        if m.get("id") == msg["id"]:
                            return m
                if data:
                    return json.loads("\n".join(data))
                raise RuntimeError("MCP: SSE stream ended without a reply")
            body = r.read().decode("utf-8", "replace")
            return json.loads(body) if body.strip() else None

    def call(self, method: str, params: Optional[dict] = None) -> dict:
        self._id += 1
        m = self._post({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}})
        if m is None:
            raise RuntimeError(f"MCP {method}: empty reply")
        if "error" in m:
            raise RuntimeError(f"MCP {method}: {m['error']}")
        return m.get("result") or {}

    def init(self) -> None:
        self.sid = None
        self.call("initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                 "clientInfo": {"name": "rush-live", "version": "0.1"}})
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.tools = {t["name"]: t for t in self.call("tools/list").get("tools", [])}

    def tool(self, name: str, args: dict) -> dict:
        with self._lock:
            if not self.tools:
                self.init()
            try:
                return self.call("tools/call", {"name": name, "arguments": args})
            except Exception:
                self.init()  # session expired / server restarted
                return self.call("tools/call", {"name": name, "arguments": args})


class ToolError(RuntimeError):
    pass


_POLITE = re.compile(r"^(请|麻烦|你)?(帮我|帮忙|给我)?(查一下|查查|搜一下|搜搜|搜索一下|搜索|查询|上网查一下|上网搜一下|联网查一下)?")
_TAIL = re.compile(r"(吗|呢|吧|啊|呀)?[？?。！!，,\s]*$")


def clean_query(text: str) -> str:
    """Spoken request -> search keywords: drop politeness / "help me look up" / sentence-final particles."""
    q = _TAIL.sub("", _POLITE.sub("", text.strip()))
    return q or text.strip()


def _results(res: dict) -> List[dict]:
    """tools/call result -> [{title, url, snippet, site, date}] (lenient: the text block is usually JSON)."""
    if res.get("isError"):  # e.g. Zhipu content filter 1301, or a transient 500
        raise ToolError(" ".join(b.get("text", "") for b in res.get("content", []))[:300])
    out: List[dict] = []
    for block in res.get("content", []):
        if block.get("type") != "text":
            continue
        txt = block.get("text", "")
        try:
            data = json.loads(txt)
            if isinstance(data, str):
                data = json.loads(data)
        except Exception:
            out.append({"title": "", "url": "", "snippet": txt[:1500], "site": "", "date": ""})
            continue
        items = data if isinstance(data, list) else data.get("results") or data.get("search_result") or [data]
        for it in items:
            if isinstance(it, dict):
                out.append({"title": it.get("title", ""), "url": it.get("link") or it.get("url", ""),
                            "snippet": (it.get("content") or it.get("snippet") or "")[:600],
                            "site": it.get("media") or it.get("site_name") or "", "date": it.get("publish_date", "")})
    return out


class WebSearchTool:
    name = "web_search"

    def __init__(self) -> None:
        self.key = load_glm_key()
        self.mcp = MCPClient(MCP_URL, self.key) if self.key else None

    @property
    def available(self) -> bool:
        return self.mcp is not None

    def _tool_name(self) -> str:
        if not self.mcp.tools:
            with self.mcp._lock:
                self.mcp.init()
        names = list(self.mcp.tools)  # docs say "webSearchPrime"; the live server lists "web_search_prime"
        return next((n for n in names if n in ("web_search_prime", "webSearchPrime")),
                    next((n for n in names if "search" in n.lower()), "web_search_prime"))

    def search(self, query: str) -> List[dict]:
        name = self._tool_name()
        props = ((self.mcp.tools.get(name) or {}).get("inputSchema") or {}).get("properties") or {}
        q = clean_query(query)
        attempts = [(q, "oneDay" if FRESH.search(query) else "oneWeek"), (q, "noLimit")]
        last: Optional[Exception] = None
        for qq, recency in attempts:  # one retry: the server sometimes 500s or filters a result set (1301)
            args = {"search_query": qq[:70]}
            if "search_recency_filter" in props:
                args["search_recency_filter"] = recency
            try:
                items = _results(self.mcp.tool(name, args))
                if items:
                    return items
            except ToolError as e:
                last = e
        raise ToolError(str(last) if last else "no results")

    def answer(self, question: str, results: List[dict], timeout: float = 15.0, instructions: str = "") -> str:
        today = _dt.datetime.now().strftime("%Y年%m月%d日 %A")
        ctx = "\n".join(f"[{i + 1}] {r['title']}（{r['site']} {r['date']}）：{r['snippet']}" for i, r in enumerate(results[:6]))
        sys_prompt = f"{ANSWER_SYSTEM}\n额外用户设定：{instructions.strip()}" if instructions and instructions.strip() else ANSWER_SYSTEM
        body = {"model": GLM_MODEL, "max_tokens": 200, "system": sys_prompt, "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": f"今天是 {today}。\n用户问：{question}\n\n搜索结果：\n{ctx or '（无结果）'}"}]}
        req = urllib.request.Request(GLM_URL, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01",
                                              "x-api-key": self.key, "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.loads(r.read().decode("utf-8"))
        text = "".join(b.get("text", "") for b in j.get("content", []) if b.get("type") == "text").strip()
        return re.sub(r"[*#`>\[\]]", "", text)

    def run(self, question: str, instructions: str = "") -> dict:
        t0 = time.perf_counter()
        try:
            results = self.search(question)
        except ToolError as e:  # say so plainly instead of reading an error message aloud
            return {"answer": "抱歉，这个我暂时没查到，你可以换个说法再问我。", "results": [], "error": str(e)[:200],
                    "search_ms": round((time.perf_counter() - t0) * 1000), "answer_ms": 0, "model": GLM_MODEL,
                    "query": clean_query(question)}
        t1 = time.perf_counter()
        text = self.answer(question, results, instructions=instructions)
        return {"answer": text, "results": results, "search_ms": round((t1 - t0) * 1000),
                "answer_ms": round((time.perf_counter() - t1) * 1000), "model": GLM_MODEL, "query": clean_query(question)}
