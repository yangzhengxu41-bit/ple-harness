"""PLE agent harness: planner -> worker -> verifier with time budgeting.

Implements PLE serve protocol v1 (WebSocket, JSON frames) from scratch.
Model access via OpenAI-compatible env vars injected by the evaluator
(OPENAI_BASE_URL / OPENAI_API_KEY / MODEL_NAME). No keys in repo.

v2: MCP initialize handshake + tools/list shorthand, token budget guard,
truncation continue-nudges, proactive context compaction, final inventory log.
"""
import asyncio
import base64
import json
import os
import time

import websockets
from openai import AsyncOpenAI

MODEL = os.environ.get("MODEL_NAME", "gemini-3.8-flash")
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
MAX_MODEL_CALLS = int(os.environ.get("MAX_MODEL_CALLS", "400"))
MAX_TOTAL_TOKENS = int(os.environ.get("MAX_TOTAL_TOKENS", "2000000"))
WRAP_UP_SEC = 240
PLAN_SHARE = 0.10
CHECK_SHARE = 0.25
RETRY_WAITS = [5, 15, 30, 60, 120]
CUT_KEEP = 1000
COMPACT_AT_CHARS = 150000
MAX_NUDGES = 3

client = AsyncOpenAI()

TOOLS = [
    {"type": "function", "function": {
        "name": "bash", "description": "Run a shell command in the task container (workdir).",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"},
            "timeout_sec": {"type": "integer", "default": 300}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file in the task container (UTF-8 text; binary returns base64 note).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Write a text file in the task container.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"},
            "append": {"type": "boolean", "default": False}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "mcp_tools", "description": "List tools on a task MCP server (documents/spreadsheets/email/CAD apps). Call this first when MCP servers are present.",
        "parameters": {"type": "object", "properties": {"server_url": {"type": "string"}},
                       "required": ["server_url"]}}},
    {"type": "function", "function": {
        "name": "mcp_call", "description": "Call a tool on a task MCP server. Use mcp_tools first to learn tool names and schemas.",
        "parameters": {"type": "object", "properties": {
            "server_url": {"type": "string"}, "tool_name": {"type": "string"},
            "arguments": {"type": "object", "default": {}}},
            "required": ["server_url", "tool_name"]}}},
]

ENGINEERING_RULES = (
    "Engineering discipline (non-negotiable):\n"
    "1. Inventory first: list all project files, read the task instruction fully, and "
    "write a deliverable checklist (path, format, acceptance check) before calculating.\n"
    "2. Units: state units on every quantity; convert explicitly; sanity-check magnitudes "
    "(order-of-magnitude) before using any result.\n"
    "3. Code clauses: cite the exact clause/table you use and quote the governing value; "
    "never invent a code value from memory without checking the provided references.\n"
    "4. Independent check: recompute key results by a second route (hand calc vs script, "
    "or two formulas) and reconcile differences >1%.\n"
    "5. Hard constraints first: safety/feasibility constraints gate the score; satisfy "
    "them before optimizing cost or any objective.\n"
    "6. Evidence: every number in a deliverable must trace to a file, a calculation, or "
    "a tool output you actually saw. Mark assumptions explicitly.\n"
    "7. Finish: write deliverables to the exact required paths, re-read them, run any "
    "available checker/solver, and summarize paths + key results in your final message."
)

PLANNER = ("You are the planner. Explore the project files with bash/read_file only. "
           "Produce a structured plan: deliverables (path+format), method per deliverable, "
           "governing code clauses/tables to consult, verification steps, and risks. "
           "Do not produce deliverables yet.\n" + ENGINEERING_RULES)
WORKER = ("You are the worker. Execute the plan, produce every deliverable at its required "
          "path, verify each one, and keep a running evidence log. Prefer scripts for "
          "calculations so results are reproducible.\n" + ENGINEERING_RULES)
VERIFIER = ("You are an independent verifier with fresh eyes. Inspect the deliverables on "
            "disk against the task instruction and the plan. Check units, clause citations, "
            "arithmetic, file formats, and missing items. Reply PASS or a numbered list of "
            "concrete issues (file, location, expected vs actual). Do not edit files.\n"
            + ENGINEERING_RULES)


class Session:
    def __init__(self, ws, task):
        self.ws = ws
        self.task = task
        self.n = 0
        self.calls = 0
        self.in_tokens = 0
        self.out_tokens = 0
        self.final_message = "Nothing delivered yet."
        limit = (task.get("limits") or {}).get("agent_timeout_sec")
        self.deadline = time.time() + limit if limit else time.time() + 6 * 3600
        self.mcp_state = {}  # url -> {"session_id": str|None, "protocol": str}

    def remaining(self):
        return self.deadline - time.time()

    def total_tokens(self):
        return self.in_tokens + self.out_tokens

    async def send(self, obj):
        await self.ws.send(json.dumps(obj))

    async def call(self, request):
        self.n += 1
        rid = str(self.n)
        await self.send({**request, "id": rid})
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("type") == "cancel":
                raise TimeoutError("cancelled")
            if msg.get("type") == "result" and msg.get("id") == rid:
                return msg

    async def exec(self, command, timeout_sec=300):
        r = await self.call({"type": "exec", "command": command,
                             "timeout_sec": int(timeout_sec)})
        return r.get("output", "")

    async def read_file(self, path):
        r = await self.call({"type": "read_file", "path": path})
        if not r.get("ok"):
            return f"[read failed: {r.get('error', 'unknown')}]"
        raw = base64.b64decode(r.get("content_b64", ""))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return f"[binary file, {len(raw)} bytes; use bash tools to inspect]"

    async def write_file(self, path, content, append=False):
        r = await self.call({"type": "write_file", "path": path,
                             "content_b64": base64.b64encode(content.encode()).decode(),
                             "append": bool(append)})
        return "ok" if r.get("ok") else f"[write failed: {r.get('error', 'unknown')}]"

    async def http(self, url, body_obj, headers=None):
        r = await self.call({"type": "http", "method": "POST", "url": url,
                             "headers": headers or {},
                             "body_b64": base64.b64encode(json.dumps(body_obj).encode()).decode()})
        if not r.get("ok"):
            return {"error": r.get("error", "http failed")}
        raw = base64.b64decode(r.get("body_b64", ""))
        return {"status": r.get("status"), "headers": r.get("headers", {}),
                "text": raw.decode("utf-8", "replace")}

    @staticmethod
    def _parse_rpc(text):
        """Parse a JSON or SSE (data: lines) JSON-RPC reply; return last object."""
        text = (text or "").strip()
        if not text:
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        last = {}
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                try:
                    last = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
        return last

    async def _mcp_rpc(self, server_url, method, params, rpc_id=1, notify=False):
        st = self.mcp_state.setdefault(server_url, {"session_id": None, "protocol": None})
        headers = {"Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if st["session_id"]:
            headers["Mcp-Session-Id"] = st["session_id"]
        if st["protocol"]:
            headers["MCP-Protocol-Version"] = st["protocol"]
        body = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notify:
            body["id"] = rpc_id
        out = await self.http(server_url, body, headers)
        new_sid = (out.get("headers") or {}).get("Mcp-Session-Id")
        if new_sid:
            st["session_id"] = new_sid
        return out

    async def _mcp_init(self, server_url):
        st = self.mcp_state.setdefault(server_url, {"session_id": None, "protocol": None})
        if st.get("ready"):
            return
        out = await self._mcp_rpc(server_url, "initialize", {
            "protocolVersion": "2025-03-26", "capabilities": {},
            "clientInfo": {"name": "yang-ple-harness", "version": "0.2"}})
        parsed = self._parse_rpc(out.get("text", ""))
        proto = ((parsed.get("result") or {}).get("protocolVersion"))
        if proto:
            st["protocol"] = proto
        await self._mcp_rpc(server_url, "notifications/initialized", {}, notify=True)
        st["ready"] = True

    async def mcp_tools(self, server_url):
        await self._mcp_init(server_url)
        out = await self._mcp_rpc(server_url, "tools/list", {})
        return json.dumps(self._parse_rpc(out.get("text", "")))[:30000]

    async def mcp_call(self, server_url, tool_name, arguments):
        await self._mcp_init(server_url)
        out = await self._mcp_rpc(server_url, "tools/call",
                                  {"name": tool_name, "arguments": arguments or {}})
        return json.dumps(self._parse_rpc(out.get("text", "")))[:30000]

    async def usage(self, resp):
        u = getattr(resp, "usage", None)
        if u:
            pin = int(getattr(u, "prompt_tokens", 0) or 0)
            pout = int(getattr(u, "completion_tokens", 0) or 0)
            self.in_tokens += pin
            self.out_tokens += pout
            await self.send({"type": "usage", "model": MODEL,
                             "input_tokens": pin, "output_tokens": pout,
                             "cache_read_tokens": 0})

    async def log(self, text):
        await self.send({"type": "log", "text": str(text)[:2000]})


async def run_tool(session, name, args):
    if name == "bash":
        return await session.exec(args.get("command", ""), args.get("timeout_sec", 300))
    if name == "read_file":
        return await session.read_file(args.get("path", ""))
    if name == "write_file":
        return await session.write_file(args.get("path", ""), args.get("content", ""),
                                        args.get("append", False))
    if name == "mcp_tools":
        return await session.mcp_tools(args.get("server_url", ""))
    if name == "mcp_call":
        return await session.mcp_call(args.get("server_url", ""), args.get("tool_name", ""),
                                      args.get("arguments") or {})
    return f"[unknown tool {name}]"


def trim_history(messages):
    for m in messages:
        if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > CUT_KEEP:
            m["content"] = m["content"][:CUT_KEEP] + "\n[trimmed]"
    return messages


def compact_if_needed(messages):
    total = sum(len(str(m.get("content") or "")) for m in messages)
    if total <= COMPACT_AT_CHARS:
        return messages
    for m in messages:  # oldest tool outputs first
        if total <= COMPACT_AT_CHARS:
            break
        if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > CUT_KEEP:
            total -= len(m["content"]) - CUT_KEEP
            m["content"] = m["content"][:CUT_KEEP] + "\n[compacted]"
    return messages


async def model_call(session, messages, tools, stop_at):
    """One model call with retry/backoff. Returns (message_dict, finish_reason) or (None, None)."""
    if session.calls >= MAX_MODEL_CALLS or session.total_tokens() >= MAX_TOTAL_TOKENS:
        await session.log(f"budget stop: calls={session.calls} tokens={session.total_tokens()}")
        return None, None
    attempt = 0
    while True:
        try:
            session.calls += 1
            compact_if_needed(messages)
            resp = await client.chat.completions.create(
                model=MODEL, messages=messages, tools=tools or None,
                tool_choice="auto" if tools else "none",
                max_tokens=MAX_OUTPUT_TOKENS)
            await session.usage(resp)
            choice = resp.choices[0]
            return choice.message.model_dump(exclude_none=True), choice.finish_reason
        except Exception as e:  # noqa: BLE001 - retry policy by status text
            text = str(e)
            if "400" in text and ("context" in text.lower() or "length" in text.lower()):
                trim_history(messages)
                continue
            if attempt >= len(RETRY_WAITS) or time.time() >= stop_at:
                await session.log(f"model call failed: {text[:300]}")
                return None, None
            wait = RETRY_WAITS[attempt]
            attempt += 1
            await asyncio.sleep(min(wait, max(1, stop_at - time.time())))


async def agent(session, system, user, tools, stop_at):
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    last_text = ""
    nudges = 0
    while time.time() < stop_at:
        msg, finish = await model_call(session, messages, tools, stop_at)
        if msg is None:
            break
        messages.append(msg)
        content = msg.get("content") or ""
        if content.strip():
            last_text = content
            session.final_message = content
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            if finish == "length" and nudges < MAX_NUDGES:
                nudges += 1
                messages.append({"role": "user", "content": "Your last reply was truncated. Continue from where it stopped."})
                continue
            if content.strip():
                return content
            if nudges < MAX_NUDGES:
                nudges += 1
                messages.append({"role": "user", "content": "Continue. Produce the next step or your final summary."})
                continue
            return last_text
        for tc in tool_calls:
            fn = (tc.get("function") or {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            out = await run_tool(session, fn.get("name", ""), args)
            remain_min = max(0, int(session.remaining() // 60))
            messages.append({"role": "tool", "tool_call_id": tc.get("id", ""),
                             "content": f"[remaining {remain_min} min]\n{out}"[:30000]})
    return last_text


async def solve(session):
    instruction = session.task.get("instruction", "")
    mcp = session.task.get("mcp_servers") or []
    mcp_note = (f"\nMCP servers available: {json.dumps(mcp)}. Call mcp_tools on each "
                "server first to learn its tools.") if mcp else "\nNo MCP servers for this task."
    total = max(60, session.remaining())
    wrap_sec = min(WRAP_UP_SEC, max(5, total * 0.05))
    plan_stop = time.time() + total * PLAN_SHARE
    work_stop = session.deadline - total * CHECK_SHARE
    wrap_stop = session.deadline - wrap_sec

    read_tools = [t for t in TOOLS if t["function"]["name"] in ("bash", "read_file", "mcp_tools", "mcp_call")]
    plan = await agent(session, PLANNER, instruction + mcp_note, read_tools, plan_stop)
    summary = await agent(session, WORKER,
                          instruction + mcp_note + "\n\nPLAN:\n" + (plan or "(no plan)"),
                          TOOLS, work_stop)
    if summary:
        session.final_message = summary
    for _ in range(2):
        if time.time() > wrap_stop - min(120, total * 0.1):
            break
        verdict = await agent(
            session, VERIFIER,
            instruction + "\n\nPLAN:\n" + (plan or "") + "\n\nWORKER SUMMARY:\n" + (summary or ""),
            read_tools, session.deadline - total * 0.125)
        if not verdict or verdict.strip().upper().startswith("PASS"):
            break
        fix = await agent(session, WORKER,
                          "Fix these verifier issues, then re-verify deliverables:\n" + verdict,
                          TOOLS, wrap_stop)
        if fix:
            summary = fix
            session.final_message = fix
    try:
        listing = await session.exec("find . -type f | sort | head -200", 60)
        await session.log(f"final inventory:\n{listing[:1500]}")
        await session.log(f"usage totals: calls={session.calls} in={session.in_tokens} out={session.out_tokens}")
    except Exception:  # noqa: BLE001
        pass


async def session_handler(ws):
    task = json.loads(await ws.recv())
    session = Session(ws, task)
    try:
        await solve(session)
    except TimeoutError:
        pass
    except Exception as e:  # noqa: BLE001
        await session.log(f"harness error: {e}")
    try:
        await session.send({"type": "done", "final_message": session.final_message})
    except Exception:  # noqa: BLE001
        pass


async def main():
    port = int(os.environ["PORT"])
    async with websockets.serve(session_handler, "0.0.0.0", port,
                                max_size=16 * 2**20, ping_interval=None):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
