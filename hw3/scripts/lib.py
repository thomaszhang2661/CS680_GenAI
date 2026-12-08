"""Shared client and code-extraction helpers for HW3 (vLLM + HumanEval)."""
import ast
import json
import re
import time
import urllib.error
import urllib.request

import os
PORT = os.environ.get("PORT", "8000")
URL = f"http://localhost:{PORT}/v1/chat/completions"
MODEL = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
SYSTEM = "You are a precise coding assistant."
INSTR = ("Complete the following Python function. Reply with the complete function, "
         "including its signature, in a single ```python code block.\n\n")

# the cluster sets http_proxy and leaves no_proxy empty: bypass it for localhost
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def chat(user_msg, temperature=0.0, max_tokens=1024, n=1, timeout=1800, retries=3, extra=None):
    """One call to /v1/chat/completions. Returns (response dict, latency in seconds)."""
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": user_msg}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "n": n,
    }
    body.update(extra or {})
    data = json.dumps(body).encode()
    last = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
            t0 = time.time()
            with _opener.open(req, timeout=timeout) as r:
                out = json.loads(r.read())
            return out, time.time() - t0
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            last = e
            time.sleep(5)
    raise last


_FENCE = re.compile(r"```[ \t]*[A-Za-z0-9_+-]*[ \t]*\n(.*?)```", re.S)
_OPEN_FENCE = re.compile(r"```[ \t]*[A-Za-z0-9_+-]*[ \t]*\n(.*)", re.S)
_KEEP = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
         ast.Assign, ast.AnnAssign)


def extract_code(text):
    """Take the first fenced code block of the reply (any language tag) and discard everything else.
    If the fence is never closed, take everything after the opening fence; if there is no fence, use the whole reply."""
    m = _FENCE.search(text)
    if m:
        return m.group(1)
    m = _OPEN_FENCE.search(text)
    if m:
        return m.group(1)
    return text


def keep_definitions(code):
    """Keep only top-level imports, function/class definitions and plain assignments, so that example calls,
    print statements and `if __name__ == ...` blocks the model appended cannot run when the program is executed.
    If the code does not parse, return it unchanged."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    lines = code.splitlines(keepends=True)
    parts = []
    for node in tree.body:
        if isinstance(node, _KEEP):
            start = node.lineno - 1
            decos = getattr(node, "decorator_list", None)
            if decos:
                start = min(d.lineno for d in decos) - 1
            parts.append("".join(lines[start:node.end_lineno]))
    return "\n".join(parts) if parts else code


def to_completion(reply_text):
    """The harness runs prompt + completion + tests. The prompt ends with a complete docstring (a valid function),
    so appending a full redefinition of the function at column 0 overrides it."""
    return "\n\n" + keep_definitions(extract_code(reply_text)) + "\n"
