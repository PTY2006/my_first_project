#!/usr/bin/env python3
"""
LLM 聊天应用 - 后端 (Flask + SSE 流式输出 + 文件操作)
"""
import os
import json
import re
import subprocess
import urllib.request
import urllib.error
from pathlib import Path
from collections import deque
from datetime import datetime
from flask import Flask, render_template, request, Response, stream_with_context, jsonify
from flask_cors import CORS

ROOT_DIR = Path(__file__).parent.parent
HISTORY_MAXLEN = 20
CONTEXT_MAX_CHARS = 3000
COMPRESS_RATIO = 0.7
LOG_FILE = Path(__file__).parent / "chat_log.txt"

app = Flask(__name__)
CORS(app)

sessions = {}

def get_session(session_id):
    if session_id not in sessions:
        sessions[session_id] = {
            "history": deque(maxlen=HISTORY_MAXLEN),
            "last_response": "",
        }
    return sessions[session_id]

_env_cache = None

def load_env(force=False):
    global _env_cache
    if _env_cache is not None and not force:
        return _env_cache
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        _env_cache = {}
        return {}
    env_vars = {}
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env_vars[k.strip()] = v.strip()
    _env_cache = env_vars
    return env_vars


# =============================================
# LLM 调用 - 流式
# =============================================

def call_llm_stream(messages, temperature=None, max_tokens=4000):
    env = load_env()
    base_url = env.get("LLM_BASE_URL")
    model = env.get("LLM_MODEL")
    api_key = env.get("LLM_API_KEY")
    if temperature is None:
        temperature = float(env.get("LLM_TEMPERATURE", "0.7"))

    if not all([base_url, model, api_key]):
        yield "data: " + json.dumps({"error": "LLM 配置缺失"}) + "\n\n"
        return

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "Accept": "text/event-stream",
    }
    data_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data_bytes, headers=headers, method="POST")

    try:
        resp = urllib.request.urlopen(req, timeout=120)
        raw_buf = b""
        line_buf = ""
        while True:
            chunk = resp.read(4)
            if not chunk:
                break
            raw_buf += chunk
            try:
                text = raw_buf.decode("utf-8")
                raw_buf = b""
            except UnicodeDecodeError:
                continue
            line_buf += text
            while "\n\n" in line_buf:
                idx = line_buf.index("\n\n")
                event_block = line_buf[:idx]
                line_buf = line_buf[idx + 2:]
                for line in event_block.split("\n"):
                    if line.startswith("data: "):
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            yield "data: " + json.dumps({"done": True}) + "\n\n"
                            return
                        try:
                            d = json.loads(data_str)
                            for choice in d.get("choices", []):
                                content = choice.get("delta", {}).get("content", "")
                                if content:
                                    yield "data: " + json.dumps({"content": content}) + "\n\n"
                        except json.JSONDecodeError:
                            pass
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        yield "data: " + json.dumps({"error": f"HTTP {e.code}: {body[:200]}"}) + "\n\n"
    except urllib.error.URLError as e:
        reason = "timeout" if "timed out" in str(e).lower() else str(e.reason)
        yield "data: " + json.dumps({"error": f"LLM请求失败: {reason}"}) + "\n\n"
    except Exception as e:
        yield "data: " + json.dumps({"error": f"异常: {str(e)}"}) + "\n\n"


# =============================================
# LLM 调用 - 非流式（内部使用）
# =============================================

def call_llm(messages, temperature=None, max_tokens=4000, timeout=120):
    env = load_env()
    base_url = env.get("LLM_BASE_URL")
    model = env.get("LLM_MODEL")
    api_key = env.get("LLM_API_KEY")
    if temperature is None:
        temperature = float(env.get("LLM_TEMPERATURE", "0.7"))
    if not all([base_url, model, api_key]):
        return None
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result.get("choices", [{}])[0].get("message", {}).get("content")
    except Exception as e:
        print(f"[LLM] 调用失败: {e}")
        return None


# =============================================
# System Prompt
# =============================================

SYSTEM_PROMPT = """You are an AI assistant. You can chat normally AND operate files.

When the user asks you to read, write, create, delete files or list directories, output EXACTLY one of the following JSON formats (no other text):

1. Chat: {"action":"chat", "response":"your reply"}
2. Read file: {"action":"read_file", "path":"full file path"}
3. Write/Create file: {"action":"write_file", "path":"full path", "content":"file content", "mode":"w"}
   (mode "w" = overwrite, "a" = append)
4. Delete file/dir: {"action":"delete_file", "path":"full path"}
5. Create directory: {"action":"mkdir", "path":"full path"}
6. List directory: {"action":"list_dir", "path":"full path"}
7. Execute command: {"action":"execute", "commands":["cmd"]}

RULES:
- Only output ONE JSON line, no other text.
- When user asks to read a file, use read_file. The system will read it and you'll see the content. Then reply with chat.
- When user asks to create/write, use write_file. Then tell user the result.
- When user asks to list directory, use list_dir. Then summarize what you see.
- For normal chat, use chat action.
- Use double backslashes in Windows paths: E:\\\\your_project\\\\file.txt
- Always respond in Chinese."""


def build_messages(user_input, history):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for usr, asst in history:
        messages.append({"role": "user", "content": usr})
        messages.append({"role": "assistant", "content": asst})
    messages.append({"role": "user", "content": user_input})
    return messages


# =============================================
# 历史压缩 + 5W
# =============================================

def extract_5w_and_log(session):
    history = session["history"]
    if not history:
        return
    history_text = "\n".join(f"User: {usr}\nAssistant: {asst}" for usr, asst in history)
    prompt = f"""Extract 5W from the conversation:
- Who
- What
- When
- Where
- Why
Write "N/A" if missing.

Conversation:
{history_text}

Output:
Who:
What:
When:
Where:
Why:"""
    messages = [
        {"role": "system", "content": "You extract 5W information."},
        {"role": "user", "content": prompt}
    ]
    content = call_llm(messages, max_tokens=1000, timeout=60)
    if not content:
        return
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}]\n{content.strip()}\n{'-'*40}\n")
    except Exception:
        pass

def compress_history(session):
    history = session["history"]
    if len(history) <= 5:
        return False
    history_list = list(history)
    total = len(history_list)
    split_idx = max(1, min(int(total * COMPRESS_RATIO), total - 1))
    compress_part = history_list[:split_idx]
    keep_part = history_list[split_idx:]
    compress_text = "\n".join(f"User: {usr}\nAssistant: {asst}" for usr, asst in compress_part)
    prompt = f"Summarize this conversation:\n{compress_text}\nSummary:"
    messages = [
        {"role": "system", "content": "You summarize conversations."},
        {"role": "user", "content": prompt}
    ]
    summary = call_llm(messages, max_tokens=1500, timeout=90)
    if not summary:
        return False
    new_history = deque(maxlen=HISTORY_MAXLEN)
    new_history.append(("[History Summary]", summary.strip()))
    for usr, asst in keep_part:
        new_history.append((usr, asst))
    session["history"] = new_history
    extract_5w_and_log(session)
    return True

def maybe_compress(session):
    history = session["history"]
    if len(history) <= 5:
        return
    total_chars = sum(len(usr) + len(asst) for usr, asst in history)
    if total_chars > CONTEXT_MAX_CHARS or len(history) > 5:
        compress_history(session)


# =============================================
# Action 执行函数
# =============================================

def try_parse_action(text):
    if not text:
        return None
    clean = text.strip()
    if clean.startswith("```json"):
        clean = clean[7:]
    elif clean.startswith("```"):
        clean = clean[3:]
    if clean.endswith("```"):
        clean = clean[:-3]
    clean = clean.strip()
    try:
        data = json.loads(clean)
        if isinstance(data, dict) and "action" in data:
            return data
        return None
    except json.JSONDecodeError:
        return None

def do_read_file(path):
    try:
        p = Path(path).resolve()
        if not p.exists():
            return f"[Error] File not found: {path}"
        if not p.is_file():
            return f"[Error] Not a file: {path}"
        if p.stat().st_size > 1024 * 1024:
            return f"[Error] File too large ({p.stat().st_size} bytes)"
        try:
            return p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                return p.read_text(encoding="gbk")
            except UnicodeDecodeError:
                return "[Error] Cannot detect encoding"
    except Exception as e:
        return f"[Error] {e}"

def do_write_file(path, content, mode="w"):
    try:
        p = Path(path).resolve()
        forbidden = ["C:\\Windows", "C:\\Program Files", "C:\\System32"]
        for f in forbidden:
            if str(p).lower().startswith(f.lower()):
                return False, "Not allowed to modify system directory"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, mode, encoding="utf-8") as f:
            f.write(content)
        action = "Appended" if mode == "a" else "Written"
        return True, f"{action} file: {path} ({len(content)} chars)"
    except Exception as e:
        return False, f"Write failed: {e}"

def do_delete_file(path):
    try:
        p = Path(path).resolve()
        if not p.exists():
            return False, f"Path not found: {path}"
        forbidden = ["C:\\Windows", "C:\\Program Files", "C:\\System32", "C:\\", "D:\\"]
        abs_path = str(p).lower()
        for f in forbidden:
            if abs_path == f.lower() or abs_path.startswith(f.lower()):
                return False, "Not allowed to delete system or root directory"
        if p.is_dir():
            import shutil
            shutil.rmtree(p)
            return True, f"Deleted directory: {path}"
        else:
            p.unlink()
            return True, f"Deleted file: {path}"
    except Exception as e:
        return False, f"Delete failed: {e}"

def do_list_dir(path):
    try:
        p = Path(path).resolve()
        if not p.exists():
            return f"[Error] Path not found: {path}"
        if not p.is_dir():
            return f"[Error] Not a directory: {path}"
        lines = [f"Directory: {p}", ""]
        for entry in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            try:
                st = entry.stat()
                dtype = "[DIR]" if entry.is_dir() else "     "
                mtime = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
                lines.append(f"{dtype} {mtime} {st.st_size:>8}B  {entry.name}")
            except Exception:
                dtype = "[DIR]" if entry.is_dir() else "     "
                lines.append(f"{dtype}                   {entry.name}")
        return "\n".join(lines)
    except Exception as e:
        return f"[Error] {e}"

def do_execute_cmds(commands):
    outputs = []
    for cmd in commands:
        try:
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, encoding="gbk", timeout=30)
            if result.returncode == 0:
                outputs.append(f"[OK] {cmd}")
                if result.stdout.strip():
                    outputs.append(result.stdout.strip())
            else:
                outputs.append(f"[FAIL] {cmd}: {result.stderr.strip()}")
                return False, "\n".join(outputs)
        except Exception as e:
            outputs.append(f"[ERROR] {cmd}: {e}")
            return False, "\n".join(outputs)
    return True, "\n".join(outputs)


# =============================================
# 路由 - 聊天 API（流式 + 自动执行 action）
# =============================================

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    if not data:
        return jsonify({"error": "Empty request"}), 400

    user_input = data.get("message", "").strip()
    session_id = data.get("session_id", "default")
    if not user_input:
        return jsonify({"error": "Message is empty"}), 400

    session = get_session(session_id)
    history = list(session["history"])

    def generate():
        nonlocal history
        max_rounds = 5
        current_input = user_input
        final_answer = ""

        for _ in range(max_rounds):
            messages = build_messages(current_input, history)

            # 流式收集 LLM 输出
            llm_output = ""
            for event in call_llm_stream(messages):
                yield event
                prefix = "data: "
                if event.startswith(prefix):
                    try:
                        parsed = json.loads(event[len(prefix):].strip())
                        if "content" in parsed:
                            llm_output += parsed["content"]
                    except Exception:
                        pass

            llm_output = llm_output.strip()
            if not llm_output:
                break

            # 尝试解析 action
            action_data = try_parse_action(llm_output)
            if action_data is None:
                # 普通聊天
                final_answer = llm_output
                session["history"].append((current_input, llm_output))
                session["last_response"] = llm_output
                maybe_compress(session)
                break

            action = action_data.get("action")

            if action == "chat":
                response = action_data.get("response", "")
                if response:
                    yield "data: " + json.dumps({"content": response}) + "\n\n"
                final_answer = response
                session["history"].append((current_input, final_answer))
                session["last_response"] = final_answer
                maybe_compress(session)
                break

            elif action == "read_file":
                path = action_data.get("path", "")
                result = do_read_file(path)
                yield "data: " + json.dumps({"content": f"\n\n[System] File content:\n{result}\n\n"}) + "\n\n"
                current_input = f"User said: {user_input}\n\nSystem read file {path}, content:\n{result}\n\nReply to the user. Output chat action only."
                history.append((f"(System: read {path})", f"(file content, {len(result)} chars)"))

            elif action == "write_file":
                path = action_data.get("path", "")
                content = action_data.get("content", "")
                mode = action_data.get("mode", "w")
                ok, msg = do_write_file(path, content, mode)
                result = f"[{'OK' if ok else 'FAIL'}] {msg}"
                yield "data: " + json.dumps({"content": f"\n\n[System] {result}\n\n"}) + "\n\n"
                current_input = f"User said: {user_input}\n\nSystem result: {result}\n\nTell the user. Output chat action only."
                history.append((f"(System: write {path})", result))

            elif action == "delete_file":
                path = action_data.get("path", "")
                ok, msg = do_delete_file(path)
                result = f"[{'OK' if ok else 'FAIL'}] {msg}"
                yield "data: " + json.dumps({"content": f"\n\n[System] {result}\n\n"}) + "\n\n"
                current_input = f"User said: {user_input}\n\nSystem result: {result}\n\nTell the user. Output chat action only."
                history.append((f"(System: delete {path})", result))

            elif action == "mkdir":
                path = action_data.get("path", "")
                try:
                    Path(path).mkdir(parents=True, exist_ok=True)
                    result = f"[OK] Created directory: {path}"
                except Exception as e:
                    result = f"[FAIL] {e}"
                yield "data: " + json.dumps({"content": f"\n\n[System] {result}\n\n"}) + "\n\n"
                current_input = f"User said: {user_input}\n\nSystem result: {result}\n\nTell the user. Output chat action only."
                history.append((f"(System: mkdir {path})", result))

            elif action == "list_dir":
                path = action_data.get("path", ".")
                result = do_list_dir(path)
                yield "data: " + json.dumps({"content": f"\n\n[System] Directory listing:\n{result}\n\n"}) + "\n\n"
                current_input = f"User said: {user_input}\n\nSystem listed directory:\n{result}\n\nReply based on this info. Output chat action only."
                history.append((f"(System: list {path})", f"(entries found)"))

            elif action == "execute":
                cmds = action_data.get("commands", [])
                ok, output = do_execute_cmds(cmds)
                result = f"[{'OK' if ok else 'FAIL'}] {output}"
                yield "data: " + json.dumps({"content": f"\n\n[System] {result}\n\n"}) + "\n\n"
                current_input = f"User said: {user_input}\n\nSystem result:\n{result}\n\nTell the user. Output chat action only."
                history.append((f"(System: exec cmd)", output[:200]))

            else:
                final_answer = llm_output
                session["history"].append((current_input, llm_output))
                session["last_response"] = llm_output
                maybe_compress(session)
                break

        yield "data: " + json.dumps({"done": True}) + "\n\n"
        if final_answer:
            session["last_response"] = final_answer

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        }
    )


# =============================================
# 路由 - 文件操作 API（前端侧边栏用）
# =============================================

@app.route("/api/files/list", methods=["POST"])
def api_list_files():
    data = request.get_json() or {}
    path = data.get("path", ".")
    try:
        p = Path(path).resolve()
        if not p.exists():
            return jsonify({"error": f"Path not found: {p}"}), 404
        if not p.is_dir():
            return jsonify({"error": f"Not a directory: {p}"}), 400
        items = []
        for entry in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            try:
                st = entry.stat()
                items.append({
                    "name": entry.name,
                    "path": str(entry.resolve()),
                    "is_dir": entry.is_dir(),
                    "size": st.st_size,
                    "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
                })
            except Exception:
                items.append({
                    "name": entry.name,
                    "path": str(entry.resolve()),
                    "is_dir": entry.is_dir(),
                    "size": 0,
                    "modified": "-",
                })
        return jsonify({"path": str(p), "parent": str(p.parent) if p.parent != p else None, "items": items})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/files/read", methods=["POST"])
def api_read_file():
    data = request.get_json() or {}
    file_path = data.get("path", "")
    if not file_path:
        return jsonify({"error": "No path provided"}), 400
    content = do_read_file(file_path)
    if content.startswith("[Error]"):
        return jsonify({"error": content}), 400
    p = Path(file_path).resolve()
    return jsonify({
        "path": str(p), "name": p.name,
        "size": p.stat().st_size, "content": content
    })


@app.route("/api/files/write", methods=["POST"])
def api_write_file():
    data = request.get_json() or {}
    file_path = data.get("path", "")
    content = data.get("content", "")
    mode = data.get("mode", "w")
    if not file_path:
        return jsonify({"error": "No path"}), 400
    ok, msg = do_write_file(file_path, content, mode)
    if ok:
        return jsonify({"status": "ok", "message": msg, "path": str(Path(file_path).resolve())})
    return jsonify({"error": msg}), 400


@app.route("/api/files/delete", methods=["POST"])
def api_delete_file():
    data = request.get_json() or {}
    file_path = data.get("path", "")
    if not file_path:
        return jsonify({"error": "No path"}), 400
    ok, msg = do_delete_file(file_path)
    if ok:
        return jsonify({"status": "ok", "message": msg})
    return jsonify({"error": msg}), 400


@app.route("/api/files/mkdir", methods=["POST"])
def api_mkdir():
    data = request.get_json() or {}
    dir_path = data.get("path", "")
    if not dir_path:
        return jsonify({"error": "No path"}), 400
    try:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        return jsonify({"status": "ok", "message": f"Created directory: {dir_path}"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# =============================================
# 路由 - 历史管理
# =============================================

@app.route("/api/history", methods=["GET"])
def get_history():
    sid = request.args.get("session_id", "default")
    session = get_session(sid)
    return jsonify({"history": [{"user": u, "assistant": a} for u, a in session["history"]]})

@app.route("/api/history/clear", methods=["POST"])
def clear_history():
    sid = request.json.get("session_id", "default")
    session = get_session(sid)
    session["history"].clear()
    session["last_response"] = ""
    return jsonify({"status": "ok"})


# =============================================
# 路由 - 主页
# =============================================

@app.route("/")
def index():
    return render_template("chat.html")


# =============================================
# 入口
# =============================================

if __name__ == "__main__":
    templates_dir = Path(__file__).parent / "templates"
    templates_dir.mkdir(exist_ok=True)
    print("[Start] LLM Chat Server...")
    print("   http://localhost:5000")
    print(f"   Log: {LOG_FILE}")
    print()
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
