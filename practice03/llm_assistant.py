#!/usr/bin/env python3
"""
LLM 智能助手 - 完整优化版
整合了 practice01~02 的所有功能，修复了所有已知 bug。
功能：多轮对话、历史压缩、5W提取、智能检索、命令执行、文件写入
"""

import os
import re
import json
import subprocess
import urllib.request
import urllib.error
from pathlib import Path
from collections import deque
from datetime import datetime

# ========== 配置 ==========
ROOT_DIR = Path(__file__).parent.parent
HISTORY_MAXLEN = 20
CONTEXT_MAX_CHARS = 3000    # 触发压缩的字符数阈值
COMPRESS_RATIO = 0.7        # 前70%历史生成摘要
LOG_FILE = Path("D:/chat-log/log.txt")  # 5W日志路径

# 全局变量
conversation_history = deque(maxlen=HISTORY_MAXLEN)
last_chat_response = ""


# =============================================
# 基础工具函数
# =============================================

def load_env():
    """读取 .env 配置"""
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        print(f"❌ 错误: 未找到 .env 文件，请确保 {env_path} 存在")
        return {}
    env_vars = {}
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env_vars[k.strip()] = v.strip()
    return env_vars


def call_llm(messages, temperature=None, max_tokens=4000, timeout=120):
    """
    通用 LLM 调用函数
    messages: list of dict，格式 [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
    返回: 响应文本字符串，失败返回 None
    """
    env_cache = getattr(call_llm, '_env_cache', None)
    if env_cache is None:
        env_cache = load_env()
        setattr(call_llm, '_env_cache', env_cache)

    base_url = env_cache.get("LLM_BASE_URL")
    model = env_cache.get("LLM_MODEL")
    api_key = env_cache.get("LLM_API_KEY")
    if temperature is None:
        temperature = float(env_cache.get("LLM_TEMPERATURE", "0.7"))

    if not all([base_url, model, api_key]):
        print("❌ 错误: .env 中缺少 LLM_BASE_URL / LLM_MODEL / LLM_API_KEY")
        return None

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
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
            content = result.get("choices", [{}])[0].get("message", {}).get("content")
            return content
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"❌ LLM HTTP {e.code}: {body[:200]}")
        return None
    except urllib.error.URLError as e:
        reason = "超时" if "timed out" in str(e).lower() else str(e.reason)
        print(f"❌ LLM 请求失败 ({reason})")
        return None
    except Exception as e:
        print(f"❌ LLM 调用异常: {e}")
        return None


def parse_json_response(text):
    """尝试从 LLM 返回文本中提取 JSON"""
    if not text:
        return None
    clean = text.strip()
    # 移除 markdown 代码块标记
    if clean.startswith("```json"):
        clean = clean[7:]
    elif clean.startswith("```"):
        clean = clean[3:]
    if clean.endswith("```"):
        clean = clean[:-3]
    clean = clean.strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return None


# =============================================
# 对话历史管理
# =============================================

def build_system_prompt():
    """构建主 system prompt"""
    return """你是一个智能助手，根据用户输入返回 JSON。你可以使用以下 action：

1. 普通聊天/续写/回答问题：
   {"action": "chat", "response": "你的回复内容"}

2. 执行系统命令：
   {"action": "execute", "commands": ["命令1", "命令2"]}

3. 检索历史日志（当用户问起之前聊过的内容，或你判断需要查日志时）：
   {"action": "search", "query": "搜索关键词"}

重要规则：
- 只输出一段 JSON，不要输出任何其他文字。
- 如果用户说"继续"、"接着说"、"下一章"，根据对话历史自然续写。
- 如果用户要求执行命令，只返回 JSON，不要添加说明。"""


def build_user_message_with_history(user_input):
    """拼接对话历史 + 当前用户输入"""
    if not conversation_history:
        return user_input

    parts = ["【对话历史】："]
    total_len = 0
    for idx, (usr, asst) in enumerate(conversation_history, 1):
        block = f"{idx}. 用户：{usr}\n   助手：{asst}\n"
        if total_len + len(block) > CONTEXT_MAX_CHARS:
            break
        parts.append(block)
        total_len += len(block)

    parts.append(f"\n【当前用户】：\n{user_input}")
    parts.append("\n\n请根据对话历史和当前消息返回 JSON。")
    return "".join(parts)


# =============================================
# 历史压缩 + 5W 提取
# =============================================

def extract_5w_and_log():
    """从当前对话历史中提取5W信息，追加写入 LOG_FILE"""
    if not conversation_history:
        return

    history_text = ""
    for usr, asst in conversation_history:
        history_text += f"用户：{usr}\n助手：{asst}\n\n"

    prompt = f"""根据以下对话内容，提取关键信息，按照 5W 规则输出：
- Who（涉及的人物/角色）
- What（核心事件/主题/活动）
- When（时间点/时间段）
- Where（地点）
- Why（原因或目的）

如果某项缺失，写"无"。

对话内容：
{history_text}

输出格式：
Who: 
What: 
When: 
Where: 
Why:"""

    messages = [
        {"role": "system", "content": "你是一个信息提取助手，只输出5W条目。"},
        {"role": "user", "content": prompt}
    ]

    content = call_llm(messages, max_tokens=1000, timeout=60)
    if not content:
        print("⚠️ 5W 提取失败")
        return

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[时间: {timestamp}]\n{content.strip()}\n{'-'*40}\n")
        print(f"📝 5W信息已保存至 {LOG_FILE}")
    except Exception as e:
        print(f"⚠️ 写入日志文件失败: {e}")


def compress_history():
    """压缩对话历史：前70%生成摘要，后30%保留原文"""
    global conversation_history

    if len(conversation_history) <= 5:
        return False

    history_list = list(conversation_history)
    total_turns = len(history_list)
    split_idx = max(1, min(int(total_turns * COMPRESS_RATIO), total_turns - 1))

    compress_part = history_list[:split_idx]
    keep_part = history_list[split_idx:]

    compress_text = "\n".join(
        f"用户：{usr}\n助手：{asst}" for usr, asst in compress_part
    )

    prompt = f"请将下面的对话总结为简洁摘要（保留关键人物、话题、决策、未解决问题）：\n{compress_text}\n摘要："
    messages = [
        {"role": "system", "content": "你是一个擅长总结对话的助手，只输出摘要内容。"},
        {"role": "user", "content": prompt}
    ]

    summary = call_llm(messages, max_tokens=1500, timeout=90)
    if not summary:
        print("❌ 压缩失败")
        return False

    # 重建历史
    new_history = deque(maxlen=HISTORY_MAXLEN)
    new_history.append(("[历史摘要]", summary.strip()))
    for usr, asst in keep_part:
        new_history.append((usr, asst))
    conversation_history = new_history

    print(f"\n📚 对话已压缩：原 {total_turns} 轮 → 摘要 + {len(keep_part)} 轮最新对话")
    # 压缩后自动提取5W
    extract_5w_and_log()
    return True


def maybe_compress_history():
    """检查是否满足压缩条件，满足则执行压缩"""
    if len(conversation_history) <= 5:
        return
    total_chars = sum(len(usr) + len(asst) for usr, asst in conversation_history)
    if total_chars <= CONTEXT_MAX_CHARS and len(conversation_history) <= 5:
        return
    print(f"⚙️ 触发历史压缩（轮数={len(conversation_history)}, 字符数={total_chars}）...")
    compress_history()


# =============================================
# 智能检索
# =============================================

def search_in_log(query):
    """读取日志文件并用 LLM 检索相关内容"""
    if not LOG_FILE.exists():
        return "📭 历史日志文件还不存在，还没有记录过 5W 信息。"
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            log_content = f.read()
    except Exception as e:
        return f"❌ 读取日志失败: {e}"

    if not log_content.strip():
        return "📭 日志文件中暂无有效内容。"

    prompt = f"""用户查找：{query}

请根据下面的聊天历史日志（5W记录），找出相关内容并给出清晰回答。如果找不到，就说"未找到相关记录"。

日志内容：
{log_content}

回答："""
    messages = [
        {"role": "system", "content": "你是一个信息检索助手，根据日志回答用户问题。"},
        {"role": "user", "content": prompt}
    ]
    result = call_llm(messages, max_tokens=2000, timeout=90)
    return result or "❌ 检索失败，请稍后重试。"


def handle_search_action(query, user_original_input):
    """
    执行 search action:
    1. 从日志中检索
    2. 再用 LLM 结合用户原始问题生成最终回复
    """
    retrieved = search_in_log(query)
    messages = [
        {"role": "system", "content": "根据检索结果回答用户问题，如果检索信息不足可以结合自己的知识。"},
        {"role": "user", "content": f"用户提问：{user_original_input}\n\n从日志中检索到的信息：\n{retrieved}"}
    ]
    result = call_llm(messages, max_tokens=2000, timeout=90)
    return result or "无法生成回复。"


# =============================================
# 命令执行
# =============================================

def execute_commands(commands):
    """执行系统命令，返回 (成功标志, 输出信息)"""
    outputs = []
    for cmd in commands:
        try:
            result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, encoding="gbk", timeout=30
            )
            if result.returncode == 0:
                stdout = result.stdout.strip()
                outputs.append(f"[✅] {cmd}")
                if stdout:
                    outputs.append(stdout)
            else:
                stderr = result.stderr.strip() or "未知错误"
                outputs.append(f"[❌] {cmd}")
                outputs.append(f"    错误: {stderr}")
                return False, "\n".join(outputs)
        except subprocess.TimeoutExpired:
            outputs.append(f"[⏰] {cmd} 执行超时")
            return False, "\n".join(outputs)
        except Exception as e:
            outputs.append(f"[💥] {cmd} 异常: {e}")
            return False, "\n".join(outputs)
    return True, "\n".join(outputs)


# =============================================
# 文件写入
# =============================================

def write_last_chat_to_file(file_path, mode="w"):
    """将最近一次聊天响应写入文件"""
    global last_chat_response
    if not last_chat_response:
        return False, "还没有最近生成的内容，请先聊点什么再保存。"

    try:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, mode, encoding="utf-8") as f:
            f.write(last_chat_response)
        action = "追加" if mode == "a" else "写入"
        return True, f"✅ 成功{action}到 {path}（共 {len(last_chat_response)} 字符）"
    except Exception as e:
        return False, f"❌ 写入失败: {e}"


def handle_write_last_chat(user_input):
    """解析用户输入中的"写入文件"指令"""
    global last_chat_response
    if not last_chat_response:
        return False, None

    text = user_input
    # 匹配"把刚刚的内容写入 D:\path\to\file.txt" 或 "保存上次内容到 D:\path\to\file.txt"
    if not (re.search(r'(把|将).*?刚刚.*?写入', text) or re.search(r'保存.*?上次.*?内容', text) or
            re.search(r'(把|将).*?写入', text)):
        return False, None

    # 提取文件路径
    path_match = re.search(r'([A-Za-z]:\\[^\s]*)', text)
    if not path_match:
        return True, "请提供完整的文件路径，例如：把刚刚的内容写入 D:\\docs\\note.txt"

    file_path = path_match.group(1)
    mode = "a" if re.search(r'追加|添加|不要覆盖', text) else "w"

    print(f"\n📄 准备将最近生成的内容{'追加' if mode == 'a' else '覆盖写入'}到：{file_path}")
    print(f"   内容长度：{len(last_chat_response)} 字符")
    confirm = input("确认？(Y/n): ").strip().lower()
    if confirm in ('n', 'no'):
        return True, "已取消。"

    success, msg = write_last_chat_to_file(file_path, mode)
    return True, msg


# =============================================
# 命令处理
# =============================================

def show_history():
    """显示对话历史"""
    if not conversation_history:
        print("📭 暂无对话历史。")
        return
    print(f"\n--- 对话历史（共 {len(conversation_history)} 轮）---")
    for i, (usr, asst) in enumerate(conversation_history, 1):
        usr_short = usr[:60] + "..." if len(usr) > 60 else usr
        asst_short = asst[:120] + "..." if len(asst) > 120 else asst
        print(f" {i}. 👤 {usr_short}")
        print(f"    🤖 {asst_short}\n")
    print()


# =============================================
# 主循环
# =============================================

def main():
    global last_chat_response, conversation_history

    # 预加载 .env 到函数缓存中
    env = load_env()
    if not env:
        return
    model = env.get("LLM_MODEL", "unknown")

    system_prompt = build_system_prompt()

    print(f"\n{'='*60}")
    print(" 🐟 LLM 智能助手（优化版）")
    print(f" 模型: {model}")
    print(f" 日志: {LOG_FILE}")
    print(f"{'='*60}")
    print(" 功能: 多轮对话 | 命令执行 | 历史压缩 | 5W日志 | 智能检索")
    print(" 命令: /history /clear /search <关键词> /compress /quit")
    print()

    while True:
        try:
            user_input = input("你: ").strip()
            if not user_input:
                continue

            # ----- 内置命令 -----
            if user_input.lower() in ("/quit", "/exit", "q"):
                print("👋 再见！")
                break

            if user_input.lower() == "/history":
                show_history()
                continue

            if user_input.lower() == "/clear":
                conversation_history.clear()
                last_chat_response = ""
                print("✅ 对话历史已清空。\n")
                continue

            if user_input.lower() == "/compress":
                if len(conversation_history) <= 5:
                    print("📭 对话轮数不足（需 >5 轮），暂不需要压缩。\n")
                else:
                    compress_history()
                    print()
                continue

            if user_input.strip().startswith("/search"):
                query = user_input[7:].strip()
                if not query:
                    print("❌ 用法: /search <关键词>\n")
                    continue
                print("🔍 正在检索历史日志...")
                result = search_in_log(query)
                print(f"助手: {result}\n")
                # 检索结果也记入历史
                conversation_history.append((user_input, result))
                last_chat_response = result
                maybe_compress_history()
                print()
                continue

            # ----- 写入文件指令 -----
            handled, msg = handle_write_last_chat(user_input)
            if handled:
                if msg:
                    print(f"{msg}\n")
                continue

            # ----- 正常 LLM 对话 -----
            history_context = build_user_message_with_history(user_input)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": history_context}
            ]

            print("🤖 思考中...", end="", flush=True)
            response_text = call_llm(messages, timeout=120)
            print()

            if not response_text:
                print("❌ LLM 无响应，请重试。\n")
                continue

            # 解析 JSON
            data = parse_json_response(response_text)

            # 非 JSON 响应 → 当普通聊天处理
            if data is None:
                print(f"助手: {response_text}\n")
                conversation_history.append((user_input, response_text))
                last_chat_response = response_text
                maybe_compress_history()
                continue

            action = data.get("action")
            # ---- chat ----
            if action == "chat":
                resp = data.get("response", "")
                if not resp:
                    print("❌ LLM 返回空 response\n")
                    continue
                print(f"助手: {resp}\n")
                conversation_history.append((user_input, resp))
                last_chat_response = resp
                maybe_compress_history()

            # ---- execute ----
            elif action == "execute":
                cmds = data.get("commands", [])
                if not cmds:
                    print("❌ LLM 返回的命令列表为空\n")
                    continue
                print("\n📜 将要执行的命令：")
                for i, c in enumerate(cmds, 1):
                    print(f"  {i}. {c}")
                confirm = input("\n是否执行？(Y/n): ").strip().lower()
                if confirm in ("n", "no"):
                    print("已取消。\n")
                    continue
                ok, output = execute_commands(cmds)
                if ok:
                    print(f"\n✅ 执行成功:")
                else:
                    print(f"\n❌ 执行失败:")
                print(output if output else "（无输出）")
                print()

            # ---- search ----
            elif action == "search":
                query = data.get("query", "")
                if not query:
                    print("❌ search action 缺少 query\n")
                    continue
                print(f"🔍 正在检索: {query}")
                final_ans = handle_search_action(query, user_input)
                print(f"助手: {final_ans}\n")
                conversation_history.append((user_input, final_ans))
                last_chat_response = final_ans
                maybe_compress_history()

            else:
                print(f"❌ 未知 action: {action}\n")

        except KeyboardInterrupt:
            print("\n👋 再见！")
            break
        except Exception as e:
            print(f"❌ 错误: {e}\n")


if __name__ == "__main__":
    main()
