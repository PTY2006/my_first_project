#!/usr/bin/env python3
"""
LLM 交互式命令行工具 - 支持自动压缩 + 5W信息提取 + 智能检索
在 llm_test_compressed.py 基础上增加：
1. 每次压缩后自动从对话中抽取5W信息（Who/What/When/Where/Why）写入 D:\chat-log\log.txt
2. 支持 /search 或模型自主输出 {"action":"search", "query":"xxx"} 来检索历史日志
"""

import os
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
CONTEXT_MAX_CHARS = 3000
COMPRESS_RATIO = 0.7
LOG_FILE = Path("D:/chat-log/log.txt")   # 5W信息日志路径

conversation_history = deque(maxlen=HISTORY_MAXLEN)
last_chat_response = ""


def load_env():
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        print(f"错误: 未找到 .env 文件，请确保 {env_path} 存在")
        return {}
    env_vars = {}
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                env_vars[k.strip()] = v.strip()
    return env_vars


def build_system_prompt():
    """增强 system prompt，加入 search action（function call）"""
    return """你是一个智能助手，根据用户输入返回 JSON。你可以使用以下三种 action：

1. 普通聊天/续写/回答问题：
   {"action": "chat", "response": "你的回复内容"}

2. 执行系统命令：
   {"action": "execute", "commands": ["命令1", "命令2"]}

3. 检索历史日志（当用户明确要求查找历史、回忆之前聊过什么，或者你判断需要从日志中获取信息时）：
   {"action": "search", "query": "需要查询的关键词或问题"}

重要规则：
- 只输出 JSON，不要输出任何其他文字。
- 对于需要回顾之前讨论内容的问题（例如“上周我们讨论过什么？”、“之前提到的bug原因是什么？”），请主动使用 search action。
- 对于 /search 开头的输入，你应该直接输出 search action。
- 其他规则保持不变。

示例：
用户：之前提到的那个重要日期是什么？
输出：{"action": "search", "query": "重要日期"}

用户：列出所有 .py 文件
输出：{"action": "execute", "commands": ["ls *.py"]}

用户：继续写故事
输出：{"action": "chat", "response": "（续写内容）"}
"""


def build_user_message_with_history(user_input):
    if not conversation_history:
        return user_input
    history_text = "【对话历史】：\n"
    total_len = 0
    for idx, (usr, asst) in enumerate(conversation_history, 1):
        block = f"{idx}. 用户：{usr}\n   助手：{asst}\n"
        if total_len + len(block) > CONTEXT_MAX_CHARS:
            break
        history_text += block
        total_len += len(block)
    current = f"\n【当前用户】：\n{user_input}\n\n请根据对话历史和当前消息返回 JSON。"
    return history_text + current


def call_llm(base_url, model, api_key, system_prompt, user_message, temperature=0.7, timeout=120):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 4000
    }
    if not base_url.endswith("/"):
        base_url += "/"
    url = base_url + "chat/completions"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
            if "choices" in result and len(result["choices"]) > 0:
                return result["choices"][0]["message"]["content"]
            return None
    except Exception as e:
        print(f"❌ LLM 调用失败: {e}")
        return None


def extract_5w_and_log(base_url, model, api_key, temperature):
    """从当前对话历史中提取5W信息，追加写入 LOG_FILE"""
    if not conversation_history:
        return
    # 构建包含完整历史的文本
    history_text = ""
    for usr, asst in conversation_history:
        history_text += f"用户：{usr}\n助手：{asst}\n\n"
    prompt = f"""根据以下对话内容，提取关键信息，按照 5W 规则输出：
- Who（涉及的人物/角色）
- What（核心事件/主题/活动）
- When（时间点/时间段）
- Where（地点）
- Why（原因或目的）

如果某项信息缺失，请写“无”。输出格式为纯文本，每行一个条目。

对话内容：
{history_text}

输出：
Who: 
What: 
When: 
Where: 
Why: 
"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    messages = [
        {"role": "system", "content": "你是一个信息提取助手，只输出5W条目。"},
        {"role": "user", "content": prompt}
    ]
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 1000
    }
    if not base_url.endswith("/"):
        base_url += "/"
    url = base_url + "chat/completions"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                                           headers=headers, method="POST"), timeout=60) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            content = result["choices"][0]["message"]["content"].strip()
            # 添加时间戳后写入
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"\n[时间: {timestamp}]\n{content}\n{'-'*40}\n")
            print(f"📝 5W信息已保存至 {LOG_FILE}")
    except Exception as e:
        print(f"⚠️ 5W信息提取失败: {e}")


def compress_history(base_url, model, api_key, temperature):
    global conversation_history
    if len(conversation_history) <= 5:
        return False
    history_list = list(conversation_history)
    total_turns = len(history_list)
    split_idx = int(total_turns * COMPRESS_RATIO)
    if split_idx == 0:
        split_idx = 1
    if split_idx >= total_turns:
        split_idx = total_turns - 1

    compress_part = history_list[:split_idx]
    keep_part = history_list[split_idx:]

    compress_text = ""
    for usr, asst in compress_part:
        compress_text += f"用户：{usr}\n助手：{asst}\n\n"
    prompt = f"请将下面的对话总结为简洁摘要（保留关键信息）：\n{compress_text}\n摘要："
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    messages = [
        {"role": "system", "content": "你是一个总结助手，只输出摘要内容。"},
        {"role": "user", "content": prompt}
    ]
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 1500
    }
    if not base_url.endswith("/"):
        base_url += "/"
    url = base_url + "chat/completions"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                                           headers=headers, method="POST"), timeout=90) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            summary = result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"❌ 压缩失败: {e}")
        return False

    new_history = deque(maxlen=HISTORY_MAXLEN)
    new_history.append(("[历史摘要]", summary))
    for usr, asst in keep_part:
        new_history.append((usr, asst))
    conversation_history = new_history
    print(f"\n📚 对话已压缩：原 {total_turns} 轮 → 摘要 + {len(keep_part)} 轮")
    # 压缩后自动调用5W提取
    extract_5w_and_log(base_url, model, api_key, temperature)
    return True


def maybe_compress_history(base_url, model, api_key, temperature):
    if len(conversation_history) <= 5:
        return
    total_chars = sum(len(usr) + len(asst) for usr, asst in conversation_history)
    if total_chars <= CONTEXT_MAX_CHARS and len(conversation_history) <= 5:
        return
    print(f"⚙️ 触发压缩（轮数={len(conversation_history)}, 字符数={total_chars}）...")
    compress_history(base_url, model, api_key, temperature)


def search_in_log(query, base_url, model, api_key, temperature):
    """读取 LOG_FILE 所有内容，让 LLM 根据 query 查找相关信息"""
    if not LOG_FILE.exists():
        return "历史日志文件不存在，还没有5W记录。"
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        log_content = f.read()
    if not log_content.strip():
        return "日志文件中暂无有效内容。"
    prompt = f"""用户想要查找以下信息：{query}

请根据下面的聊天历史日志（按时间存储的5W记录），找出与用户查询相关的内容，并给出清晰、自然的回答。如果找不到相关信息，就如实说“未找到相关记录”。

日志内容：
{log_content}

回答："""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    messages = [
        {"role": "system", "content": "你是一个信息检索助手，根据日志回答用户问题。"},
        {"role": "user", "content": prompt}
    ]
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 2000
    }
    if not base_url.endswith("/"):
        base_url += "/"
    url = base_url + "chat/completions"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                                           headers=headers, method="POST"), timeout=90) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"检索失败: {e}"


def handle_search_action(query, user_original_input, base_url, model, api_key, temperature):
    """执行 search action：从日志中检索，再调用一次 LLM 结合用户原始指令生成最终回复"""
    retrieved = search_in_log(query, base_url, model, api_key, temperature)
    # 将检索结果和用户原始问题一起再次请求模型（chat 模式）
    system_prompt = "你是一个智能助手，根据提供的检索结果和用户问题，给出完整、有帮助的回答。"
    user_prompt = f"""用户原始指令：{user_original_input}

从历史日志中检索到的信息：
{retrieved}

请根据以上信息回答用户。如果检索结果不足以回答，可以结合自己的知识。"""
    final_response = call_llm(base_url, model, api_key, system_prompt, user_prompt, temperature, timeout=90)
    if not final_response:
        return "无法生成回复，请稍后重试。"
    return final_response


def execute_commands(commands):
    outputs = []
    for cmd in commands:
        try:
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, encoding="gbk")
            if result.returncode == 0:
                outputs.append(f"[成功] {cmd}\n{result.stdout.strip()}")
            else:
                outputs.append(f"[失败] {cmd}\n错误: {result.stderr.strip()}")
                return False, "\n".join(outputs)
        except Exception as e:
            outputs.append(f"[异常] {cmd}\n{str(e)}")
            return False, "\n".join(outputs)
    return True, "\n".join(outputs)


def write_content_to_file(file_path, content, mode="w"):
    try:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, mode, encoding="utf-8") as f:
            f.write(content)
        return True, f"成功{'写入' if mode == 'w' else '追加'}文件: {path}"
    except Exception as e:
        return False, f"写入文件失败: {str(e)}"


def handle_write_last_chat(user_input):
    global last_chat_response
    if not last_chat_response:
        return False, "没有找到最近生成的内容。"
    import re
    text = user_input.lower()
    if re.search(r'(把|将).*?刚刚.*?写入', text) or re.search(r'保存.*?上次.*?内容', text):
        path_match = re.search(r'([A-Za-z]:\\[^\s]+\.\w+)', user_input)
        if not path_match:
            return False, "请提供完整的文件路径。"
        file_path = path_match.group(1)
        mode = "a" if re.search(r'追加|添加|不要覆盖', text) else "w"
        action_desc = "追加" if mode == "a" else "覆盖写入"
        print(f"\n📄 将最近内容 {action_desc} 到 {file_path}")
        confirm = input("确认？(Y/n): ").strip().lower()
        if confirm in ['n', 'no']:
            return True, "已取消。"
        success, msg = write_content_to_file(file_path, last_chat_response, mode)
        return True, msg
    return False, ""


def main():
    global last_chat_response, conversation_history
    env = load_env()
    if not env:
        return
    base_url = env.get("LLM_BASE_URL")
    model = env.get("LLM_MODEL")
    api_key = env.get("LLM_API_KEY")
    if not all([base_url, model, api_key]):
        print("错误: .env 配置缺失")
        return
    temperature = float(env.get("LLM_TEMPERATURE", "0.7"))
    system_prompt = build_system_prompt()

    print("\n" + "=" * 60)
    print(" LLM 智能助手 - 支持自动压缩、5W日志、智能检索")
    print(f" 模型: {model} | 日志路径: {LOG_FILE}")
    print(" 新增: /search <关键词> 或模型自动检索历史记录")
    print("=" * 60)

    while True:
        try:
            user_input = input("你: ").strip()
            if user_input.lower() in ["/quit", "/exit", "q"]:
                print("👋 再见！")
                break
            if not user_input:
                continue
            if user_input.lower() == "/history":
                if not conversation_history:
                    print("暂无历史。")
                else:
                    for i, (usr, asst) in enumerate(conversation_history, 1):
                        print(f"{i}. 用户: {usr[:60]}\n   助手: {asct[:100]}\n")
                print()
                continue
            if user_input.lower() == "/clear":
                conversation_history.clear()
                last_chat_response = ""
                print("✅ 历史已清空\n")
                continue

            handled, msg = handle_write_last_chat(user_input)
            if handled:
                print(msg, "\n")
                continue

            # 检测快捷 /search 命令
            if user_input.strip().startswith("/search"):
                query = user_input[7:].strip()
                if not query:
                    print("❌ 请提供搜索关键词，例如：/search 昨天讨论的bug")
                    continue
                print("🔍 正在检索历史日志...")
                result = handle_search_action(query, user_input, base_url, model, api_key, temperature)
                print("助手:", result)
                conversation_history.append((user_input, result))
                last_chat_response = result
                maybe_compress_history(base_url, model, api_key, temperature)
                print()
                continue

            # 正常 LLM 调用（支持模型自主 search）
            user_msg_with_context = build_user_message_with_history(user_input)
            print("🤖 思考中...")
            response_text = call_llm(base_url, model, api_key, system_prompt, user_msg_with_context, temperature, timeout=120)
            if not response_text:
                print("❌ 无响应\n")
                continue

            try:
                clean = response_text.strip()
                if clean.startswith("```json"):
                    clean = clean[7:]
                if clean.startswith("```"):
                    clean = clean[3:]
                if clean.endswith("```"):
                    clean = clean[:-3]
                data = json.loads(clean)
            except json.JSONDecodeError:
                print("⚠️ 非JSON响应，作为普通聊天处理")
                print("助手:", response_text)
                conversation_history.append((user_input, response_text))
                last_chat_response = response_text
                maybe_compress_history(base_url, model, api_key, temperature)
                print()
                continue

            action = data.get("action")
            if action == "chat":
                resp = data.get("response", "")
                if not resp:
                    print("❌ 空响应")
                    continue
                print("助手:", resp)
                conversation_history.append((user_input, resp))
                last_chat_response = resp
                maybe_compress_history(base_url, model, api_key, temperature)
                print()
            elif action == "execute":
                cmds = data.get("commands", [])
                if not cmds:
                    print("❌ 无命令")
                    continue
                print("\n📜 命令列表:")
                for i, c in enumerate(cmds, 1):
                    print(f"  {i}. {c}")
                confirm = input("\n执行？(Y/n): ").strip().lower()
                if confirm in ['n', 'no']:
                    print("取消\n")
                    continue
                ok, out = execute_commands(cmds)
                print("\n执行结果:\n", out, "\n")
            elif action == "search":
                query = data.get("query", "")
                if not query:
                    print("❌ search action 缺少 query 字段")
                    continue
                print(f"🔍 模型请求检索: {query}")
                final_ans = handle_search_action(query, user_input, base_url, model, api_key, temperature)
                print("助手:", final_ans)
                conversation_history.append((user_input, final_ans))
                last_chat_response = final_ans
                maybe_compress_history(base_url, model, api_key, temperature)
                print()
            else:
                print(f"❌ 未知 action: {action}\n")
        except KeyboardInterrupt:
            print("\n👋 再见！")
            break
        except Exception as e:
            print(f"❌ 错误: {e}\n")


if __name__ == "__main__":
    main()