#!/usr/bin/env python3
"""
LLM 交互式命令行工具 - 支持自动压缩对话历史
- 保留所有原有功能（多轮对话、续写、执行命令、保存回复）
- 新增：当对话轮数 > 5 或总字符数 > 3000 时，主动调用 LLM 对前70%历史生成摘要，
  保留最近30%完整对话，实现上下文压缩。
"""

import os
import json
import subprocess
import urllib.request
import urllib.error
from pathlib import Path
from collections import deque

# ========== 配置 ==========
ROOT_DIR = Path(__file__).parent.parent
HISTORY_MAXLEN = 20          # 实际历史最大长度，压缩时会重建，放宽限制
CONTEXT_MAX_CHARS = 3000     # 触发压缩的字符数阈值
COMPRESS_RATIO = 0.7         # 前70%历史用于生成摘要，后30%保留原文

# 全局变量：对话历史（存储 (user_msg, assistant_msg) 元组）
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
    """构建 system prompt，要求 LLM 输出结构化 JSON"""
    return """你是一个智能助手，需要根据用户输入返回 JSON 格式的响应。你必须严格遵守以下格式：

## 情况1：普通聊天、写故事、回答问题等（不需要执行系统命令）
返回：
{"action": "chat", "response": "你的回复内容"}

## 情况2：用户要求执行系统命令（如列出文件、创建目录等）
返回：
{"action": "execute", "commands": ["具体命令1", "具体命令2"]}

## 重要规则：
- 只输出 JSON，不要输出任何其他文字（包括解释、标记等）。
- 对于写故事或续写：如果用户说“继续”、“下一章”、“接着写”，你需要根据之前对话历史中的上文自然续写。
- 对于普通聊天：直接给出回复内容。

示例：
用户：写一首关于春天的诗
输出：{"action": "chat", "response": "春水碧于天，画船听雨眠..."}

用户：列出当前目录下所有 .py 文件
输出：{"action": "execute", "commands": ["ls *.py"]}   # Linux/macOS
或    {"action": "execute", "commands": ["dir *.py"]}   # Windows

用户：继续
输出：{"action": "chat", "response": "（根据上文续写的内容）"}
"""


def build_user_message_with_history(user_input):
    """将对话历史拼接到用户消息中，实现上下文承接（用于普通调用）"""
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

    current = f"\n【当前用户】：\n{user_input}\n\n请根据对话历史（如果有）和当前用户消息，返回正确的 JSON。"
    return history_text + current


def call_llm(base_url, model, api_key, system_prompt, user_message, temperature=0.7, timeout=120):
    """调用 LLM，返回原始响应文本"""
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
            else:
                return None
    except urllib.error.URLError as e:
        if "timed out" in str(e).lower():
            print(f"❌ LLM 请求超时（{timeout}秒），请减少字数或稍后重试。")
        else:
            print(f"❌ LLM 请求失败: {e}")
        return None
    except Exception as e:
        print(f"❌ LLM 调用异常: {e}")
        return None


def compress_history(base_url, model, api_key, temperature):
    """
    压缩对话历史：
    - 计算分割点（前70%轮次压缩，后30%完整保留）
    - 调用 LLM 将前半部分生成摘要
    - 重建 conversation_history 为 (摘要条目, 后30%原始对话)
    """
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

    # 待压缩的部分
    compress_part = history_list[:split_idx]
    keep_part = history_list[split_idx:]

    # 构建压缩提示词
    compress_text = ""
    for usr, asst in compress_part:
        compress_text += f"用户：{usr}\n助手：{asst}\n\n"
    prompt = f"""请将下面的对话内容总结为一个简洁的摘要，保留关键人物、主要话题、重要决策和未解决的问题。只输出摘要文本，不要输出其他内容。

对话内容：
{compress_text}
摘要："""

    # 调用 LLM 生成摘要（临时使用系统默认system，不需要JSON）
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    msg = [
        {"role": "system", "content": "你是一个擅长总结对话的助手，只输出摘要内容。"},
        {"role": "user", "content": prompt}
    ]
    payload = {
        "model": model,
        "messages": msg,
        "temperature": temperature,
        "max_tokens": 1500
    }
    if not base_url.endswith("/"):
        base_url += "/"
    url = base_url + "chat/completions"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            result = json.loads(response.read().decode("utf-8"))
            summary = result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"❌ 压缩摘要失败: {e}")
        return False

    # 重建历史：摘要 + 保留的最近对话
    new_history = deque(maxlen=HISTORY_MAXLEN)
    # 摘要条目（使用特殊格式，用户位置放“[历史摘要]”，助手位置放摘要内容）
    new_history.append(("[历史摘要]", summary))
    for usr, asst in keep_part:
        new_history.append((usr, asst))
    conversation_history = new_history
    print(f"\n📚 对话已压缩：原 {total_turns} 轮 → 摘要 + {len(keep_part)} 轮最新对话\n")
    return True


def maybe_compress_history(base_url, model, api_key, temperature):
    """检测是否满足压缩条件，若满足则执行压缩"""
    if len(conversation_history) <= 5:
        return
    # 计算当前历史总字符数
    total_chars = 0
    for usr, asst in conversation_history:
        total_chars += len(usr) + len(asst)
    if total_chars <= CONTEXT_MAX_CHARS and len(conversation_history) <= 5:
        return
    print(f"⚙️ 触发历史压缩（轮数={len(conversation_history)}, 字符数={total_chars}）...")
    compress_history(base_url, model, api_key, temperature)


def execute_commands(commands):
    """执行 CMD 命令（Windows下使用gbk编码）"""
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
        return False, "没有找到最近生成的内容。请先生成一些内容（例如：写一篇小说），然后再尝试保存。"
    import re
    text = user_input.lower()
    if re.search(r'(把|将).*?刚刚.*?写入', text) or re.search(r'保存.*?上次.*?内容', text):
        path_match = re.search(r'([A-Za-z]:\\[^\s]+\.\w+)', user_input)
        if not path_match:
            return False, "请提供完整的文件路径，例如：把刚刚的内容写入 D:\\ches\\455.txt"
        file_path = path_match.group(1)
        if re.search(r'追加|添加|不要覆盖', text):
            mode = "a"
            action_desc = "追加"
        else:
            mode = "w"
            action_desc = "覆盖写入"
        print(f"\n📄 准备将最近生成的内容（共 {len(last_chat_response)} 字符）{action_desc}到文件：{file_path}")
        confirm = input("是否执行？(Y/n): ").strip().lower()
        if confirm == 'n' or confirm == 'no':
            return True, "已取消写入。"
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
        print("错误: .env 文件中缺少必要配置 (LLM_BASE_URL, LLM_MODEL, LLM_API_KEY)")
        return
    temperature = float(env.get("LLM_TEMPERATURE", "0.7"))

    system_prompt = build_system_prompt()

    print("\n" + "=" * 60)
    print(" LLM 命令行工具（自动压缩历史）")
    print(f" API: {base_url} | 模型: {model}")
    print(" 新增功能：当对话超过5轮或总字符>3000时自动压缩上下文（前70%摘要+后30%原文）")
    print("=" * 60)
    print(" 说明: 输入自然语言，支持多轮记忆、续写故事、执行命令。")
    print(" 命令: /history 查看对话历史，/clear 清空历史，/quit 退出\n")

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
                    print("暂无对话历史。")
                else:
                    print("\n--- 对话历史 ---")
                    for i, (usr, asst) in enumerate(conversation_history, 1):
                        print(f"{i}. 用户: {usr[:80]}{'...' if len(usr)>80 else ''}")
                        print(f"   助手: {asst[:120]}{'...' if len(asst)>120 else ''}\n")
                print()
                continue

            if user_input.lower() == "/clear":
                conversation_history.clear()
                last_chat_response = ""
                print("✅ 对话历史已清空。\n")
                continue

            # 写入文件功能
            handled, msg = handle_write_last_chat(user_input)
            if handled:
                print(msg)
                print()
                continue

            # 构建带历史的消息
            user_msg_with_context = build_user_message_with_history(user_input)

            print("🤖 正在思考...")
            response_text = call_llm(base_url, model, api_key, system_prompt, user_msg_with_context, temperature, timeout=120)
            if not response_text:
                print("❌ LLM 响应失败，请重试。\n")
                continue

            # 解析 JSON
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
                print("⚠️ LLM 未返回有效 JSON，将作为普通文本处理。")
                print("助手:", response_text)
                conversation_history.append((user_input, response_text))
                last_chat_response = response_text
                # 压缩检测
                maybe_compress_history(base_url, model, api_key, temperature)
                print()
                continue

            action = data.get("action")
            if action == "chat":
                response_content = data.get("response", "")
                if not response_content:
                    print("❌ LLM 返回的 response 为空。")
                    continue
                print("助手:", response_content)
                conversation_history.append((user_input, response_content))
                last_chat_response = response_content
                # 自动压缩检测
                maybe_compress_history(base_url, model, api_key, temperature)
                print()
            elif action == "execute":
                commands = data.get("commands", [])
                if not commands:
                    print("❌ 没有生成任何命令。")
                    continue
                print("\n📜 将要执行的命令：")
                for i, cmd in enumerate(commands, 1):
                    print(f"  {i}. {cmd}")
                confirm = input("\n是否执行这些命令？(Y/n): ").strip().lower()
                if confirm == 'n' or confirm == 'no':
                    print("已取消执行。\n")
                    continue
                success, output = execute_commands(commands)
                print("\n执行结果：")
                print(output)
                print()
            else:
                print(f"❌ 未知的 action: {action}\n")
        except KeyboardInterrupt:
            print("\n👋 再见！")
            break
        except Exception as e:
            print(f"❌ 发生错误: {e}\n")


if __name__ == "__main__":
    main()