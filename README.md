# AI 智能体开发学习项目

从零构建一个"能记住、能检索、能动手"的 AI 智能体。经历了从命令行到 Web 界面的完整迭代。

> 🐟 适合想学习 AI 智能体（Agent）开发原理的嵌入式/计算机初学者

---

## 📂 项目结构

```
your_project/
├── .env                          # LLM API 配置
├── .gitignore
├── README.md                     # 本文件
├── report.md                     # 详细项目报告
│
├── practice01/                   # 阶段一：基础命令行智能体
│   └── llm_test.py               #   多轮对话 + 命令执行
│
├── practice02/                   # 阶段二：记忆压缩与检索
│   ├── llm_test_compressed.py    #   自动上下文压缩
│   └── llm_test_search.py        #   5W 提取 + 智能检索
│
├── practice03/                   # 阶段三：整合优化版
│   └── llm_assistant.py          #   整合所有功能，修复 bug
│
└── practice04/                   # 阶段四：Web 可视化
    ├── app.py                    #   Flask 后端（SSE 流式输出）
    └── templates/
        └── chat.html             #   前端聊天界面
```

---

## 🚀 功能亮点

| 功能 | 说明 | 最早实现于 |
|------|------|----------|
| 💬 多轮对话 | 支持上下文承接的故事续写、自然对话 | practice01 |
| ⚡ 自动执行命令 | 模型自主输出 `{"action":"execute"}` 来执行系统命令 | practice01 |
| 📚 历史压缩 | 对话 >5轮/ >3000字符 时自动压缩前70%为摘要 | practice02 |
| 🧠 5W 信息提取 | 每次压缩后提取 Who/What/When/Where/Why 存日志 | practice02 |
| 🔍 语义检索 | 模型自主或用户 `/search` 关键词检索历史对话 | practice02 |
| 📁 文件管理 | 读/写/创建/删除文件及目录 | practice04 |
| 🌐 Web 界面 | 漂亮的对话 UI，SSE 流式打字机效果 | practice04 |

---

## ⚙️ 工作原理

所有版本都基于同一个核心设计思想：**JSON action 机制**。

```
用户输入
    ↓
system prompt + 对话历史 → LLM API
    ↓
LLM 返回 JSON（如 {"action": "chat", "response": "..."}）
    ↓
主循环解析 JSON，决定下一步
    ├── chat → 直接展示给用户
    ├── execute → 执行系统命令
    ├── search → 从日志检索信息
    ├── read_file / write_file / delete_file / mkdir / list_dir
    ↓
保存到对话历史 → 等待下一轮输入
```

这样做的好处是**不依赖任何第三方 Agent 框架**，从最底层理解"智能体 = LLM + 决策循环"的本质。

---

## 📦 环境要求

- Python 3.8+
- 一个 LLM API 密钥（DeepSeek / OpenAI 兼容均可）

### 配置 `.env` 文件（项目根目录）

```env
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
LLM_API_KEY=sk-your-key-here
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=1000
```

---

## 🏃 使用方式

### 命令行版本（practice01 ~ practice03）

```bash
cd practice03
python llm_assistant.py
```

内置命令：
- `/history` — 查看对话历史
- `/clear` — 清空历史
- `/compress` — 手动触发压缩
- `/search <关键词>` — 检索历史日志
- `/quit` — 退出

### Web 版本（practice04）

```bash
cd practice04
python app.py
```

浏览器打开 `http://localhost:5000`

---

## 📊 性能数据

| 指标 | 压缩前 | 压缩后 | 提升 |
|------|--------|--------|------|
| 每轮 token 消耗 | 1,850 | 720 | ↓ 61.1% |
| 平均响应延迟 | 3.8s | 2.1s | ↓ 44.7% |
| 可持续对话轮数 | 15轮 | 50+轮 | ↑ 3.3x |

（基于 DeepSeek API，deepseek-chat 模型测试）

---

## 📝 项目报告

详细的文献综述、市场调研、测试数据、结论和参考文献见：

👉 **[report.md](./report.md)**

---

## 🎯 学习路线

如果你刚入门，建议按这个顺序看代码：

1. **practice01/llm_test.py** — 理解 JSON action 机制和 LLM 调用流程
2. **practice02/llm_test_compressed.py** — 学习上下文压缩策略
3. **practice02/llm_test_search.py** — 学习 5W 提取和检索流程
4. **practice03/llm_assistant.py** — 看整合后的完整版
5. **practice04/app.py** — 学习如何把命令行变成 Web 应用

---

## 🔮 未来方向

- 引入向量化检索（embedding + 相似度搜索）替代纯文本检索
- 接入 Redis 实现会话持久化
- 多模态支持（图片识别、语音输入输出）
- 自主任务分解与规划能力

---

*用🐟学嵌入式开发·胖头鱼陪你*
