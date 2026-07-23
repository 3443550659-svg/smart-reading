# Smart Reading

基于 LangChain + 通义千问的 **PDF 智能问答（RAG）** 项目。

给定一篇 PDF，系统会完成文档切分、向量化入库、检索增强生成，并支持多轮追问（含指代消解）。

> 说明：项目骨架来自 AI 应用实践课程案例，我在此基础上整理了工程结构、运行入口与依赖说明，便于作为个人技术作品展示。

## 功能亮点

- **离线索引**：PDF（本地 / URL）→ 中文友好切分 → DashScope Embedding → Chroma 持久化
- **在线问答**：查询改写 → 向量召回 → LLM 重排序 → 带引用的答案生成
- **多轮对话**：维护会话历史，支持「它 / 刚才那篇」等指代追问
- **可复用入口**：`PDFQA` 类 + CLI 交互模式

## 技术栈

| 模块 | 技术 |
|------|------|
| LLM / Embedding | 通义千问（DashScope） |
| 编排 | LangChain |
| 向量库 | Chroma |
| PDF 解析 | PyMuPDF |

## 项目结构

```text
smart-reading/
├── run.py                 # CLI 入口
├── config/setting.py      # 切分与向量库配置
├── indexing/              # 索引：加载、切分、哈希、向量库
├── querying/              # 查询：改写、召回、重排、生成
├── data/files/            # 示例 PDF
└── test/                  # 冒烟测试
```

## 快速开始

### 1. 安装依赖

```bash
cd smart-reading
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
copy .env.example .env   # Windows
# cp .env.example .env   # macOS / Linux
```

编辑 `.env`，填入你的 `DASHSCOPE_API_KEY`。

### 3. 运行问答

交互模式（默认使用仓库内示例 PDF）：

```bash
python run.py
```

指定 PDF / 问题：

```bash
python run.py --pdf data/files/sample_document.pdf -q "这篇文档的主题是什么？"
```

多轮示例：

```bash
python run.py -q "GPT-3的论文链接是什么？" -q "它的Transformer层数有多少层？"
```

## 核心链路

```text
PDF
 └─ IndexingPipeline
     ├─ PdfIngestor（加载 + 切分）
     ├─ PdfBytesStore（内容哈希，避免重复建库）
     └─ VectorStoreManager（Chroma）

Question
 └─ RagPipeline
     ├─ QueryRewriter（指代消解）
     ├─ Vector Recall
     ├─ RerankPipeline（LLM 精排）
     └─ AnswerGenerator（带引用回答）
```

## 简历可写的技术点

1. 搭建完整 RAG 流水线（索引 / 检索 / 生成解耦）
2. 使用文件内容哈希做向量库复用，降低重复 Embedding 成本
3. 结合规则触发 + LLM 的查询改写，提升多轮追问命中率
4. LLM 批量重排序，平衡召回广度与答案相关性

## 说明

- 运行会调用 DashScope API，请注意用量
- `chroma_db/`、`temp/`、`.env` 已加入 `.gitignore`
- 示例 PDF 仅用于演示，可替换为自己的文档
