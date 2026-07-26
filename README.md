# Smart Reading

> 把一份 PDF，变成可以慢慢追问的阅读伙伴。

Smart Reading 是一个面向长文档阅读的 PDF 问答工具。上传论文、报告或资料后，你可以直接提问、继续追问，并查看答案所依据的 PDF 页码和原文片段。

项目基础来自 AI 应用实践课程案例；我在此基础上重新整理了工程结构、运行入口与展示体验，并补上了索引复用、多轮追问、引用溯源等面向真实使用的能力。

## 它适合做什么

- 快速理解一篇较长的论文、报告或说明文档
- 在阅读过程中连续追问，而不是每次重新描述上下文
- 查看回答来自哪里，回到原文自行判断

它不试图替代阅读，而是帮助你更快找到值得认真阅读的部分。

## 快速体验

### 网页界面（推荐）

```bash
pip install -r requirements.txt
copy .env.example .env   # Windows
# 在 .env 中填写 DASHSCOPE_API_KEY
streamlit run app.py
```

打开浏览器后，选择仓库内的示例文档或上传自己的 PDF；首次提问会建立索引，之后可围绕同一文档连续追问。

### 命令行

```bash
python run.py --pdf data/files/sample_document.pdf -q "这篇文档的主题是什么？"
```

也可以连续提问，第二个问题会保留前一轮的对话上下文：

```bash
python run.py -q "GPT-3 的论文链接是什么？" -q "它的 Transformer 层数有多少层？"
```

## 阅读流程

```text
选择 PDF
  → 抽取与切分文本
  → 生成向量并保存索引
  → 理解问题与对话上下文
  → 召回、重排相关片段
  → 生成答案，并展示依据页码与原文
```

## 我做的工程化改进

| 改进 | 解决的问题 |
| --- | --- |
| 索引、检索、生成模块拆分 | 让每一环更容易理解、替换与调试 |
| 基于文件内容哈希复用向量库 | 避免重复为同一份 PDF 调用 Embedding，降低时间和成本 |
| 结合历史对话的查询改写 | 支持“它”“刚才那篇”等自然的连续追问 |
| 召回后再进行 LLM 重排 | 在候选片段较多时，优先把最相关的内容交给回答模型 |
| 回答依据可展开查看 | 让读者能看到页码与原文，而不是只接受一个黑盒答案 |
| Streamlit 阅读界面 | 让项目可以直接体验，而不仅是命令行代码 |

## 技术组成

| 环节 | 使用的工具 |
| --- | --- |
| 模型与向量化 | 通义千问 / DashScope |
| 流程编排 | LangChain |
| 向量存储 | Chroma |
| PDF 解析 | PyMuPDF |
| 演示界面 | Streamlit |

## 项目结构

```text
smart-reading/
├── app.py                 # 网页演示入口
├── run.py                 # 命令行入口与 PDFQA 类
├── indexing/              # 加载、切分、哈希、向量库
├── querying/              # 改写、召回、重排、生成
├── presentation.py         # 引用展示辅助函数
├── data/files/             # 示例 PDF
└── test/                   # 基础测试
```

## 质量检查

```bash
pip install -r requirements-dev.txt
pytest test/test_presentation.py
python -m compileall .
```

每次 push 或 pull request 也会通过 GitHub Actions 运行上述基础检查。

## 已知限制

- 当前主要针对可提取文本的 PDF；扫描件、复杂表格和图片内容未做专门 OCR 优化。
- 首次建立索引与重排都会调用 DashScope API，会带来等待时间和费用。
- 回答质量取决于 PDF 文本质量与召回结果；引用能帮助核对，但不应代替阅读原文。
- 当前示例以单份文档为主，跨文档管理仍是后续可以继续完善的方向。

## 下一步

- 加入可公开的评测问题集，比较“仅召回”和“召回 + 重排 + 查询改写”的实际表现。
- 增加演示 GIF，直观展示上传、提问、追问和引用查看的完整过程。
- 研究对扫描 PDF、表格与图片内容的支持方式。

## 配置说明

复制 `.env.example` 为 `.env`，再填入：

```env
DASHSCOPE_API_KEY=your_key_here
```

`.env`、本地 Chroma 数据和临时文件均已被 `.gitignore` 排除，不会提交到仓库。
