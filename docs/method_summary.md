# 面向 Coding Agent 的任务感知动态工具选择：项目方法汇总

> 本文面向项目汇报与 PPT 制作，聚焦“为什么做、怎么设计、如何实现”。不讨论仓库中实验结果数值。

## 1. 选题背景

Coding Agent 是能够理解编程任务、调用工具并修改代码工作区的大模型代理。典型工具包括读取文件、搜索代码、编辑文件、运行测试和执行版本控制命令等。传统实现会把工具库中的**全部工具 schema**（工具名称、用途说明和参数的 JSON Schema）随每轮请求发送给模型。

这种做法有两个直接问题：

1. **上下文与 Token 成本高。** 工具 schema 会占用输入上下文；工具越多，重复发送的描述越长。
2. **无关工具干扰决策。** 模型需要在更大的候选集合中判断是否调用某个工具，增加选择负担，也可能产生不必要的调用。

本项目研究的问题是：**能否在每个编程任务开始前，根据任务语义和复杂度，只向模型暴露当前真正需要的工具子集，同时保持任务完成能力？**

这里的“工具选择”发生在任务执行循环开始前；被选中的工具集合在本次任务运行期间保持不变。项目不改变模型本身，而是改变发送给模型的工具候选集合。

## 2. 研究目标与核心思路

项目把工具选择拆成两个阶段：

1. **任务结构化：** 将自然语言任务转为统一的 `TaskInfo`，提取任务类型、语言、检索关键词、禁止约束和复杂度。
2. **候选工具筛选：** 用 TF-IDF 检索器计算任务与工具的相关性，再用固定或自适应的 Top-K 规则确定最终工具数。

为分析工具选择策略本身，仓库还提供两类离线对照：

- 检索消融：用 `expected_tools.json` 中的人工标注评价候选集合质量，不调用模型。
- Oracle 消融：直接提供人工标注的正确工具集合，观察理想候选集下的上限。

这些模块用于定位问题来源；本文的方法主线仍是“任务分析 → 检索 → Top-K 选择 → Agent 执行”。

## 3. 系统总体架构

```text
任务描述 / benchmark 任务
          │
          ▼
 TaskAnalyzer：自然语言 → TaskInfo
          │
          ▼
 TFIDFRetriever：工具相关性排序
          │
          ▼
 AdaptiveSelector：Fixed / Adaptive Top-K
          │
          ▼
 ToolRegistry：生成选中工具 schema
          │
          ▼
 AgentController：多轮对话、工具调用、结果回填
          │
          ▼
 工作区副本：代码改动与测试验证
```

模块边界如下：`agent/` 负责任务分析和执行编排；`retrieval/` 负责检索与选择；`tools/` 负责工具元数据、schema 和安全执行；`experiments/` 负责工作区隔离、对照运行和指标记录；`benchmark/` 提供任务、初始代码和工具标注；`config.py` 统一管理路径、参数和环境变量。

## 4. 统一术语与数据结构

### 4.1 TaskInfo：结构化任务信息

`TaskInfo` 是任务分析阶段的统一数据结构，包含：

| 字段 | 含义 |
|---|---|
| `task_id` | 任务唯一标识 |
| `description` | 发给大模型的完整任务描述 |
| `task_type` | 任务类型：`bug_fix`、`feature_add`、`refactor`、`test_write` 或 `doc` |
| `language` | 主要编程语言，无法判断时为 `unknown` |
| `retrieval_query` | 面向检索器的正向关键词；只保留动作和对象，不写工具名或否定词 |
| `negative_constraints` | 明确禁止的操作，例如“不修改其他模块” |
| `complexity` | 任务复杂度：`simple`、`medium` 或 `complex` |

`description` 用于模型理解任务，`retrieval_query` 专门用于工具检索。这样可以避免把“不要运行测试”等否定约束误当成检索目标。查询构造器会按标点拆分描述，过滤否定句；若分析结果缺少查询，则由分析阶段补齐，检索器不会自行回退到未经处理的描述。

### 4.2 ToolDefinition：工具元数据

每个工具由 `ToolDefinition` 描述：

- `name`：全局唯一工具名；
- `description`：面向模型的功能说明，会进入工具 schema，因此有 Token 成本；
- `category`：工具类别，如 `file`、`code_search`、`test`、`git`、`shell`；
- `parameters`：参数的 JSON Schema；
- `function_name`：实际 Python 实现函数名；
- `search_hints`：面向检索器的场景词和同义词，不进入 schema，不增加模型上下文成本。

`description` 与 `search_hints` 的职责分离是关键设计：前者服务模型调用，后者服务本地相关性检索。

### 4.3 Expected Tools

`expected_tools.json` 是人工标注的工具需求参考，分为 `required_tools`（完成任务必须具备）和 `optional_tools`（可能有帮助但非必须）。它用于计算工具集合的 Recall、Precision 和必需工具覆盖率，不参与任务成功判定；任务成功以工作区客观状态和测试结果为准。

## 5. 任务分析方法

`TaskAnalyzer` 使用 LLM 输出受约束的 JSON，并对字段进行校验。分析提示要求模型：

1. 判断任务类型和主要语言；
2. 提取正向检索关键词，并补齐隐含动作，例如“修复代码”通常还需要读取文件和运行测试；
3. 把禁止操作单独放入 `negative_constraints`；
4. 将任务归为简单、中等或复杂。

解析后，程序会检查复杂度枚举、字段类型和查询非空性，并清洗可能混入的否定词。benchmark 任务可预先写入这些字段；正式对照实验会冻结同一份 `TaskInfo`，保证三种模式使用完全相同的任务语义。

## 6. TF-IDF 工具检索

### 6.1 工具文档构造

检索器为每个工具构造一段本地文档：

```text
工具名 + 工具类别 + search_hints
```

旧版工具若没有 `search_hints`，才回退使用 `description`。工具文档只在索引建立时处理一次。

### 6.2 中英文混合分词

项目没有依赖额外中文分词词典，而是使用轻量规则：英文单词、标识符和数字按词切分；下划线标识符同时保留整体和组成部分；连续中文文本生成相邻双字片段；英文统一 `casefold`，实现大小写不敏感。

### 6.3 相关性计算

TF-IDF（Term Frequency–Inverse Document Frequency）用词频和逆文档频率衡量词项的重要性。任务查询和工具文档被转换为向量后，用余弦相似度计算相关性：

\[
\text{sim}(q,d)=\frac{q\cdot d}{\|q\|\|d\|}
\]

工具按相似度降序排列；分数相同则保持注册顺序。项目还对工具文档长度使用 `log1p` 压缩后的长度因子进行补偿，降低“提示词更多就天然得高分”的偏差。

## 7. 两种 Top-K 选择策略

### 7.1 Fixed Top-K

先取得完整检索排名，再固定选择前 `K` 个工具。默认 `K=5`，由 `RETRIEVAL_TOP_K` 配置。它简单、稳定，适合作为“固定筛选”的对照。

### 7.2 Adaptive Top-K

根据 `TaskInfo.complexity` 动态确定工具数：

| 复杂度 | 初始 K |
|---|---:|
| `simple` | 3 |
| `medium` | 5 |
| `complex` | 7 |

最终 K 还会被 `ADAPTIVE_MIN_K=3` 与 `ADAPTIVE_MAX_K=8` 约束。直觉是：简单修复不需要和复杂重构相同规模的候选集；复杂任务则保留更多能力。若检索结果不足，实际返回工具数自然小于目标 K。

## 8. Agent 执行流程

`AgentController` 对三种实验模式统一执行以下流程：

1. 将输入转换为 `TaskInfo`，必要时补齐检索查询；
2. 按模式得到工具名列表：`baseline` 使用全部工具，`fixed_topk` 使用 Fixed Top-K，`adaptive_topk` 使用 Adaptive Top-K；
3. 通过 `ToolRegistry.get_schemas` 只生成选中工具的 schema；
4. 发送系统消息、任务描述和工具 schema；
5. 最多执行 `max_steps` 轮：模型无工具调用时结束；有工具调用时，逐个执行并将 `tool` 消息按 `tool_call_id` 回填，再进入下一轮；
6. 记录工具调用次数、Token 使用、终止原因和逐步轨迹。

终止原因包括 `completed`（模型给出最终回答）、`max_steps`（达到轮数上限）和 `error`（运行异常）。工具实现层通过工作区路径围栏、命令白名单和输出截断限制执行边界；是否允许 `run_command` 由 `AGENT_ALLOW_SHELL` 控制，默认关闭。

## 9. 实验装置与评价口径（不含结果）

每个“任务 × 模式 × 重复次数”都从 `benchmark/workspaces/<task_id>` 复制出独立工作副本，避免前一次运行的改动污染后续运行。Agent 只操作副本，运行结束后由评价模块检查：

- 流程是否报错；
- 对要求修改的任务，工作区是否确有改动；对只读任务，是否保持不变；
- 测试是否实际发现并全部通过。

工具集合质量另行计算：

- **Recall** = 选中的必需工具数 / 必需工具总数；
- **Precision** = 选中工具中属于必需或可选集合的比例；
- **full coverage** = 是否覆盖全部必需工具；
- **required mean rank** = 必需工具在完整检索排名中的平均名次。

执行代价记录输入、输出和总 Token、执行耗时及工具调用次数。任务成功判定不使用 Expected Tools，避免把“人类标注的做法”误当成“任务是否完成”。

## 10. 配置与复现入口

主要配置项包括：`LLM_MODEL`、`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_TEMPERATURE`、`LLM_MAX_TOKENS`、`AGENT_MAX_STEPS`、`AGENT_ALLOW_SHELL`、`RETRIEVAL_TOP_K`、`ADAPTIVE_MIN_K` 和 `ADAPTIVE_MAX_K`。敏感 API Key 只从环境变量读取，不提交到仓库。

常用入口：

```bash
python -m unittest discover -s tests -v
python -m experiments.runner
python -m experiments.retrieval_ablation
python -m experiments.ablation
```

其中 `runner` 运行三种主模式并将逐次结果与汇总写入 CSV；`retrieval_ablation` 只评价检索和选择，不调用 LLM；`ablation` 运行 Oracle 工具集消融。本文不展开这些入口产生的实验结果。

## 11. 汇报时可采用的叙事主线

1. 工具库扩大后，全部暴露带来上下文成本和决策噪声；
2. 先把任务变成结构化语义，再用轻量本地检索建立工具相关性排序；
3. 用固定 K 与按复杂度变化的 K 控制候选集规模；
4. 只把选中工具 schema 交给同一个 Agent 执行循环；
5. 用工作区隔离、测试和工具集合指标分别评价“任务有没有完成”“候选工具选得准不准”“代价有多大”。

这条主线可以直接拆成 PPT 的“背景—问题—方法—系统—评价设计”五个部分。
