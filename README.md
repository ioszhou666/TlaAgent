# TlaAgent

`TlaAgent` 是一个把自然语言题目转成 TLA+ 规格、调用 TLC 做验证、并在失败后循环修复的工程化流水线。当前主目标不是“生成一份好看的 TLA+ 文本”，而是把一条可重复运行的验证闭环跑通：

`自然语言 -> 分析计划 -> TLA+ 规格 -> TLC -> 失败归因 -> 修复 -> 最终报告`

当前代码已经固定为：
- 单候选模式：每轮只生成 1 个规格
- 最多 5 轮 repair
- 默认工作流可选 `legacy` 或 `langgraph`
- 支持开启/关闭 memory

这份 README 重点说明：
- 当前目录结构
- 整个项目的框架分层
- 每个核心模块负责什么
- 一次单题/批量运行到底怎么走
- 日志目录怎么看
- 配置项和常见运行方式


## 架构总览

从工程角度看，当前项目可以分成 5 层：

```text
输入层
  自然语言题目 / benchmark markdown
    -> data/puzzles/*.md

编排层
  单题入口 / 批量入口 / workflow 选择
    -> agent/__main__.py
    -> agent/orchestrator.py
    -> agent/langgraph_workflow.py
    -> tools/run_puzzle_batch.py

生成与修复层
  prompt 组装 / LLM 调用 / JSON 解析 / spec 清洗 / repair
    -> tools/prompt_store.py
    -> tools/llm_client.py
    -> agent/spec_writer.py
    -> agent/fixer.py
    -> agent/schemas.py

验证层
  stage-spec 构造 / TLC 运行 / 结果解析 / semantic gate
    -> tools/tlc_runner.py
    -> agent/verifier.py
    -> agent/spec_writer.py
    -> agent/langgraph_workflow.py / agent/orchestrator.py

状态与观测层
  memory / 日志 / 运行归档 / batch summary
    -> agent/memory.py
    -> tools/logger.py
    -> memory/*
    -> log/*
```

如果只看主链路，可以把项目理解成：

```text
NL 题目
  -> 计划分析
  -> 生成 TLA+
  -> 本地结构清洗
  -> 质量门
  -> TLC 分阶段验证
  -> 失败归因
  -> repair
  -> 最终报告
```

当前代码里的固定事实：
- 当前主路径是 direct TLA+，不是 PlusCal-first
- 当前默认评测逻辑是单候选，不做多候选筛选
- 每题最多 5 轮 repair
- `langgraph` 是当前主要使用的 workflow backend


## 1. 顶层目录结构

当前项目顶层结构大致如下：

```text
TlaAgent/
├── agent/                         # 核心 agent 逻辑：编排、生成、修复、验证
├── tools/                         # 工具层：LLM、TLC、日志、批量运行、prompt
├── memory/                        # 记忆系统持久化文件
├── data/
│   └── puzzles/                   # 10 道评测题的自然语言输入
├── log/                           # 所有运行日志、按天归档
├── rag/                           # 预留目录，当前不在主路径
├── ui/                            # 预留 UI/演示入口，当前不在主路径
├── README.md
├── README_AGENT_MODULE_ANALYSIS.md
├── README_PIPELINE_STAGE_DESIGN.md
├── requirements.txt
├── .env
└── .env.example
```


## 2. 关键目录说明

### 2.1 `agent/`

这是主逻辑目录。

核心文件：

- `agent/__main__.py`
  - 命令入口
  - `python -m agent ...` 最终走到这里，再进入 `orchestrator.main()`

- `agent/orchestrator.py`
  - 传统主编排器
  - 负责：
    - 解析 CLI 参数
    - 组装 LLM/TLC/logger/memory
    - 控制每一轮生成、验证、repair
    - 输出 `final_report.json`
  - 也是绝大多数运行策略、开关、默认值的汇总处

- `agent/langgraph_workflow.py`
  - `langgraph` 后端工作流
  - 当前批测主用这个后端
  - 包含更明确的阶段化执行：
    - `analysis_plan`
    - `generation`
    - `precheck`
    - `tlc_verification`
    - `failure_analysis`
  - 也负责 best-attempt 保留、repair 策略选择、阶段验证

- `agent/spec_writer.py`
  - 规格生成与修复的核心模块
  - 当前工程里最复杂、最关键的文件
  - 负责：
    - 生成初始 spec prompt
    - 生成 repair prompt
    - 解析 LLM JSON 输出
    - 规格清洗和归一化
    - archetype 推断和 archetype 级修复
    - semantic check 后处理
    - stage-spec 验证前重写

- `agent/verifier.py`
  - TLC 输出解析
  - 负责抽取：
    - `error_type`
    - counterexample trace
    - violated check
    - delta analysis

- `agent/fixer.py`
  - repair 入口包装
  - 实际调用 `spec_writer.generate_repair_spec(...)`

- `agent/memory.py`
  - memory 管理器
  - 包含：
    - short-term memory
    - episodic memory
    - semantic memory
    - long-term memory
  - 当前是否使用 memory，取决于 CLI / env

- `agent/schemas.py`
  - LLM 输出 JSON 的最小必需字段约束
  - 当前要求：
    - `structured_requirements`
    - `assumptions`
    - `module_name`
    - `constants`
    - `invariants`
    - `properties`
    - `tla_spec`

- `agent/planner.py`
  - 一个轻量 planning stub
  - 不在主复杂逻辑路径里承担核心决策


### 2.2 `tools/`

工具层，负责外部依赖和辅助能力。

核心文件：

- `tools/run_puzzle_batch.py`
  - 批量运行入口
  - 负责：
    - 顺序跑所有题
    - 每题一个独立子进程
    - 施加 `case-timeout`
    - 汇总 batch 结果
    - 生成 `batch_*_summary.json`

- `tools/llm_client.py`
  - OpenAI-compatible Chat Completions 客户端
  - 支持：
    - api/mock 模式
    - timeout
    - fallback models
    - retry/backoff

- `tools/prompt_store.py`
  - 所有系统/用户 prompt 模板集中管理
  - 当前主要模板：
    - `analysis:v1`
    - `main:v1`
    - `main:compat_20260324`
    - `repair:v1`
    - `repair:compat_20260324`
    - `semantic_check:v1`
    - `semantic_check:compat_20260324`

- `tools/tlc_runner.py`
  - TLC 命令选择与调用
  - 支持：
    - `tlc`/`tlc2` 命令
    - `java -cp tla2tools.jar tlc2.TLC`

- `tools/logger.py`
  - 单题运行日志写入器
  - 负责写：
    - `00_meta.json`
    - `01_llm_prompt.json`
    - `02_llm_reply.json`
    - `03_spec.tla`
    - `04_tlc_output.txt`
    - `05_tlc_summary.json`
    - `06_trace/`
    - 各 round 子目录

- `tools/file_io.py`
  - 基础文件读写封装

- `tools/utils.py`
  - 各种通用字符串/时间/解析辅助函数

- `tools/tla2tools.jar`
  - TLC/TLA 工具 jar


### 2.3 `memory/`

当前 memory 持久化目录。

文件：

- `memory/episodic_memory.jsonl`
  - 记录按题目聚合的历史 episode
  - 当前会按 `project` 过滤并回灌 prompt

- `memory/semantic_memory.json`
  - 记录常见 issue id 与修复经验

- `memory/long_term_memory.json`
  - 记录整体统计

注意：
- 开启 memory 时，重复跑同一 benchmark 会有“同题历史回灌”
- 做干净评测时建议使用 `--no-memory`


### 2.4 `data/puzzles/`

这里就是当前 benchmark 输入集。

当前包含 10 题：

- `CabbageGoatWolf.md`
- `CarTalkPuzzle.md`
- `CatInABox.md`
- `CoffeeCan.md`
- `DieHard.md`
- `DiningPhilosophers.md`
- `GameOfLife.md`
- `Prisoners.md`
- `RiverCrossingFlashlight.md`
- `TowerOfHanoi.md`


### 2.5 `log/`

所有运行结果都在这里。

结构：

```text
log/
└── YYYYMMDD/
    ├── success/
    │   └── HHMMSS_<project>/
    ├── failure/
    │   └── HHMMSS_<project>/
    ├── HHMMSS_<project>/                 # 活动中的未归档运行
    ├── batch_HHMMSS_summary.json
    └── batch_HHMMSS_push_payload.json
```


## 3. 当前运行处理方式

### 3.1 单题运行总流程

当前单题处理逻辑是：

```text
自然语言题目
  -> 分析计划 (analysis_plan)
  -> 生成 1 个 TLA+ 候选
  -> 本地清洗 / parser 预检查
  -> precheck / quality gate
  -> TLC 分阶段验证
       - safety
       - deadlock
       - reachability / property
  -> 失败归因
       - error_type
       - trace
       - delta_analysis
       - semantic_check
  -> repair plan
  -> 基于最佳历史规格进入下一轮 repair
  -> 最多 5 轮
  -> 生成 final_report.json
```

更具体一点，单题执行时的控制关系是：

```text
python -m agent
  -> agent/__main__.py
  -> agent/orchestrator.main()
      -> 读取 CLI / .env
      -> 初始化 logger / llm / memory / tlc config
      -> 选择 legacy 或 langgraph
          -> legacy: orchestrator 内部循环
          -> langgraph: run_langgraph_workflow(...)
              -> analysis_plan
              -> generation
              -> precheck
              -> tlc_verification
              -> failure_analysis
              -> 下一轮 repair 或结束
```


### 3.2 当前是“单候选 + repair 循环”

这点很重要。当前代码已经不是多候选筛选模式，而是：

- 每轮只生成 `1` 个规格
- 失败后就修这个规格
- 最多 `5` 轮

在代码里：

- `agent/orchestrator.py`
  - `generation_candidates = 1`
  - `multi_agent = False`
  - `critic_max_candidates = 1`
  - `spec_agent_parallelism = 1`

- `agent/langgraph_workflow.py`
  - 同样把 candidate total 固定到单候选路径

这意味着：
- 当前更像“单轨迭代修复器”
- 不是“多候选生成 + critic 选优”


### 3.3 `legacy` 与 `langgraph`

当前有两个后端：

- `legacy`
  - 传统 orchestrator 路径

- `langgraph`
  - 状态图风格的阶段化执行
  - 当前批测主要使用这个

`langgraph` 的核心阶段：

- `analysis_plan`
- `generation`
- `precheck`
- `tlc_verification`
- `failure_analysis`

推荐把它理解成：
- 逻辑更显式
- 阶段日志更清晰
- 更方便定位某一轮到底是在 parser、quality gate 还是 TLC 真错误上失败


### 3.4 stage 验证怎么做

当前不是把一份 spec 一次性全扔给 TLC。

而是分阶段验证：

- `stage_safety`
  - 先跑 invariant / type / safety

- `stage_deadlock`
  - 再单独看 deadlock

- `reachability` / `property`
  - 最后看目标可达性或时序性质

好处：
- 更容易区分：
  - parser/type 错误
  - quality gate 问题
  - TLC 执行错误
  - deadlock
  - invariant violation
  - reachability failure


### 3.5 repair 怎么工作

repair 不是“从头再写一份 spec”，而是：

- 读上一轮或最佳历史规格
- 结合：
  - TLC 报错
  - trace
  - delta analysis
  - semantic check
  - quality issues
  - memory context
  - iteration_log 摘要
- 构造 repair prompt
- 只修失败的 action / helper / goal / structure

当前为了稳定性，还做了两件事：

- 保留 best-attempt
  - 后续 repair 优先基于“历史最好规格”
  - 避免上一轮把好 spec 修坏后一路退化

- 使用 iteration history digest
  - repair prompt 会带最近几轮的失败摘要
  - 而不是只看“上一轮错误”


### 3.6 批量运行怎么驱动单题

`tools/run_puzzle_batch.py` 并不直接做规格生成，它只是一个外层驱动器。

它的职责是：

- 枚举 `data/puzzles/*.md`
- 每题启动一个独立子进程：
  - `python -m agent --nl ...`
- 给每题施加 `case-timeout`
- 读取该题最终 `final_report.json`
- 汇总成：
  - `batch_<HHMMSS>_summary.json`
  - `batch_<HHMMSS>_push_payload.json`

所以批量运行的本质是：

```text
tools/run_puzzle_batch.py
  -> 顺序读取 puzzle markdown
  -> 每题独立起一个 agent 子进程
  -> 等这题彻底结束
  -> 读 run_dir/final_report.json
  -> 进入下一题
```

这也是为什么 batch 结果稳定性很依赖单题逻辑，而不是 batch 脚本本身。


## 4. archetype（题型模板）机制

当前 agent 不是完全自由生成，它已经引入了 family-level archetype。

在 `agent/spec_writer.py` 中，会先推断结构模板，例如：

- `bounded_measurement_system`
  - 容器测量类
  - 如 `DieHard`

- `parity_removal_system`
  - 奇偶/计数移除类
  - 如 `CoffeeCan`

- `transport_capacity_system`
  - 运输/过河/桥梁类
  - 如 `CabbageGoatWolf`、`RiverCrossingFlashlight`

- `finite_combinatorial_search`
  - 有限搜索/组合选择类
  - 如 `CarTalkPuzzle`

- `stack_transfer_system`
  - 栈/杆/盘子转移类
  - 如 `TowerOfHanoi`

- `bounded_adversarial_search`
  - 有界搜索/策略追踪类
  - 如 `CatInABox`

这意味着当前系统的泛化方式不是“完全无先验”，而是：
- 通用主流程
- 加题型模板约束


## 5. 目录与文件在一次 run 里怎么协作

### 5.1 单题 run 目录

单题成功或失败后，目录大概这样：

```text
log/20260331/success/161938_cabbagegoatwolf/
├── 00_meta.json
├── 01_llm_prompt.json
├── 02_llm_reply.json
├── 02b_properties.json
├── 02c_requirement_risks.json
├── 03_spec.tla
├── 04_tlc_output.txt
├── 05_tlc_summary.json
├── 06_trace/
├── round_1/
├── round_2/
├── ...
└── final_report.json
```


### 5.2 核心文件含义

- `00_meta.json`
  - 本次运行元信息
  - 包括 model、workflow、round 配置等

- `01_llm_prompt.json`
  - 每轮发给 LLM 的 prompt

- `02_llm_reply.json`
  - LLM 原始返回

- `03_spec.tla`
  - 最终用于验证或最终选中的 spec

- `04_tlc_output.txt`
  - TLC 原始输出

- `05_tlc_summary.json`
  - TLC 解析结果摘要

- `06_trace/`
  - counterexample / 摘要

- `round_k/`
  - 第 `k` 轮的全部中间产物
  - 包括：
    - spec
    - cfg
    - candidate_selection
    - stdout/stderr
    - 分阶段 stage 目录

- `final_report.json`
  - 单题最终结论
  - 最重要的文件


### 5.3 `final_report.json` 重点看什么

最常看的字段：

- `verification_summary.success`
- `verification_summary.error_type`
- `verification_summary.rounds`
- `workflow`
- `iteration_log`
- `semantic_alignment`
- `last_repair_plan`

这几个字段基本足够判断：
- 最终过没过
- 卡在哪一层
- repair 是否在退化


## 6. 批量运行方式

### 6.1 全量 10 题

```bash
python tools/run_puzzle_batch.py \
  --outdir log \
  --max-rounds 5 \
  --case-timeout 1200 \
  --llm-timeout 120 \
  --tla2tools-jar tools/tla2tools.jar \
  --workflow-engine langgraph
```


### 6.2 不带 memory 的干净评测

```bash
python tools/run_puzzle_batch.py \
  --outdir log \
  --max-rounds 5 \
  --case-timeout 1200 \
  --llm-timeout 120 \
  --tla2tools-jar tools/tla2tools.jar \
  --workflow-engine langgraph \
  --no-memory
```


### 6.3 只跑指定题目

```bash
python tools/run_puzzle_batch.py \
  --outdir log \
  --max-rounds 5 \
  --case-timeout 1200 \
  --llm-timeout 120 \
  --tla2tools-jar tools/tla2tools.jar \
  --workflow-engine langgraph \
  --only CoffeeCan DieHard CabbageGoatWolf
```


### 6.4 跳过历史已成功题

```bash
python tools/run_puzzle_batch.py \
  --outdir log \
  --max-rounds 5 \
  --tla2tools-jar tools/tla2tools.jar \
  --workflow-engine langgraph \
  --skip-existing-success
```

注意：
- 这种模式不适合做严格 fresh benchmark
- 它适合把算力集中在未解题上


## 6.5 推荐运行矩阵

当前项目常用的几种运行方式可以这样理解：

- 开发调试单题
  - 目的：定位某个 archetype / 某轮 repair 问题
  - 推荐：

```bash
python -m agent \
  --nl "..." \
  --workflow-engine langgraph \
  --max-rounds 5 \
  --llm-timeout 120 \
  --no-memory \
  --tla2tools-jar tools/tla2tools.jar
```

- 小子集回归
  - 目的：验证某次修复是否真的改善某一类题
  - 推荐：

```bash
python tools/run_puzzle_batch.py \
  --outdir log \
  --max-rounds 5 \
  --case-timeout 1200 \
  --llm-timeout 120 \
  --tla2tools-jar tools/tla2tools.jar \
  --workflow-engine langgraph \
  --no-memory \
  --only CoffeeCan DieHard CabbageGoatWolf
```

- 全量 benchmark
  - 目的：刷新当前版本的整体基线
  - 推荐：

```bash
python tools/run_puzzle_batch.py \
  --outdir log \
  --max-rounds 5 \
  --case-timeout 1200 \
  --llm-timeout 120 \
  --tla2tools-jar tools/tla2tools.jar \
  --workflow-engine langgraph \
  --no-memory
```

- 工程增量跑
  - 目的：只继续攻未解题
  - 推荐：

```bash
python tools/run_puzzle_batch.py \
  --outdir log \
  --max-rounds 5 \
  --case-timeout 1200 \
  --llm-timeout 120 \
  --tla2tools-jar tools/tla2tools.jar \
  --workflow-engine langgraph \
  --skip-existing-success
```


## 7. 单题运行方式

### 7.1 最简单运行

```bash
python -m agent --nl "Mutual exclusion with two processes"
```


### 7.2 指定 TLC jar

```bash
python -m agent \
  --nl "..." \
  --tla2tools-jar tools/tla2tools.jar
```


### 7.3 指定 workflow、memory、timeout

```bash
python -m agent \
  --nl "..." \
  --workflow-engine langgraph \
  --max-rounds 5 \
  --llm-timeout 120 \
  --no-memory \
  --tla2tools-jar tools/tla2tools.jar
```


### 7.4 当前最推荐的运行参数

如果目标是“先保证稳定性”，当前建议：

- `temperature = 0`
- `llm-timeout = 120`
- `max-rounds = 5`
- `workflow-engine = langgraph`
- 评测时优先 `--no-memory`

对应到命令上就是：

```bash
python tools/run_puzzle_batch.py \
  --outdir log \
  --max-rounds 5 \
  --case-timeout 1200 \
  --llm-timeout 120 \
  --tla2tools-jar tools/tla2tools.jar \
  --workflow-engine langgraph \
  --no-memory
```


## 8. 配置方式

### 8.1 `.env`

推荐参考 `.env.example`。

关键变量：

- `TLA_AGENT_LLM_MODE`
- `TLA_AGENT_BASE_URL`
- `TLA_AGENT_API_KEY`
- `TLA_AGENT_MODEL`
- `TLA_AGENT_MODEL_INITIAL`
- `TLA_AGENT_MODEL_REPAIR`
- `TLA_AGENT_TEMPERATURE`
- `TLA_AGENT_MAX_TOKENS`
- `TLA_AGENT_TIMEOUT`
- `TLA_AGENT_PROMPT_MAX_CHARS`
- `TLA_AGENT_WORKFLOW_ENGINE`

当前稳定性优先的典型建议是：

- `TLA_AGENT_TEMPERATURE=0`
- `TLA_AGENT_PROMPT_MAX_CHARS=16000`
- `llm-timeout` 不要太低


### 8.2 CLI 覆盖优先

批量和单题都支持 CLI 覆盖 `.env`。

常用：

- `--llm-mode`
- `--llm-base-url`
- `--llm-api-key`
- `--llm-model`
- `--llm-model-initial`
- `--llm-model-repair`
- `--llm-temperature`
- `--llm-max-tokens`
- `--llm-timeout`
- `--workflow-engine`
- `--no-memory`


## 9. 当前运行上的重要事实

### 9.1 当前主流程是 TLA+ direct generation

当前不是 PlusCal-first 路径。
主链路是：

`自然语言 -> TLA+ -> TLC -> repair`


### 9.2 当前不是纯零样本评测系统

如果 memory 开启：

- 同一个 `project` 的历史 episode 会被回灌到 prompt
- 所以重复 benchmark 结果不是纯零样本

如果要做更干净的评测：

- 用 `--no-memory`
- 用新的 `outdir`


### 9.3 当前并不是单题硬编码系统

代码里没有发现按 10 道题名字写死的分支逻辑。  
但系统确实有 archetype 先验，因此它是：

- family-general
- 不是完全 task-agnostic


## 10. 如何分析一个失败 run

推荐顺序：

1. 看 `final_report.json`
   - 先判断最终 `error_type`

2. 看 `round_k/candidate_selection.json`
   - 判断是 parser 卡死，还是有 parse-clean 候选但后续失败

3. 看 `round_k/stage_*`
   - 看是 safety、deadlock 还是 reachability 出问题

4. 看 `04_tlc_output.txt`
   - 抓真实 TLC 报错

5. 看 `iteration_log`
   - 判断 repair 是否“越修越坏”


## 11. 当前已知的主要失败类型

当前系统常见失败层级：

- `Parse/Type Error`
  - 生成结构不合法
  - 常见于：
    - set comprehension
    - quantified helper
    - broken IF/THEN/ELSE
    - malformed action assignment

- `Quality Gate Failure`
  - 本地结构门、可达性门、有限状态门提前拦截

- `TLC Error`
  - TLC 能启动但执行期发现规格有更深的语义/类型问题

- `Invariant Violation`
  - 真正的模型错误

- `Deadlock`
  - enabledness 不对

- `Reachability Failure`
  - 目标定义对，但系统到不了

- `Semantic Mismatch`
  - TLC 过了，但与题意不一致


## 12. 当前建议的工作方式

如果目标是继续提通过率，推荐顺序：

1. 优先跑小子集，不要每次直接全量 10 题
2. 先看 archetype，而不是盯单题名
3. 先保证：
   - `temperature=0`
   - prompt 不过长
   - timeout 足够
4. 评测时明确区分：
   - with memory
   - no memory


## 13. 相关文档

- `README_AGENT_MODULE_ANALYSIS.md`
  - 更偏模块级分析

- `README_PIPELINE_STAGE_DESIGN.md`
  - 更偏阶段化设计说明


## 14. 最小依赖

- Python 3.9+
- Java（用于 `tla2tools.jar`）
- 一个 OpenAI-compatible LLM API
- `langgraph`（如果使用 `langgraph` 工作流）

安装：

```bash
pip install -r requirements.txt
```


## 15. 一句话总结

这个项目当前是一个：

- 单候选
- 最多 5 轮 repair
- 带题型 archetype
- 可开关 memory
- 以 TLC 为核心验证器

的自然语言到 TLA+ 规格生成与修复系统。

如果你要看当前代码如何跑，请优先看：
- `agent/orchestrator.py`
- `agent/langgraph_workflow.py`
- `agent/spec_writer.py`
- `tools/run_puzzle_batch.py`
