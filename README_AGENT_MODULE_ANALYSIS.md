# TLA+ Agent 模块级分析与提示词说明

## 1. 项目定位

这个项目是一个 **NL -> TLA+ -> TLC -> 自动修复** 的闭环 Agent。

- 输入：自然语言需求（`--nl`）
- 输出：可运行的 TLA+ 规范、TLC 校验结果、失败诊断、迭代修复日志
- 目标：在最多 `max-rounds`（默认 5）轮内得到可验证规范，失败时输出可追踪的诊断信息

---

## 2. 端到端执行流程

1. `agent/__main__.py` 进入 `orchestrator.main()`
2. `orchestrator` 解析 CLI / `.env`，创建日志目录与运行元信息
3. Round 1 用 `spec_writer.generate_initial_spec()` 调 LLM 生成初版
4. `spec_writer.parse_llm_output()` 做 JSON/TLA 提取与大量语法归一化
5. `spec_writer.build_cfg()` 生成 TLC cfg
6. `tools/tlc_runner.run_tlc()` 执行 TLC
7. `agent/verifier.parse_tlc_output()` 解析错误类型、trace、状态统计
8. `orchestrator` 做质量门禁、失败归因、修复策略选择
9. 失败则进入下一轮：`agent/fixer.fix_spec()` -> `spec_writer.generate_repair_spec()`
10. 结束后写出 `final_report.json` 与全套中间产物

---

## 3. 模块总览（按文件）

| 模块 | 作用 | 是否直接调用 LLM | 提示词来源 |
|---|---|---|---|
| `agent/__main__.py` | 启动入口 | 否 | 无 |
| `agent/orchestrator.py` | 主流程编排、迭代修复、质量门禁、结果汇总 | 间接 | 通过 `spec_writer` |
| `agent/planner.py` | 生成简要 plan 元数据 | 否 | 无 |
| `agent/spec_writer.py` | 生成/修复 prompt 组装、调用 LLM、解析与规范化 TLA、构建 cfg | 是 | `tools/prompt_store.py` + 动态 user prompt |
| `agent/fixer.py` | 修复接口薄封装 | 间接 | 通过 `spec_writer` |
| `agent/verifier.py` | TLC 输出解析、错误分类、trace/统计提取 | 否 | 无 |
| `agent/schemas.py` | LLM 输出字段校验（轻量） | 否 | 无 |
| `tools/prompt_store.py` | 系统提示词仓库（main/repair） | 否 | 提示词定义源头 |
| `tools/llm_client.py` | Chat Completions API 调用、重试、空回复恢复、mock fallback | 是 | 接收外部传入 prompt |
| `tools/tlc_runner.py` | TLC 命令选择、执行、超时处理 | 否 | 无 |
| `tools/logger.py` | 运行日志与工件持久化 | 否 | 无 |
| `tools/file_io.py` | 文件读写、dotenv 加载 | 否 | 无 |
| `tools/utils.py` | 时间戳与 slug 工具函数 | 否 | 无 |

---

## 4. 每个模块的详细分析（作用 + 提示词）

## `agent/__main__.py`

**作用**
- CLI 入口，调用 `orchestrator.main()`。

**关键点**
- 不做业务逻辑，仅负责启动。

**提示词**
- 无。

---

## `agent/orchestrator.py`

**作用**
- 项目主控模块，负责整个迭代验证生命周期。

**核心职责**
- 解析参数：模型、超时、轮数、语义模式（`universal/reachability`）等
- 配置 LLM（支持初始模型与修复模型分离）
- 组织 round 循环（最多 `max-rounds`）
- 构建 property catalog / requirement risks
- 运行 TLC 与 reachability 附加检查
- 质量门禁（语义质量问题可直接 precheck 拦截）
- 错误归因与修复策略选择（standard / progress_rewrite / semantic_rewrite 等）
- 汇总输出 `final_report.json` 与日志工件

**与其他模块关系**
- 调 `planner.plan()` 生成 meta 计划
- 调 `spec_writer.generate_initial_spec()/build_cfg()/resolve_checks()` 等
- 调 `fixer.fix_spec()` 执行修复回合
- 调 `tlc_runner.run_tlc()` 执行模型检查
- 调 `verifier.parse_tlc_output()` 解析 TLC 输出

**提示词**
- 不直接维护 prompt 文本，但决定是否触发：
  - 初始生成 prompt
  - 修复 prompt
  - liveness 强制语义（universal / reachability）

---

## `agent/planner.py`

**作用**
- 根据 NL 生成一个简短计划摘要写入 meta（非 LLM，静态模板）。

**提示词**
- 无。

---

## `agent/spec_writer.py`

**作用**
- Agent 的“模型文本中枢”：Prompt 构建、LLM 调用入口、LLM 输出解析、TLA 规范化、cfg 构建都在这里。

**核心职责**
1. **初始生成**
   - `generate_initial_spec()`
   - 组装初始 user prompt，调用 `MAIN_SYSTEM_PROMPT`
2. **修复生成**
   - `generate_repair_spec()`
   - 组装修复 user prompt（含上轮 spec、错误、trace、诊断、策略）
3. **空回复与降级保护**
   - `_chat_with_nonempty_retry()`：非空重试
   - 空回复时回退 `llm._mock_response()` 或保留 `prev_spec`
4. **LLM 输出解析与修复**
   - `parse_llm_output()`：JSON 提取 / TLA block 提取 / stub 兜底
   - 大量 `normalize_*`：语法纠错、符号纠错、fairness 修正、operator 顺序修复等
5. **cfg 构建**
   - `build_cfg()`：自动推断 `SPEC/INIT/NEXT`、检查项、常量赋值
   - 常量角色推断（numeric/set/symbolic/function）
   - 常量去重、ASSUME 对齐、range 展开
6. **检查项治理**
   - `resolve_checks()`：对 invariants/properties 做清洗、定义存在性过滤、回退推断

**提示词（本模块直接使用）**

1. **系统提示词（初始）**
   - 变量：`MAIN_SYSTEM_PROMPT`
   - 来源：`tools/prompt_store.py` 的 `main:v1`

2. **系统提示词（修复）**
   - 变量：`REPAIR_SYSTEM_PROMPT`
   - 来源：`tools/prompt_store.py` 的 `repair:v1`

3. **初始 user prompt 模板**
   - 基础：
     - `"Natural language requirement:\n" + nl`
   - 若 liveness required 追加：
     - 要求保留 temporal property
     - 要求通过 strategy/phase/fairness 保证全行为成立
     - 禁止通过删 property“修复”

4. **修复 user prompt 模板**
   - 由 `build_repair_prompt()` 动态拼接，核心区块：
     - 原始 NL
     - structured requirements
     - previous spec
     - error_type/stdout/stderr/trace
     - diagnostics/quality issues/reachability
     - repair strategy 指令（如 progress_rewrite）
   - 会根据失败类型追加定向约束（如 phase stuck、stuttering、temporal violation）

---

## `agent/fixer.py`

**作用**
- 修复调用的薄封装，把参数转发给 `spec_writer.generate_repair_spec()`。

**提示词**
- 不持有提示词；间接使用 `spec_writer` 的 repair prompt。

---

## `agent/verifier.py`

**作用**
- TLC 输出解析器。

**核心职责**
- `detect_error_type()`：将 TLC 文本分类为 Invariant Violation / Temporal Property Violation / Parse/Type Error 等
- `extract_trace()`：提取 state 序列及变量赋值
- `extract_stats()`：提取 states generated / distinct / queue / depth 等统计
- `summarize_text()`：日志摘要截断

**提示词**
- 无。

---

## `agent/schemas.py`

**作用**
- 轻量 schema 检查，校验 LLM 输出是否包含最低字段集：
  - `structured_requirements`
  - `assumptions`
  - `module_name`
  - `constants`
  - `tla_spec`

**提示词**
- 无。

---

## `tools/prompt_store.py`

**作用**
- 提示词注册中心。
- 目前提供两套系统提示词：`main:v1`、`repair:v1`。

**提示词（原始定义源）**
- `main:v1`：要求输出 JSON + 可运行 TLA+；强调 action primed 变量完整赋值、避免 witness script、liveness/fairness 约束等。
- `repair:v1`：要求针对 TLC 错误修复，强调不要删必要 liveness、不要硬编码 step 脚本、保持安全约束强语义。

---

## `tools/llm_client.py`

**作用**
- 统一 LLM API 调用层（OpenAI Chat Completions 兼容接口）。

**核心职责**
- `LLMConfig.from_env()`：从 env/CLI 合并配置
- `chat()`：统一日志记录 + 调用模式切换（api/mock）
- `_chat_api()`：
  - URL 拼接（`/v1/chat/completions`）
  - `max_tokens` 与 `semantic_attempts` 控制
  - 当 `content` 为空时，尝试从 `reasoning_content` 恢复 JSON/TLA
  - 对 `finish_reason=length` 自动放大 token 重试
- `_post_json()`：HTTP 重试、重定向、超时处理
- `_mock_response()`：mock 模式下输出最小可运行 stub

**提示词**
- 不定义提示词内容，但负责传输 `system_prompt + user_prompt`。
- 内置一个“空最终答案”补救后缀：
  - `"IMPORTANT: The previous completion had no final answer..."`

---

## `tools/tlc_runner.py`

**作用**
- TLC 执行适配层。

**核心职责**
- 自动选择 `tlc_cmd` 或 `java -cp tla2tools.jar tlc2.TLC`
- 写 round 文件（`.tla`/`.cfg`）
- 执行 TLC，支持超时与返回码封装成 `TLCResult`

**提示词**
- 无。

---

## `tools/logger.py`

**作用**
- 运行日志与工件落盘管理。

**核心职责**
- 写入：
  - `00_meta.json`
  - `01_llm_prompt.json`
  - `02_llm_reply.json`
  - `03_spec.tla`
  - `04_tlc_output.txt`
  - `05_tlc_summary.json`
  - `06_trace/trace.json`
- 创建 run 目录（按日期+时间戳）

**提示词**
- 无（但会记录 prompt 内容）。

---

## `tools/file_io.py`

**作用**
- 文件和 JSON 工具层 + `.env` 加载。

**提示词**
- 无。

---

## `tools/utils.py`

**作用**
- 通用小工具（UTC 时间、时间戳、slugify）。

**提示词**
- 无。

---

## 5. 当前提示词体系（完整清单）

只有 `spec_writer` + `prompt_store` 参与了“提示词设计”。其余模块不定义 prompt。

### 5.1 系统提示词：`main:v1`

来源：`tools/prompt_store.py`

核心目标：
- 将 NL 转成完整 TLA+ + 结构化 JSON
- 输出仅一个 JSON 对象
- 约束 action primed 变量、避免 THEOREM/PROOF 块
- liveness 需要时引入公平性/进度策略
- 禁止硬编码固定见证脚本（除非显式要求）

**原文（当前代码）**

```text
You are a TLA+ expert. Convert the natural language requirement into a complete, runnable TLA+ spec and structured requirements. Return a single JSON object only, with no markdown or code fences. Use ASCII only.

Required JSON fields:
- structured_requirements: object with keys like summary, state_vars, actions, safety, liveness
- assumptions: array of strings
- module_name: string (must match the MODULE name inside tla_spec)
- constants: object mapping constant name to a TLC config expression string (small ranges)
- invariants: array of TLA+ definition names to check (include safety like NoEating)
- properties: array of temporal properties to check (must use <> or [] or WF_/SF_)
- tla_spec: string containing the full TLA+ module, including ---- MODULE ---- and ====

Guidelines:
- Provide Spec == ... or Init/Next so TLC can run.
- Use small constant ranges by default.
- Avoid syntax that TLC cannot parse.
- Do not output THEOREM/LEMMA/COROLLARY/PROOF blocks.
- In every action under Next, assign each primed variable exactly once or include it in UNCHANGED.
- If Next uses wrapper actions (e.g., ProgressX == Action1 \/ Action2 /\ guard), do not add UNCHANGED there.
- Only list liveness properties if they must hold for all behaviors; if the goal is reachability, omit it.
- If liveness is required, add a control/phase/strategy variable or fairness constraints to ensure the property holds for all behaviors.
- When liveness is required, include fairness on the main transition relation (Next/SafeNext) to rule out infinite stutter before goal.
- If a phase/control variable is used, non-goal states must not stutter on it: avoid fallback updates like phase' = phase except explicit terminal goal stutter.
- For eventual-goal liveness, prefer SF_ on individual actions over WF_ when cycles can keep actions only intermittently enabled.
- Do not hardcode a witness script using step-indexed actions like Action0..ActionN with forced step progression unless explicitly requested.
- Safety invariants must prohibit bad states explicitly (e.g., conjunction of negated hazards), not permissive disjunctions.
- Do not over-constrain the state space with artificial control phases that remove valid NL behaviors.
- Define helper operators before they are referenced by other operators.
- Ensure at least one progress action is enabled in non-goal states to avoid stuttering counterexamples.
- For actions named AWithB (or equivalent carry semantics), require co-location precondition A = B before moving B.
```

### 5.2 系统提示词：`repair:v1`

来源：`tools/prompt_store.py`

核心目标：
- 基于 TLC 错误与 trace 修复 spec
- 优先修 parse/type/invariant/deadlock/temporal 问题
- liveness required 时不能通过删除属性“修复”
- 不允许 witness-script 型 step 链作为默认修复

**原文（当前代码）**

```text
You are a TLA+ expert. Repair the TLA+ spec based on TLC errors and trace. Return a single JSON object only, with no markdown or code fences. Use ASCII only.

Required JSON fields:
- structured_requirements (can be same as before)
- assumptions
- module_name
- constants
- invariants (include safety checks that must hold)
- properties (include liveness if applicable, must be temporal)
- tla_spec (full module with ---- MODULE ---- and ====)

Focus on fixing parse/type errors, invariants, deadlocks, or state space blowups. If needed, simplify the model or reduce constant ranges. Do not output THEOREM/LEMMA/COROLLARY/PROOF blocks. In every action under Next, assign each primed variable exactly once or include it in UNCHANGED. For wrapper actions in Next, do not combine sub-actions with UNCHANGED constraints. If a temporal property is violated, do not remove it when liveness is required; instead add a strategy/phase variable or fairness constraints (prefer SF_ on actions when needed) to guarantee it.
When liveness is required, include fairness on Next/SafeNext so infinite stutter is not an admissible behavior.
Do not hardcode step-indexed scripted plans (e.g., Action0..ActionN with fixed step -> step+1) unless explicitly requested by the user.
When using phase/control progression, do not keep non-goal self-loops via defaults like phase' = phase; each non-goal phase must have an enabled transition that advances control.
Keep safety invariants strong and semantic: use explicit bad-state exclusion instead of weak disjunctive forms.
Avoid degenerate models with tiny state space caused by over-constraint or collapsed constants.
Define helper operators before their first use and avoid non-TLA syntax shorthands.
For carry-style actions (e.g., AWithB), include A = B precondition before moving both.
```

### 5.3 初始 user prompt 模板（`generate_initial_spec`）

```text
Natural language requirement:
<nl>

[可选] Liveness is REQUIRED. Include temporal properties and modify the spec ...
```

### 5.4 修复 user prompt 模板（`build_repair_prompt`）

主要结构：

```text
Original NL:
Structured requirements (JSON):
Previous spec:
TLC error type:
Stdout summary:
Stderr summary:
Trace (JSON or raw):
[可选] Failure diagnostics:
[可选] Quality gate issues:
[可选] Goal reachability check:
[可选] Strategy hint from witness trace:
[可选] Repair strategy: ...
```

并根据失败模式动态追加约束（例如：phase stuck、stuttering、temporal violation、reachability false）。

---

## 6. 工程性观察（当前架构优点与风险）

## 优点
- 模块边界清晰：编排、文本生成、验证、执行、日志分离
- 错误治理闭环完整：TLC -> parser -> diagnostics -> repair strategy
- 对空回复、reasoning-only 回复、语法脏数据有较强容错
- 质量门禁可避免“机械通过但语义错误”

## 风险点
- `spec_writer.py` 体量很大（3000+ 行），语义修复规则集中，维护成本高
- prompt 与后处理规则耦合较深，改一侧可能触发另一侧退化
- universal liveness 下，模型生成质量仍强依赖 LLM输出稳定性

---

## 7. 建议的后续重构方向

1. 拆分 `spec_writer.py` 为：
   - prompt_builder
   - llm_parse
   - spec_normalizers
   - cfg_builder
2. 把 `quality_gate` 从 `orchestrator.py` 独立到 `agent/quality_gate.py`
3. 对 prompt 版本化（`main:v2` / `repair:v2`）并在 meta 记录 prompt version
4. 为关键 normalize 函数补单元测试（语法回归测试集）
5. 增加“空回复/超时”统计看板（按模型、round、题目维度）

---

## 8. 快速定位建议

- 想改“生成行为”：看 `tools/prompt_store.py` + `agent/spec_writer.py`
- 想改“轮次策略/失败归因”：看 `agent/orchestrator.py`
- 想改“错误分类规则”：看 `agent/verifier.py`
- 想改“API容错/超时重试”：看 `tools/llm_client.py`
- 想改“TLC执行参数”：看 `tools/tlc_runner.py`
