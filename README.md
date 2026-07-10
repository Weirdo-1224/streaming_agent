# Streaming PatrolAgent Prototype

本项目不是真实视频理解系统，而是用于验证**流式巡检 Agent 在线状态跟踪与风险决策机制**的 JSON 原型环境。

Agent 在任意时刻只能访问当前及历史流式窗口，不能访问未来 observation。项目通过对比多个 baseline Agent，验证结构化状态记忆、主动寻证、规则验证等模块对流式决策的贡献。

## 项目简介

本项目使用 JSON observation 模拟流式视频窗口。Agent 在每一轮可以：

- 观察当前窗口（`observe_current_window`）
- 查询流程与规则（`query_procedure`、`query_rule`）
- 调用主动寻证工具（`detector`、`zoom_region`、`query_sensor`、`query_rule_detail`）
- 报警（`raise_alarm`）或继续（`continue`）

对比的 Agent 包括：

- `SummaryAgent`：只维护事件历史和文本摘要的 baseline。
- `StateSeekAgent` / `StateSeekAgent_full`：维护结构化状态记忆，结合流程规则、安全规则、对象一致性检查和主动工具选择做在线报警。
- `RuleOnlyStreamingAgent`：纯规则流水线基线，不使用风险分数、证据缓冲、主动复核、成本感知动作选择，也不调用主动寻证工具。

第一版不接入真实视频、真实视觉模型、真实 LLM、Web 后端、数据库或强化学习。

## 各阶段目标

### Stage-2

1. 增加更难的 episode 分布（正常样本、噪声样本、延迟违规、低置信度模糊样本）。
2. 新增更强的 `RuleOnlyStreamingAgent` 基线。
3. 对 `StateSeekAgent` 做消融实验，验证状态记忆、风险分数、主动复核等组件的贡献。
4. 扩展评估指标，支持按任务类型分组和失败案例分析。
5. 输出四张结果表并保存 `outputs/second_run_results.json`。

### Stage-3

核心目标从“会不会按规则判断”升级为“在不确定条件下会不会主动寻证”。

1. 环境升级：每个 stream window 可包含 `hidden_tool_results`，关键证据不再自动出现在 observation 中。
2. Episode 升级：新增主动寻证型 harder episode，覆盖局部观测不足、状态冲突、延迟证据、多实体干扰和一次性隐藏证据。
3. Agent 升级：`StateSeekAgent_full` 可基于不确定性、风险分数和工具成本启发式地选择主动寻证工具。
4. 评测升级：新增主动寻证成功率、必需工具召回率、有效工具调用率、冲突解决准确率、成本归一化分数、过早报警严重度等指标。
5. 输出升级：终端输出六张表并生成 `outputs/third_run_results.json`，最后输出 `Third-Stage Conclusion`。

### Stage-4 Dataset Hardening

扩展 benchmark：

- 24 条困难正常 episode
- 24 条反事实工具 episode（`tool_confirms_violation`、`tool_redundant`、`tool_competition`、`tool_unavailable`、`time_limited_tool`、`tool_confirms_compliance`）
- 16 条长时序多实体 episode（`long_horizon_combination`）
- 12 条 holdout episode，保存在 `data/episodes/holdout/`，常规实验不加载

Stage-4 主动寻证表额外报告 `UnnecessaryActiveToolRate`、`ToolPolicyPrecision` 和 `LegacyUsefulToolRate`，作为 JSON 原型的机制验证指标，不是真实视频性能声明。

### Stage-4.1 Tool Semantics Alignment

修正 Stage-4 的数据合同与工具评测语义，使标签、规则、工具结果、Agent 可见信息和指标表达同一因果事实：

- `decision_expectation` 与 `tool_policy` 仅对生成器、schema 校验和 Evaluator 可见，`StreamingPatrolEnv` 不暴露给 Agent。
- 工具确认的违规必须由结构化状态加规则推导，不允许工具直接返回 `finding: "violation"`。
- 三类工具确认违规：流程遗漏（`missing_preconditions` + `precondition`）、PPE 违规（`person_state` + `safety`）、错误对象（`device_state` + `object_match`）。
- 四类反事实工具场景语义明确区分：`tool_redundant`、`tool_competition`、`tool_unavailable`、`time_limited_tool`。
- 16 条长时序 episode 分为 8 条正常压力流和 8 条状态转移流；有违规区间者提供 `violation_intervals`、`earliest_valid_alarm_time`、`latest_useful_alarm_time` 和 `affected_entities`。
- 报警正确性以报警是否落在有效违规区间内为准；恢复后的迟到报警不算正确。

## 项目结构

```text
README.md
requirements.txt
run_experiment.py
data/episodes/          # 常规 episode JSON（含 Stage-2/3/4）
data/episodes/holdout/  # holdout episode（常规加载器不递归载入）
outputs/                # 运行产物目录，默认被 Git ignore
src/
  env/                  # StreamingPatrolEnv
  agents/               # SummaryAgent、StateSeekAgent、RuleOnlyStreamingAgent
  memory/               # StateMemory
  tools/                # RuleTool 等
  eval/                 # Evaluator、metrics
  utils/                # JSON loader、pretty print
tests/                  # pytest 测试
```

## 数据格式

每个 episode JSON 包含：

- `episode_id`
- `task_type`
- `procedure`
- `rules`
- `stream`
- `ground_truth`
- `tool_costs`

Stage-4 episode 额外包含：

- `stage: 4`
- `difficulty_dimensions`
- `decision_expectation`：`should_seek_evidence`、`should_alarm`、`should_defer`、`expected_outcome_after_tool`
- `tool_policy`：`recommended_tools`、`acceptable_tools`、`forbidden_redundant_tools`、可选 `required_tool_time`

Stage-3/4 的 stream window 可额外包含 `hidden_tool_results`：

```json
{
  "hidden_tool_results": {
    "detector": {},
    "zoom": {},
    "sensor": {},
    "history": {},
    "rule_detail": {}
  }
}
```

`hidden_tool_results` 不会通过 `observe_current_window` 暴露给 Agent；只有在 Agent 调用对应工具时，环境才返回对应结果。`ground_truth` 只允许 evaluator 使用，环境不会通过 observation 或 tool result 暴露给 Agent。

## Episode 类型

当前 `load_episodes("data/episodes")` 共加载约 98 条常规 episode，主要类型包括：

### Stage-2/3 类型

| 类型 | 说明 |
|---|---|
| `procedure_order_error` | 操作步骤顺序错误。 |
| `missing_step` | 缺少必要前置步骤。 |
| `wrong_object` | 操作了错误对象。 |
| `safety_rule_violation` | 进入高危区域未佩戴必要 PPE。 |
| `normal_no_violation` | 正常流程，无违规。 |
| `noisy_normal` | 正常流程中夹杂无害干扰事件。 |
| `delayed_violation` | 低置信度可疑事件后续才确认违规。 |
| `low_confidence_ambiguous` | `observed_event` 为 `unknown`，后续观察确认违规。 |
| `partial_observation_violation` | 关键区域被遮挡，需调用 `detector` 或 `zoom_region`。 |
| `conflicting_state_episode` | 视频状态与 sensor 状态冲突，需调用 `detector` 或 `query_sensor`。 |
| `delayed_evidence_episode` | 早期可疑但证据不足，`earliest_valid_alarm_time` 延迟到 detector 确认之后。 |
| `distractor_rule_episode` | 多人员/多设备干扰，需正确实体绑定。 |
| `active_recheck_required` | 隐藏证据只出现在某一时刻，必须在该时刻主动调用工具。 |

### Stage-4 类型

| 类型 | 说明 |
|---|---|
| `ambiguous_normal` | 模糊但最终正常的场景。 |
| `tool_confirmed_normal` | 需要工具确认的正常场景。 |
| `state_conflict_benign` | 状态冲突但无害的场景。 |
| `distractor_normal` | 带干扰的正常场景。 |
| `tool_confirms_violation` | 工具结果确认违规，需由规则推导。 |
| `tool_redundant` | 可见证据已足够，不应调用高成本视觉/传感工具。 |
| `tool_competition` | 多个工具可用，但只有特定工具可解决目标。 |
| `tool_unavailable` | 早期必需工具不可用，需要等待或 defer。 |
| `time_limited_tool` | 证据只在特定时间窗口有效。 |
| `tool_confirms_compliance` | 工具确认合规，不应报警。 |
| `long_horizon_combination` | 长时序多实体流，含 8 条正常压力流和 8 条状态转移流。 |

Stage-3/4 episode 的 `ground_truth` 中包含 `required_tools`，用于主动寻证指标计算。

## 如何运行

```bash
pip install -r requirements.txt
python scripts/generate_stage4_episodes.py  # 生成 Stage-4 数据
python run_experiment.py
pytest
```

`python run_experiment.py` 会重新生成 `outputs/third_run_results.json`。该文件是运行产物，默认不纳入 Git。

## 如何新增 Episode

在 `data/episodes/` 下新增 JSON 文件，保持字段完整：

- `stream` 按时间升序排列。
- `rules` 使用 `trigger_event` 指定触发事件。
- 前置条件规则使用 `type: "precondition"` 和 `required_preconditions`。
- 安全规则使用 `type: "safety"`、`target_region` 和 `required_ppe`。
- 错误对象规则使用 `type: "object_match"` 和 `target_object`。
- Stage-2/Stage-3 episode 可增加 `ambiguous`、`possible_events`、`tool_hint`、`difficulty`、`expected_behavior` 字段。
- Stage-3/4 episode 若需要主动寻证，可在对应 window 的 `hidden_tool_results` 中放置 `detector`、`zoom`、`sensor`、`history`、`rule_detail`，并在 `ground_truth.required_tools` 中列出必需工具。
- Stage-4 episode 建议补充 `decision_expectation` 与 `tool_policy` 评测合同。

## Agent 说明

### SummaryAgent

只维护事件历史和文本摘要。对每个事件检查是否有规则触发并缺失前置条件，若缺失则报警。不维护结构化状态，也不调用主动寻证工具，因此在依赖 hidden evidence 的 episode 上表现会明显下降。

### StateSeekAgent / StateSeekAgent_full

维护结构化状态记忆（`completed_steps`、`person_state`、`device_state`、`region_state`、`evidence_buffer`），结合风险分数和规则验证做在线报警。主动工具选择策略：

- 当 `ambiguous=true`、`confidence < 0.6`、`observed_event == "unknown"`、`possible_events` 包含高风险事件或存在规则冲突时，可能调用 `detector`。
- 当多设备出现、目标对象不确定或 wrong-object 风险高时，可能调用 `zoom_region`。
- 当 `device_state` 冲突或状态变化缺乏清晰视觉证据时，可能调用 `query_sensor`。
- 当怀疑规则冲突时，可能调用 `query_rule_detail` 获取静态规则详情。

工具选择使用启发式 `tool_value = risk_score + uncertainty_score + evidence_gap_score - 0.1 * tool_cost`，仅当 `tool_value > 0.5`、预算充足且没有已有高置信度证据时才调用。

### StateSeekAgent 消融变体

- `StateSeekAgent_no_person_state`：不更新/使用 `person_state`，跳过安全规则检查。
- `StateSeekAgent_no_device_state`：不更新/使用 `device_state`。
- `StateSeekAgent_no_evidence_buffer`：不使用 `evidence_buffer`，以简单观察时间列表作为证据。
- `StateSeekAgent_no_risk_score`：不计算风险分数，发现违规立即报警。
- `StateSeekAgent_no_recheck`：不执行主动复核或主动寻证动作。

### RuleOnlyStreamingAgent

纯规则流水线基线：

- 维护 `completed_steps`、`current_step`、`person_state`、`device_state`、`region_state`。
- 检查前置条件、安全规则和对象一致性。
- 仅在违规确定时立即报警，否则 `continue`。
- 遇到 `ambiguous=true` 或 `confidence < 0.6` 时直接 `continue`。
- 不使用 `risk_score`，不主动 recheck。
- 不调用 `detector`、`zoom_region`、`query_sensor`、`query_rule_detail` 等主动寻证工具。

## 指标

### Stage-1/Stage-2 保留指标

- Alarm Accuracy
- Detection Delay
- Evidence Correctness
- Causal Validity
- Total Tool Cost
- Early Alarm Gap
- Violation Type Correct
- False Alarm Rate
- Missed Alarm Rate
- Early Alarm Rate
- Late Alarm Rate
- Normal Accuracy
- Violation Recall
- Useful Recheck Rate

### Stage-3 新增指标

- **Active Seeking Success Rate**：在 `ground_truth.required_tools` 非空的 episode 中，Agent 调用了至少一个必需工具且最终报警正确的比例。
- **Required Tool Recall**：Agent 调用的必需工具数量 / `ground_truth.required_tools` 总数。
- **Useful Tool Call Rate**：有效工具调用 / 总工具调用。第一版定义：工具名在 `ground_truth.required_tools` 中即视为 useful。
- **Conflict Resolution Accuracy**：在 `conflicting_state_episode` 上，Agent 调用了 `detector` 或 `query_sensor` 且判断正确的比例。
- **Cost-Normalized Score**：`alarm_correct - lambda_cost * total_tool_cost`，默认输出 `lambda_cost=0.02`，并额外输出 `0.01` 和 `0.05` 变体。
- **Early Alarm Severity**：过早报警时 `earliest_valid_alarm_time - alarm_time`。

### Stage-4.1 核心工具政策指标

以下指标只统计主动寻证调用，即 `detector`、`zoom_region`、`query_sensor`、`get_recent_history`、`query_rule_detail`：

- **UnnecessaryActiveToolRate**：`should_seek_evidence == false` 时的调用，或调用名在 `forbidden_redundant_tools` 中的调用，占主动寻证调用总数的比例。
- **ToolPolicyPrecision**：调用名在 `acceptable_tools` 中，且若存在 `required_tool_time` 则调用时刻等于该值的调用，占主动寻证调用总数的比例。
- **LegacyUsefulToolRate**：旧版 required-tools 命中率近似，保留用于兼容，不作为核心政策结论。

## 输出说明

运行 `python run_experiment.py` 后，终端输出六张表：

1. **Table 1: Main Agent Overall Results** — `SummaryAgent`、`RuleOnlyStreamingAgent`、`StateSeekAgent_full` 的总体指标。
2. **Table 2: Active Seeking Results** — 各 Agent 在主动寻证 episode 上的指标，含 `UnnecessaryActiveToolRate`、`ToolPolicyPrecision`、`LegacyUsefulToolRate`。
3. **Table 3: Per-Task-Type Grouped Results** — 各 Agent 按 `task_type` 分组的结果。
4. **Table 4: StateSeek Ablation Results** — 六个 StateSeek 消融变体的指标及相对 full 的 `DeltaAcc`。
5. **Table 5: StateSeek vs RuleOnly Advantage Cases** — StateSeek 相对 RuleOnly 的优势案例。
6. **Table 6: Failure Case Summary** — 按 Agent 与失败类型统计的失败次数。

最后输出 `Third-Stage Conclusion`。

同时会生成 `outputs/third_run_results.json`（运行产物，默认被 Git ignore），包含：

- `main_agent_results`
- `active_seeking_results`
- `task_type_results`
- `ablation_results`
- `ablation_by_task_type`
- `advantage_cases`
- `failure_cases`
- `episode_results`
- `streaming_constraint_check`
- `metadata`

## 当前结果摘要

在最新一次完整运行中（约 98 条常规 episode，含 Stage-2/3/4）：

- `StateSeekAgent_full`：AlarmAcc `0.97`、EvidenceAcc `0.96`、CausalValidity `1.00`、TypeAcc `0.93`，平均成本 `19.21`。
- `RuleOnlyStreamingAgent`：AlarmAcc `0.80`、EvidenceAcc `0.80`、TypeAcc `0.80`，平均成本 `8.63`。
- `SummaryAgent`：AlarmAcc `0.77`，在不依赖结构化状态和主动寻证的复杂场景下表现最弱。

`StateSeekAgent_full` 相对 `RuleOnlyStreamingAgent` 的优势主要体现在 `time_limited_tool`、`tool_confirms_violation`、`active_recheck_required` 等 hidden-evidence 场景。

消融实验显示预期下降：

- `StateSeekAgent_no_recheck`：AlarmAcc 降至 `0.80`（-0.173）
- `StateSeekAgent_no_evidence_buffer`：AlarmAcc 降至 `0.82`（-0.153）
- `StateSeekAgent_no_person_state`：AlarmAcc 降至 `0.88`（-0.092）
- `StateSeekAgent_no_device_state`：AlarmAcc 降至 `0.90`（-0.071）

工具政策指标（主动寻证子集）：

- `UnnecessaryActiveToolRate`：`0.79`
- `ToolPolicyPrecision`：`0.12`
- `LegacyUsefulToolRate`：`0.03`

说明当前 `StateSeekAgent_full` 的整体报警准确率较高，但**主动工具调用策略仍较粗放**，大量调用未命中政策推荐，成本偏高，是后续主要优化方向。

## 后续扩展方向

1. 在当前 JSON 原型上继续增强 episode，增加更具挑战性的状态冲突、多实体干扰和一次性隐藏证据场景。
2. 将 `DetectorTool` 替换为真实视觉模型时，保持流式约束和 hidden evidence 机制不变。
3. 将 `SummaryAgent` 和 `StateSeekAgent` 改造成 LLM Agent 时，仍限制其只能访问当前/过去窗口和调用允许的工具。
4. 增加多视角视频流。
5. 增加更精细的工具调用预算约束和价值估计。
6. 增加不确定性建模和信息增益估计。
7. 增加人工复核动作。
8. 增加更复杂的状态图记忆。
9. 增加真实电力巡检数据。
10. 增加可视化实验报告。
