# Streaming PatrolAgent Prototype

This is not a real video understanding system. It is a streaming agent environment prototype for validating causal online state tracking and risk decision-making.

本项目不是完整视频理解系统，而是用于验证流式巡检 Agent 任务机制的原型环境。

## 项目简介

本项目使用 JSON observation 模拟流式视频窗口。Agent 在任意时刻只能访问当前和过去窗口，不能访问未来 observation。项目对比以下 rule-based Agent：

- `SummaryAgent`: 只维护事件历史和文本摘要的 baseline。
- `StateSeekAgent` / `StateSeekAgent_full`: 维护结构化状态记忆，结合流程规则、安全规则、对象一致性检查和主动工具选择做在线报警。
- `RuleOnlyStreamingAgent`: 纯规则流水线基线，不使用风险分数、证据缓冲管理、主动复核、成本感知动作选择，也不调用主动寻证工具。

第一版不接入真实视频、真实视觉模型、真实 LLM、Web 后端、数据库或强化学习。

## Stage-2 增强目标

Stage-2 在 Stage-1 基础上做增量增强，不重建项目：

1. 增加更难的 episode 分布（正常样本、噪声样本、延迟违规、低置信度模糊样本）。
2. 新增更强的 `RuleOnlyStreamingAgent` 基线。
3. 对 `StateSeekAgent` 做消融实验，验证状态记忆、风险分数、主动复核等组件的贡献。
4. 扩展评估指标，支持按任务类型分组和失败案例分析。
5. 输出四张结果表并保存 `outputs/second_run_results.json`。

## Stage-3 增强目标

Stage-3 在 Stage-2 基础上继续增量增强，核心目标从“会不会按规则判断”升级为“在不确定条件下会不会主动寻证”。

1. 环境升级：每个 stream window 可包含 `hidden_tool_results`，关键证据不再自动出现在 observation 中。
2. Episode 升级：新增 10 个主动寻证型 harder episode（实际 34 个 episode），覆盖局部观测不足、状态冲突、延迟证据、多实体干扰和一次性隐藏证据。
3. Agent 升级：`StateSeekAgent_full` 可基于不确定性、风险分数和工具成本启发式地选择 `detector`、`zoom_region`、`query_sensor`、`query_rule_detail` 等工具。
4. 评测升级：新增主动寻证成功率、必需工具召回率、有效工具调用率、冲突解决准确率、成本归一化分数、过早报警严重度等指标。
5. 输出升级：终端输出六张表并生成 `outputs/third_run_results.json`，最后输出 `Third-Stage Conclusion`；`outputs/` 是运行产物目录，默认被 Git ignore。

## 项目结构

```text
README.md
requirements.txt
run_experiment.py
data/episodes/
outputs/second_run_results.json
outputs/third_run_results.json
src/
  env/
  agents/
  memory/
  tools/
  eval/
  utils/
tests/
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

Stage-2/Stage-3 episode 还包含可选字段：`ambiguous`、`possible_events`、`tool_hint`、`difficulty`、`expected_behavior`。

Stage-3 episode 的每个 stream window 可额外包含 `hidden_tool_results`：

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

当前共 34 个 episode，分为以下类型：

| 类型 | 数量 | 说明 |
|------|------|------|
| `procedure_order_error` | 2 | 操作步骤顺序错误。 |
| `missing_step` | 2 | 缺少必要前置步骤。 |
| `wrong_object` | 2 | 操作了错误对象。 |
| `safety_rule_violation` | 2 | 进入高危区域未佩戴必要 PPE。 |
| `normal_no_violation` | 4 | 正常流程，无违规。 |
| `noisy_normal` | 4 | 正常流程中夹杂无害干扰事件。 |
| `delayed_violation` | 4 | 低置信度可疑事件后续才确认违规。 |
| `low_confidence_ambiguous` | 4 | `observed_event` 为 `unknown`，后续观察确认违规。 |
| `partial_observation_violation` | 2 | 关键区域被遮挡，需调用 `detector` 或 `zoom_region` 才能确认违规。 |
| `conflicting_state_episode` | 2 | 视频状态与 sensor 状态冲突，需调用 `detector` 或 `query_sensor` 解决冲突。 |
| `delayed_evidence_episode` | 2 | 早期可疑但证据不足，`earliest_valid_alarm_time` 延迟到 detector 确认之后。 |
| `distractor_rule_episode` | 2 | 多人员/多设备干扰，需正确实体绑定才能避免误报或发现真违规。 |
| `active_recheck_required` | 2 | 隐藏证据只出现在某一时刻，必须在该时刻主动调用工具。 |

Stage-3 新增 episode 的 `ground_truth` 中包含 `required_tools`，用于主动寻证指标计算。

## 如何运行

```bash
pip install -r requirements.txt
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
- Stage-3 episode 若需要主动寻证，可在对应 window 的 `hidden_tool_results` 中放置 `detector`、`zoom`、`sensor`、`history`、`rule_detail`，并在 `ground_truth.required_tools` 中列出必需工具。

## Agent 说明

### SummaryAgent

只维护事件历史和文本摘要。对每个事件检查是否有规则触发并缺失前置条件，若缺失则报警。Stage-3 中不维护结构化状态，也不调用主动寻证工具，因此在依赖 hidden evidence 的 episode 上表现会明显下降。

### StateSeekAgent / StateSeekAgent_full

维护结构化状态记忆（`completed_steps`、`person_state`、`device_state`、`region_state`、`evidence_buffer`），结合风险分数和规则验证做在线报警。在 Stage-3 中增加了主动工具选择：

- 当 `ambiguous=true`、`confidence < 0.6`、`observed_event == "unknown"`、`possible_events` 包含高风险事件或存在规则冲突时，可能调用 `detector`。
- 当多设备出现、目标对象不确定或 wrong-object 风险高时，可能调用 `zoom_region`。
- 当 `device_state` 冲突或状态变化缺乏清晰视觉证据时，可能调用 `query_sensor`。
- 当怀疑规则冲突时，可能调用 `query_rule_detail` 获取静态规则详情。

工具选择使用启发式 `tool_value = risk_score + uncertainty_score + evidence_gap_score - 0.1 * tool_cost`，仅当 `tool_value > 0.5`、预算充足且没有已有高置信度证据时才调用。

### StateSeekAgent 消融变体

- `StateSeekAgent_no_person_state`: 不更新/使用 `person_state`，跳过安全规则检查。
- `StateSeekAgent_no_device_state`: 不更新/使用 `device_state`。
- `StateSeekAgent_no_evidence_buffer`: 不使用 `evidence_buffer`，以简单观察时间列表作为证据。
- `StateSeekAgent_no_risk_score`: 不计算风险分数，发现违规立即报警。
- `StateSeekAgent_no_recheck`: 不执行主动复核或主动寻证动作。

### RuleOnlyStreamingAgent

纯规则流水线基线：

- 维护 `completed_steps`、`current_step`、`person_state`、`device_state`、`region_state`。
- 检查前置条件、安全规则和对象一致性。
- 仅在违规确定时立即报警，否则 `continue`。
- 遇到 `ambiguous=true` 或 `confidence < 0.6` 时直接 `continue`。
- 不使用 `risk_score`，不主动 recheck。
- Stage-3 中不调用 `detector`、`zoom_region`、`query_sensor`、`query_rule_detail` 等主动寻证工具。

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

- **Active Seeking Success Rate**: 在 `ground_truth.required_tools` 非空的 episode 中，Agent 调用了至少一个必需工具且最终报警正确的比例。
- **Required Tool Recall**: Agent 调用的必需工具数量 / `ground_truth.required_tools` 总数。
- **Useful Tool Call Rate**: 有效工具调用 / 总工具调用。第一版定义：工具名在 `ground_truth.required_tools` 中即视为 useful。
- **Conflict Resolution Accuracy**: 在 `conflicting_state_episode` 上，Agent 调用了 `detector` 或 `query_sensor` 且判断正确的比例。
- **Cost-Normalized Score**: `alarm_correct - lambda_cost * total_tool_cost`，默认输出 `lambda_cost=0.02`，并额外输出 `0.01` 和 `0.05` 变体。
- **Early Alarm Severity**: 过早报警时 `earliest_valid_alarm_time - alarm_time`。

## 输出说明

运行 `python run_experiment.py` 后，终端输出六张表：

1. **Table 1: Main Agent Overall Results** — `SummaryAgent`、`RuleOnlyStreamingAgent`、`StateSeekAgent_full` 的总体指标，含 `CostNorm02`。
2. **Table 2: Active Seeking Results** — 各 Agent 在含 `required_tools` 的 episode 上的主动寻证指标。
3. **Table 3: Per-Task-Type Grouped Results** — 各 Agent 按 `task_type` 分组的结果，含 `ReqToolRecall`。
4. **Table 4: StateSeek Ablation Results** — 六个 StateSeek 消融变体的指标及相对 full 的 `DeltaAcc`。
5. **Table 5: StateSeek vs RuleOnly Advantage Cases** — StateSeek 相对 RuleOnly 的优势案例。
6. **Table 6: Failure Case Summary** — 按 Agent 与失败类型统计的失败次数。

最后输出 `Third-Stage Conclusion`，回答 `docs/design02.md` 第 15 节的七个问题。

同时会生成 `outputs/third_run_results.json`（运行产物，默认被 Git ignore），包含：

- `main_agent_results`
- `active_seeking_results`
- `task_type_results`
- `ablation_results`
- `ablation_by_task_type`
- `advantage_cases`
- `failure_cases`
- `streaming_constraint_check`
- `metadata`（含 `stage: 3`、`episode_count`、`agent_count`、描述）

## 当前结果摘要

在 34 个 episode（含 24 个 Stage-2 episode 和 10 个 Stage-3 episode）上：

- `StateSeekAgent_full`: AlarmAcc `1.00`、EvidenceAcc `0.99`、CausalValidity `1.00`、TypeAcc `0.91`，在主动寻证 episode 上 `ActiveSeekSucc=1.00`、`ReqToolRecall=1.00`。
- `RuleOnlyStreamingAgent`: AlarmAcc `0.79`、EvidenceAcc `0.79`、TypeAcc `0.79`，平均成本低于 `StateSeekAgent_full`，但在 hidden-evidence 场景上大量漏报。
- `SummaryAgent`: AlarmAcc `0.59`，在不依赖结构化状态和主动寻证的复杂场景下表现最弱。
- 消融下降最明显的是 `StateSeekAgent_no_recheck`（AlarmAcc 降至 `0.79`），说明主动复核/寻证模块对 Stage-3 episode 至关重要。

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
## Stage-4 Dataset Hardening

Stage-4 expands this simulated benchmark with difficult normal episodes, counterfactual tool outcomes, long-horizon multi-entity streams, and a separate holdout set under `data/episodes/holdout/`. Regular experiments load only `data/episodes/*.json`; holdout episodes remain reserved for future generalization checks.

The active-seeking table reports `UnnecessaryActiveToolRate` (the share of active evidence calls that are either forbidden by `tool_policy` or made when `should_seek_evidence` is false), `ToolPolicyPrecision` (the share of active evidence calls that use an `acceptable_tools` entry at the required time, if any), and `LegacyUsefulToolRate` (the legacy required-tools-hit approximation). These are mechanism-validation metrics for the JSON prototype, not real-video performance claims.


## Stage-4.1 Tool Semantics Alignment

Stage-4.1 keeps `decision_expectation` and `tool_policy` evaluator-only: `StreamingPatrolEnv` never exposes either field to an Agent. Tool-confirmed violations use structured state plus rules (`required_preconditions`, safety PPE state, or object-match state), rather than a hidden `finding: "violation"` answer.

The long-horizon set contains eight normal pressure streams and eight state-transition streams. Transition labels include `violation_intervals`, alarm validity bounds, and `affected_entities`; a post-recovery alarm is not a correct detection.

`Unnecessary Active Tool Rate` and `Tool Policy Precision` count only `detector`, `zoom_region`, `query_sensor`, `get_recent_history`, and `query_rule_detail` calls. `Useful Tool Call Rate` remains available as a legacy required-tools-hit approximation, not a core policy conclusion.