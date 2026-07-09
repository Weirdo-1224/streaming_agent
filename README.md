# Streaming PatrolAgent Prototype

This is not a real video understanding system. It is a streaming agent environment prototype for validating causal online state tracking and risk decision-making.

本项目不是完整视频理解系统，而是用于验证流式巡检 Agent 任务机制的原型环境。

## 项目简介

本项目使用 JSON observation 模拟流式视频窗口。Agent 在任意时刻只能访问当前和过去窗口，不能访问未来 observation。项目对比以下 rule-based Agent：

- `SummaryAgent`: 只维护事件历史和文本摘要的 baseline。
- `StateSeekAgent`: 维护结构化状态记忆，结合流程规则、安全规则和对象一致性检查做在线报警。
- `RuleOnlyStreamingAgent`（Stage-2 新增）: 纯规则流水线基线，不使用风险分数、证据缓冲管理、主动复核或成本感知动作选择。

## 研究动机

目标是快速验证：在因果流式约束下，结构化状态记忆、流程/规则验证和主动寻证是否比简单历史摘要更适合发现巡检违规和安全风险。

第一版不接入真实视频、真实视觉模型、真实 LLM、Web 后端、数据库或强化学习。

## Stage-2 增强目标

Stage-2 在 Stage-1 基础上做增量增强，不重建项目：

1. 增加更难的 episode 分布（正常样本、噪声样本、延迟违规、低置信度模糊样本）。
2. 新增更强的 `RuleOnlyStreamingAgent` 基线。
3. 对 `StateSeekAgent` 做消融实验，验证状态记忆、风险分数、主动复核等组件的贡献。
4. 扩展评估指标，支持按任务类型分组和失败案例分析。
5. 输出四张结果表并保存 `outputs/second_run_results.json`。

## 项目结构

```text
README.md
requirements.txt
run_experiment.py
data/episodes/
outputs/second_run_results.json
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

Stage-2 episode 还包含可选字段：`ambiguous`、`possible_events`、`tool_hint`、`difficulty`、`expected_behavior`。

`ground_truth` 只允许 evaluator 使用，环境不会通过 observation 或 tool result 暴露给 Agent。

## Episode 类型

当前共 24 个 episode，分为以下类型：

| 类型 | 数量 | 说明 |
|------|------|------|
| `procedure_order_error` | 2 | 操作步骤顺序错误。 |
| `missing_step` | 2 | 缺少必要前置步骤。 |
| `wrong_object` | 2 | 操作了错误对象。 |
| `safety_rule_violation` | 2 | 进入高危区域未佩戴必要 PPE。 |
| `normal_no_violation` | 4 | 正常流程，无违规。 |
| `noisy_normal` | 4 | 正常流程中夹杂无害干扰事件（如 `talk_with_worker`、`look_around`）。 |
| `delayed_violation` | 4 | `t=2` 出现低置信度可疑事件，到 `t=3` 才确认违规。 |
| `low_confidence_ambiguous` | 4 | `observed_event` 为 `unknown`，后续 detector 观察确认违规。 |

## 如何运行

```bash
pip install -r requirements.txt
python run_experiment.py
```

运行测试：

```bash
python -m pytest tests -q -p no:cacheprovider
```

当前环境下普通 `pytest` 可能会被已有 pytest cache 临时目录权限干扰，因此上面的命令显式只收集 `tests/` 并禁用 cache。

## 如何新增 Episode

在 `data/episodes/` 下新增 JSON 文件，保持字段完整：

- `stream` 按时间升序排列。
- `rules` 使用 `trigger_event` 指定触发事件。
- 前置条件规则使用 `type: "precondition"` 和 `required_preconditions`。
- 安全规则使用 `type: "safety"`、`target_region` 和 `required_ppe`。
- 错误对象规则使用 `type: "object_match"` 和 `target_object`。

Stage-2 episode 可增加 `ambiguous: true`、`possible_events`、`tool_hint`、`difficulty`、`expected_behavior` 字段。

## 如何新增 Agent

继承 `src/agents/base_agent.py` 中的 `BaseAgent`，实现：

- `reset()`
- `act(env)`

Agent 应通过 `env.step(action)` 调用工具，不要读取 evaluator-only 数据。

## Agent 说明

### SummaryAgent

只维护事件历史和文本摘要。对每个事件检查是否有规则触发并缺失前置条件，若缺失则报警。

### StateSeekAgent / StateSeekAgent_full

维护结构化状态记忆（`completed_steps`、`person_state`、`device_state`、`region_state`、`evidence_buffer`），结合风险分数和规则验证做在线报警。在 `ambiguous=true` 且 `confidence < 0.6` 时会先主动 recheck，而非立即报警。

### StateSeekAgent 消融变体

通过构造参数开启/关闭特定模块：

- `StateSeekAgent_no_person_state`: 不更新/使用 `person_state`，跳过安全规则检查。
- `StateSeekAgent_no_device_state`: 不更新/使用 `device_state`。
- `StateSeekAgent_no_evidence_buffer`: 不使用 `evidence_buffer`，以简单观察时间列表作为证据。
- `StateSeekAgent_no_risk_score`: 不计算风险分数，发现违规立即报警。
- `StateSeekAgent_no_recheck`: 不执行主动复核动作。

### RuleOnlyStreamingAgent

纯规则流水线基线：

- 维护 `completed_steps`、`current_step`、`person_state`、`device_state`、`region_state`。
- 检查前置条件、安全规则和对象一致性。
- 仅在违规确定时立即报警，否则 `continue`。
- 遇到 `ambiguous=true` 或 `confidence < 0.6` 时直接 `continue`。
- 不使用 `risk_score`（报警中 `risk_score: None`），不主动 recheck。

## 指标

### Stage-1 保留指标

- Alarm Accuracy
- Detection Delay
- Evidence Correctness
- Causal Validity
- Tool Cost
- Early Alarm Gap
- Violation Type Correct

### Stage-2 新增指标

- **False Alarm Rate**: 非违规 episode 上的误报率。
- **Missed Alarm Rate**: 违规 episode 上的漏报率。
- **Early Alarm Rate**: 早于 `earliest_valid_alarm_time` 的报警占比。
- **Late Alarm Rate**: 晚于 `earliest_valid_alarm_time` 的报警占比。
- **Normal Accuracy**: 非违规 episode 上的正确率。
- **Violation Recall**: 违规 episode 上的召回率。
- **Useful Recheck Rate**: 执行 recheck 动作且最终报警正确的比例。

## 输出说明

运行 `python run_experiment.py` 后，终端输出四张表：

1. **Table 1: Main Agent Overall Results** — `SummaryAgent`、`RuleOnlyStreamingAgent`、`StateSeekAgent_full` 的总体指标。
2. **Table 2: Per-Task-Type Grouped Results** — 各 Agent 按 `task_type` 分组的结果。
3. **Table 3: StateSeek Ablation Results** — 六个 StateSeek 消融变体的指标及相对 full 的 `DeltaAcc`。
4. **Table 4: Failure Case Summary** — 按 Agent 与失败类型（漏报、误报、过早报警、evidence issues、causal issues、type errors）统计的失败次数。

最后输出 `Second-Stage Conclusion`，回答 `docs/design01.md` 第 14 节的六个问题。

同时会生成 `outputs/second_run_results.json`，包含：

- `main_agent_results`
- `task_type_results`
- `ablation_results`
- `failure_cases`
- `stateseek_vs_ruleonly_advantage_cases`
- `streaming_constraint_check`
- `metadata`

## 当前结果摘要

在 24 个 Stage-2 episode 上：

- `StateSeekAgent_full`: AlarmAcc `1.00`、EvidenceAcc `1.00`、CausalValidity `1.00`、TypeAcc `1.00`。
- `RuleOnlyStreamingAgent`: AlarmAcc `1.00`、EvidenceAcc `1.00`、CausalValidity `1.00`、TypeAcc `1.00`，平均成本低于 `StateSeekAgent_full`。
- `SummaryAgent`: AlarmAcc `0.67`，会漏掉安全规则和错误对象。
- 消融下降最明显的是 `StateSeekAgent_no_person_state`（AlarmAcc 降至 `0.83`），说明 `person_state` 对安全规则至关重要。

## 后续扩展方向

1. 将 JSON observation 替换为真实视频窗口。
2. 将 `DetectorTool` 替换为真实视觉模型。
3. 将 `SummaryAgent` 和 `StateSeekAgent` 改造成 LLM Agent。
4. 增加多视角视频流。
5. 增加工具调用预算约束。
6. 增加不确定性建模。
7. 增加人工复核动作。
8. 增加更复杂的状态图记忆。
9. 增加真实电力巡检数据。
10. 增加可视化实验报告。
