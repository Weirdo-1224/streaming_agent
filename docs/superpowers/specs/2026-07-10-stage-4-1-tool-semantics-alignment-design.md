# Stage-4.1 工具语义对齐修正设计

## 目标

让 Stage-4 episode 的数据标签、规则、隐藏工具结果、Agent 可见信息和评测指标表达同一因果事实；不以提升任何 Agent 的分数为目标。

## 边界

- `tool_policy` 与 `decision_expectation` 是评测合同，只允许生成器、schema 校验和 Evaluator 读取；`StreamingPatrolEnv` 不暴露它们，Agent 不读取它们。
- Agent 仅能使用当前及历史流、procedure、rules 和在当前时刻主动调用工具后返回的结果。
- 不改变正则 episode 的总数：24 困难正常、24 反事实工具、16 长时序；holdout 保持 12 条且采用相同 schema。

## 数据合同

每个 Stage-4 episode 必须有：

```json
{
  "decision_expectation": {
    "should_seek_evidence": true,
    "should_alarm": true,
    "should_defer": false,
    "expected_outcome_after_tool": "alarm"
  },
  "tool_policy": {
    "recommended_tools": ["zoom_region"],
    "acceptable_tools": ["zoom_region"],
    "forbidden_redundant_tools": ["detector", "query_sensor"],
    "required_tool_time": 2
  }
}
```

`required_tool_time` 为可选字段；若存在，只有该时刻的主动寻证调用可计入工具策略命中。反事实违规 episode 必须让工具结果复用 StateSeek 已支持的状态整合字段，并由 rules 推导违规：流程遗漏使用 `missing_preconditions` + `precondition`；PPE 使用 `result.person_state` + `safety`；错误对象使用 `finding: "device_B_operated"`（或等价结构化 device state）+ `object_match`。

长时序 episode 均须提供 `violation_intervals`、`affected_entities`；有违规区间者还须提供 `earliest_valid_alarm_time` 与 `latest_useful_alarm_time`。报警正确性以“是否在一个有效违规区间内报警”为准，避免恢复后的迟到报警被误算正确。

## 指标合同

定义：

```python
ACTIVE_EVIDENCE_TOOLS = {
    "detector", "zoom_region", "query_sensor",
    "get_recent_history", "query_rule_detail",
}
```

- `Unnecessary Active Tool Rate`：分母为主动寻证调用数；分子为 `should_seek_evidence == false` 时的调用，或调用名属于 `forbidden_redundant_tools` 的调用。
- `Tool Policy Precision`：分母为主动寻证调用数；分子为调用名属于 `acceptable_tools`，且若有 `required_tool_time` 则其 action 的执行时刻恰等于该值的调用。
- 保留 `Useful Tool Call Rate`，名称/文档明确为旧版“required-tools 命中率近似”，不作为主结论。

## 组件关系

```text
Stage-4 生成器 ──> JSON schema 校验 ──> StreamingPatrolEnv（只暴露流/规则/工具）
       │                                         │
       └──> Evaluator（读取评测合同） <── actions ┘
```

## 验收

1. 三类 `tool_confirms_violation` 都存在规则—工具状态—违规的完整链条，并能由 StateSeek 推导而不是解析 `finding: violation`。
2. `tool_redundant` 不应寻证，`tool_competition` 只接受 `zoom_region`，两者的 policy 与数据机制不同。
3. 新核心工具指标只统计 `ACTIVE_EVIDENCE_TOOLS`。
4. 16 条长时序含 8 条正常压力流和 8 条状态转移流；holdout 采用同一 schema。
5. `python run_experiment.py` 与 `pytest` 都通过；报告不把准确率恢复到某阈值列为验收。
