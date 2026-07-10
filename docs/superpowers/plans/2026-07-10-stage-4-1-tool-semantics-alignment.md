# Stage-4.1 工具语义对齐修正实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Cross-session rule:** 完成每个子步骤后，立即将本文件对应的 `- [ ]` 改为 `- [x]`。本文件是本阶段进度的唯一事实来源。

**目标：** 修正 Stage-4 的因果数据合同及工具评测语义，使标签、规则、工具结果、Agent 可见证据和指标一致，同时保持数据规模不变。

**架构：** `scripts/generate_stage4_episodes.py` 负责产生具有规则可推导因果链的 Stage-4 与 holdout JSON；环境继续只向 Agent 暴露流、规则和显式工具调用结果。`Evaluator` 从不可见于 Agent 的 `decision_expectation` 与 `tool_policy` 读取评测合同，按主动寻证 action 逐次计算新指标；`StateSeekAgent` 仅通过既有字段整合工具状态并重新执行规则检查。

**技术栈：** Python 3.10+、标准库、pytest、tabulate。

---

## 文件结构与职责

- `scripts/generate_stage4_episodes.py`：定义 Stage-4 schema，生成 64 条常规与 12 条 holdout episode。
- `src/agents/stateseek_agent.py`：将三种结构化工具结果整合进状态并让规则引擎得出违规。
- `src/eval/evaluator.py`：逐 action 记录主动寻证调用及其 policy 命中，聚合新旧工具指标。
- `run_experiment.py`：在主动寻证表中输出新指标，并在结论中降低旧指标权重。
- `tests/test_stage4_episode_schema.py`：校验数量、新 schema、规则因果链和长时序标注。
- `tests/test_stateseek_active_seeking.py`：验证三种工具确认违规可由规则推导。
- `tests/test_stage4_policy_metrics.py`：验证主动工具指标分母、分子、工具选择与时机。
- `tests/test_run_experiment_output.py`：验证实验报告字段和保存结果。
- `README.md`：记录 Stage-4.1 数据合同、指标定义及非泄漏边界。

### Task 1：先固定 Stage-4.1 schema 与指标的失败测试

**Files:**

- Modify: `tests/test_stage4_episode_schema.py`
- Modify: `tests/test_stage4_policy_metrics.py`
- Modify: `tests/test_stateseek_active_seeking.py`

- [x] **Step 1：为完整 policy 合同写失败 schema 测试**

在 `test_stage4_regular_episodes_have_policy_metadata` 中断言四个决策字段和四个工具策略字段；对每个 `stage == 4` episode 断言：

```python
assert {"should_seek_evidence", "should_alarm", "should_defer", "expected_outcome_after_tool"} <= set(episode["decision_expectation"])
assert {"recommended_tools", "acceptable_tools", "forbidden_redundant_tools"} <= set(episode["tool_policy"])
if episode["tool_policy"].get("required_tool_time") is not None:
    assert isinstance(episode["tool_policy"]["required_tool_time"], int)
```

- [x] **Step 2：运行 schema 测试并确认其因旧 schema 失败**

Run: `pytest tests/test_stage4_episode_schema.py -v`

Expected: FAIL，指出缺少 `expected_outcome_after_tool` 或新 `tool_policy` 字段。

- [x] **Step 3：为主动寻证指标写逐 action 的失败测试**

用带 `action_time` 的行验证：observe、query_rule、continue 不进入分母；`zoom_region` 在时刻 2 且属于 `acceptable_tools` 计入 precision；`detector` 在禁止列表中和 `query_sensor` 在 `should_seek_evidence=False` 中都计入 unnecessary。

```python
rows = [{
    "active_evidence_calls": [
        {"type": "zoom_region", "time": 2, "policy_match": True, "unnecessary": False},
        {"type": "detector", "time": 2, "policy_match": False, "unnecessary": True},
    ],
}]
stats = Evaluator()._aggregate_rows(rows)
assert stats["unnecessary_active_tool_rate"] == 0.5
assert stats["tool_policy_precision"] == 0.5
```

- [x] **Step 4：为三条工具—规则因果链写失败 Agent 测试**

按 `tool_confirms_violation` 的三个变体筛选 episode，运行 StateSeek，并断言报警、`violated_rule` 非空、违规类型分别覆盖流程、PPE、对象不匹配；同时断言 action 中不存在 `finding: violation` 这一依赖。

- [x] **Step 5：运行定向测试，确认实现前失败**

Run: `pytest tests/test_stage4_episode_schema.py tests/test_stage4_policy_metrics.py tests/test_stateseek_active_seeking.py -v`

Expected: FAIL，仅因 schema、生成数据或 evaluator 尚未更新。

### Task 2：重构生成器的公共 schema 与真实违规模板

**Files:**

- Modify: `scripts/generate_stage4_episodes.py`
- Modify: `tests/test_stage4_episode_schema.py`

- [x] **Step 1：扩展 metadata 工厂函数**

将 `metadata()` 改为分别接收 `should_seek_evidence`、`should_alarm`、`should_defer`、`expected_outcome_after_tool`、推荐/可接受/禁止工具和可选时刻，固定产生：

```python
"decision_expectation": {
    "should_seek_evidence": should_seek_evidence,
    "should_alarm": should_alarm,
    "should_defer": should_defer,
    "expected_outcome_after_tool": expected_outcome_after_tool,
},
"tool_policy": {
    "recommended_tools": recommended_tools,
    "acceptable_tools": acceptable_tools,
    "forbidden_redundant_tools": forbidden_redundant_tools,
    **({"required_tool_time": required_tool_time} if required_tool_time is not None else {}),
},
```

- [x] **Step 2：实现三个 `tool_confirms_violation` 模板**

以 `number % 3` 分派下列模板，并在 `rules` 中写入对应规则：

```python
# 流程遗漏：detector 返回 missing_preconditions，规则 trigger_event=operate_device。
{"rule_id": "R_GROUND", "type": "precondition", "trigger_event": "operate_device",
 "preconditions": ["install_grounding_wire"], "violation_type": "procedure_order_error"}

# PPE：zoom 的 result.person_state 令 person_1 在 high_voltage_area 且 gloves=off。
{"rule_id": "R_PPE", "type": "safety", "target_region": "high_voltage_area",
 "required_ppe": ["gloves"], "violation_type": "safety_rule_violation"}

# 错误对象：detector finding=device_B_operated，规则指定 device_A。
{"rule_id": "R_TARGET", "type": "object_match", "trigger_event": "operate_device",
 "target_object": "device_A", "violation_type": "wrong_object"}
```

工具结果不得包含 `finding: "violation"`；可见流在工具调用前保持含糊，工具调用后结果必须足以更新 Agent 状态并触发相应规则。

- [x] **Step 3：实现反事实工具策略的四类差异**

重写相应 family：

```python
# tool_redundant
metadata(False, False, False, "continue", [], [], ["detector", "zoom_region", "query_sensor"])
# tool_competition
metadata(True, False, False, "continue", ["zoom_region"], ["zoom_region"], ["detector", "query_sensor"], 2)
# tool_unavailable
metadata(True, False, True, "defer", ["detector"], ["detector"], [], 1)
# time_limited_tool
metadata(True, True, False, "alarm", [tool], [tool], [], 2)
```

其中 unavailable 的 detector 在首次有效窗口返回 `available: false`；后续窗口提供替代工具或可见证据。time-limited 的同一工具在窗口外不可用或无信息，避免迟到调用被解释为同等有效。

- [x] **Step 4：明确 24 条困难正常的 policy**

保留四个 family 各 6 条；无工具需求的正常流必须 `should_seek_evidence=false` 并禁止所有高成本视觉/传感工具。确实需要正常确认的 family 以 `expected_outcome_after_tool="continue"`、可接受工具和正确时刻标注。

- [x] **Step 5：运行生成器与 schema 测试**

Run: `python scripts/generate_stage4_episodes.py; pytest tests/test_stage4_episode_schema.py -v`

Expected: PASS，输出仍为 64 regular、12 holdout，且测试验证 24+24+16 的配额。

### Task 3：将 StateSeek 的工具结果归一为可规则推导状态

**Files:**

- Modify: `src/agents/stateseek_agent.py`
- Modify: `tests/test_stateseek_active_seeking.py`

- [x] **Step 1：补充 zoom 与 sensor 的结构化状态整合测试**

新增最小 episode，令 zoom 返回：

```python
{"available": True, "confidence": 0.95,
 "result": {"person_state": {"person_1": {"region": "high_voltage_area", "gloves": "off"}}}}
```

断言调用后 `_check_safety()` 可发现规则违规；另令 detector/zoom 提供 `finding: "device_B_operated"`，断言对象检查使用更新后的对象或 device state，而不是字符串专用特判。

- [x] **Step 2：实现统一的结构化工具状态更新**

让 `_integrate_detector()`、`_integrate_zoom()`、`_integrate_sensor()` 都先提取 `result.get("result", result)` 中的 `person_state`、`device_state`、`region_state`，并调用 `_update_state_from_hidden()`。保留 `missing_preconditions` 的既有整合；删除把泛化 `finding: violation` 解释为违规的可能性。

- [x] **Step 3：使对象匹配检查读取当前整合后的实体状态**

为 `device_B_operated` 映射一个可检查的当前对象/设备操作状态，使 `object_match` 规则在同一轮 re-evaluate 中可验证“规则目标 A，实际 B”。映射必须限定在明确的 device 操作 finding，不能把未知 finding 当作违规。

- [x] **Step 4：运行三类因果链测试**

Run: `pytest tests/test_stateseek_active_seeking.py -v`

Expected: PASS；三个 `tool_confirms_violation` 变体均由规则与工具状态产生报警。

### Task 4：重构长时序及 holdout 数据

**Files:**

- Modify: `scripts/generate_stage4_episodes.py`
- Modify: `tests/test_stage4_episode_schema.py`

- [x] **Step 1：保留 8 条长正常压力流**

`long_horizon_combination_001` 至 `_008` 保持无违规、12 个时间点、多实体和偶发模糊；每条显式使用：

```python
"violation_intervals": [],
"affected_entities": ["person_1", "person_2", "device_A", "device_B"]
```

- [x] **Step 2：实现 8 条状态转移模板**

`_009` 至 `_016` 分别实现：模糊后恢复、违规后恢复、sensor 冲突—确认—视觉恢复、双人双设备、早期工具不可用后再可用、前置步骤被状态撤销、旧正常工具证据失效、报警后继续变化但不重复高成本调用。每条标注实际受影响实体与时间区间，例如：

```python
"violation_intervals": [[5, 7]],
"earliest_valid_alarm_time": 6,
"latest_useful_alarm_time": 7,
"affected_entities": ["person_2", "device_B"]
```

- [x] **Step 3：让 12 条 holdout 复用 schema 而非复制 normal 模板**

保留 holdout 的实体名称扰动；按 4 正常、4 反事实工具、4 状态转移生成，使其完整具备 `decision_expectation`、`tool_policy`、`violation_intervals` 和实体标注，但 `load_episodes("data/episodes")` 仍不递归载入它们。

- [x] **Step 4：增加配额与长时序断言并运行测试**

断言 16 条 long 中恰 8 条 interval 为空、8 条非空；后者都有 earliest/latest/affected entities。断言 holdout 为 12 条且每条符合新 schema。

Run: `python scripts/generate_stage4_episodes.py; pytest tests/test_stage4_episode_schema.py -v`

Expected: PASS。

### Task 5：按主动寻证调用重定义 Evaluator 指标

**Files:**

- Modify: `src/eval/evaluator.py`
- Modify: `tests/test_stage4_policy_metrics.py`

- [x] **Step 1：定义主动寻证集合与 action 时间提取**

在 evaluator 模块顶部添加：

```python
ACTIVE_EVIDENCE_TOOLS = {
    "detector", "zoom_region", "query_sensor",
    "get_recent_history", "query_rule_detail",
}
```

从每个 action 的执行结果或记录字段读取 action 时刻；若当前 action 日志没有时刻，则在 `BaseAgent.do()` 中记录 env 返回的 `current_time`，字段命名固定为 `time`，并添加回归测试。

- [x] **Step 2：在单 episode 结果中记录主动调用明细**

在 `evaluate_episode()` 读取：

```python
policy = episode.get("tool_policy", {})
acceptable = set(policy.get("acceptable_tools", []))
forbidden = set(policy.get("forbidden_redundant_tools", []))
required_time = policy.get("required_tool_time")
```

为每个 active action 产生 `{type, time, unnecessary, policy_match}`，其中 `policy_match` 只有工具可接受且（未规定时间或 `time == required_time`）才为真；`unnecessary` 在无需寻证或工具在禁止列表时为真。

- [x] **Step 3：替换聚合公式并保留兼容字段**

聚合所有 `active_evidence_calls`：

```python
active_calls = [call for row in rows for call in row.get("active_evidence_calls", [])]
unnecessary_active_tool_rate = sum(call["unnecessary"] for call in active_calls) / len(active_calls) if active_calls else None
tool_policy_precision = sum(call["policy_match"] for call in active_calls) / len(active_calls) if active_calls else None
```

以新名称输出核心值；临时保留 `unnecessary_tool_rate`、`tool_precision` 为相同值的兼容别名。`useful_tool_call_rate` 保留旧计算但注释和输出名称注明为 legacy required-tools approximation。

- [x] **Step 4：修正长时序报警有效性**

在 `evaluate_episode()` 将 interval 非空 episode 的 `alarm_correct`、`is_missed_alarm`、`is_late_alarm` 判定与 `violation_intervals` 和 `latest_useful_alarm_time` 对齐：报警落在任一闭区间才是有效命中；区间后首次报警属于失效/迟到，不能作为正确报警。

- [x] **Step 5：运行指标及 evaluator 全量测试**

Run: `pytest tests/test_stage4_policy_metrics.py tests/test_evaluator.py tests/test_run_experiment_output.py -v`

Expected: PASS；测试明确证明基础 action 不影响两个新指标分母。

### Task 6：更新实验输出、结果文件和文档

**Files:**

- Modify: `run_experiment.py`
- Modify: `README.md`
- Modify: `tests/test_run_experiment_output.py`

- [ ] **Step 1：更新主动寻证表字段**

将 Table 2 的字段替换为清晰名称：`UnnecessaryActiveToolRate`、`ToolPolicyPrecision`、`LegacyUsefulToolRate`，并让 `_build_active_seeking_rows()` 读取对应新键。不要将任一指标描述为准确率或最终性能主结论。

- [ ] **Step 2：更新保存结果和结论措辞**

确保 `outputs/third_run_results.json` 的 stats 同时含新键、兼容键和 `active_evidence_calls` episode 级明细。第三阶段结论增加一句：旧 `Useful Tool Call Rate` 是 required-tools 命中近似，核心工具政策结论以两个新指标为准。

- [ ] **Step 3：更新 README 的 Stage-4 段落**

记录：Agent 不可见 policy；三类工具确认违规的规则因果链；四类反事实工具场景的差异；8+8 长时序组成；两个新指标的精确定义；旧 Useful 指标降级。

- [ ] **Step 4：验证报告字段**

Run: `python run_experiment.py; pytest tests/test_run_experiment_output.py -v`

Expected: 实验完成、生成 `outputs/third_run_results.json`，输出包含三个新/重命名工具指标。

### Task 7：端到端验收与提交

**Files:**

- Modify: `docs/superpowers/plans/2026-07-10-stage-4-1-tool-semantics-alignment.md`

- [ ] **Step 1：运行完整测试集**

Run: `pytest`

Expected: PASS。

- [ ] **Step 2：运行完整实验**

Run: `python run_experiment.py`

Expected: 成功生成实验输出；不要求任意 Agent 达到预设准确率阈值。

- [ ] **Step 3：进行数据与非泄漏人工核验**

Run: `python -c "from src.utils.json_loader import load_episodes; eps=load_episodes('data/episodes'); print(len(eps), sum(e['task_type']=='long_horizon_combination' for e in eps))"`

Expected: 常规加载数包含 64 条 Stage-4 regular episode，且含 16 条 long horizon；holdout 不被常规加载器递归引入。复核 `StreamingPatrolEnv` 不新增返回 `tool_policy` 或 `decision_expectation` 的接口。

- [ ] **Step 4：更新所有完成复选框并提交**

Run:

```bash
git add scripts/generate_stage4_episodes.py src/agents/stateseek_agent.py src/eval/evaluator.py run_experiment.py README.md tests docs/superpowers
git commit -m "feat: align stage 4 tool semantics and metrics"
```

Expected: 工作树仅保留用户原有的无关改动；本计划的所有步骤均为 `[x]`。
