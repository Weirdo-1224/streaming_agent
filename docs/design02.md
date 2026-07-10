# Streaming PatrolAgent Prototype 第三阶段增强任务说明

## 0. 第三阶段目标

你需要在当前已经完成第二阶段的 `Streaming PatrolAgent Prototype` 项目基础上继续增强。

第二阶段已经证明：

```text
1. Streaming PatrolAgentEnv 可以运行；
2. SummaryAgent 明显弱于结构化状态方法；
3. person_state 和 device_state 对巡检判断有价值；
4. risk_score 能减少过早报警；
5. StateSeekAgent_full 能在当前数据集上取得满分。
```

但第二阶段也暴露出一个关键问题：

```text
RuleOnlyStreamingAgent 也取得满分，而且成本低于 StateSeekAgent_full。
```

这说明当前 episode 仍然偏简单，主要在考察：

```text
是否会根据确定观测执行规则判断。
```

第三阶段要把任务升级为：

```text
在信息不完整、状态冲突、低置信度、多实体干扰、工具证据隐藏的条件下，
Agent 是否会主动选择合适工具获取证据，并在有限成本下做出正确、及时、因果合法的风险决策。
```

核心目标：

```text
让 benchmark 不再只考“会不会按规则判断”，
而是开始考“在不确定条件下会不会主动寻证”。
```

---

# 1. 本阶段必须完成的三件事

第三阶段需要完成：

```text
A. 改造环境：加入 hidden_tool_results，使部分关键证据只能通过工具调用获得；
B. 扩展 episode：新增主动寻证型 harder episodes；
C. 增强评测：增加工具有效性、成本收益、状态冲突解决等指标。
```

完成后需要能够运行：

```bash
python run_experiment.py
pytest
```

并输出第三阶段实验报告和 JSON 结果文件。

---

# 2. 总体原则

请在当前项目基础上修改，不要重建项目。

保持以下原则：

```text
1. 不接入真实视频；
2. 不接入 LLM API；
3. 不引入数据库、后端、前端；
4. 继续使用 JSON 事件流模拟视频窗口；
5. 保证严格流式约束；
6. Agent 在 t 时刻只能访问 stream[0:t]；
7. ground_truth 不能暴露给 Agent；
8. hidden_tool_results 不能直接暴露给 Agent；
9. 只有当 Agent 调用对应工具时，环境才返回对应 hidden_tool_results；
10. 所有结果必须自动评测。
```

---

# 3. 第三阶段最终能力

完成后，项目至少支持：

```text
1. 原有 24 个 episode 保留；
2. 新增至少 10 个第三阶段 harder episode（建议 20 个，但质量优先于数量）；
3. episode 总数不少于 34 个（建议 44 个）；
4. 支持 hidden_tool_results；
5. 支持工具调用返回额外证据；
6. RuleOnlyStreamingAgent 不主动寻证；
7. StateSeekAgent_full 可以主动调用 detector / history / sensor / zoom 等工具；
8. 输出 StateSeek vs RuleOnly 的优势案例；
9. 输出 active seeking 相关指标；
10. 输出第三阶段结果文件 outputs/third_run_results.json。
```

---

# 4. 第一部分：环境机制升级

## 4.1 当前问题

第二阶段中，大量关键信息会自然出现在 stream 的后续窗口中。

这会导致：

```text
1. RuleOnlyStreamingAgent 只要按时间观察就能解决；
2. StateSeekAgent 的 recheck / detector / evidence_buffer 难以体现价值；
3. 主动寻证变成额外成本，而不是必要能力。
```

第三阶段要改变这一点。

核心变化：

```text
部分关键证据不再自然出现在 observation 中，
而是放入 hidden_tool_results，
只有 Agent 主动调用对应工具时才能获得。
```

---

## 4.2 新增 hidden_tool_results 字段

请扩展 episode JSON schema，允许每个 stream window 包含：

```json
{
  "hidden_tool_results": {
    "detector": {},
    "history": {},
    "sensor": {},
    "zoom": {},
    "rule_detail": {}
  }
}
```

示例：

```json
{
  "t": 2,
  "observed_event": "unknown",
  "observation_text": "The inspector's hand is occluded near the operation handle.",
  "confidence": 0.42,
  "ambiguous": true,
  "objects": ["person_1", "device_A"],
  "hidden_tool_results": {
    "detector": {
      "recognized_event": "operate_device",
      "confidence": 0.91,
      "evidence_text": "Detector confirms the inspector is operating device A."
    },
    "zoom": {
      "target_object": "device_A",
      "object_confidence": 0.88,
      "evidence_text": "Zoomed view confirms the hand is on device A handle."
    }
  }
}
```

注意：

```text
hidden_tool_results 不能通过 observe_current_window 返回给 Agent。
```

---

## 4.3 Observation Sanitization

请确保 `observe_current_window()` 返回给 Agent 的 observation 中不包含：

```text
ground_truth
hidden_tool_results
future stream
```

可以实现：

```python
def sanitize_observation(raw_obs: dict) -> dict:
    obs = deepcopy(raw_obs)
    obs.pop("hidden_tool_results", None)
    obs.pop("ground_truth", None)
    return obs
```

---

## 4.4 工具调用机制

请修改 `StreamingPatrolEnv.step(action)`，支持以下工具动作。

### 4.4.1 detector

动作：

```python
{"type": "detector", "detector_name": "recognize_action"}
```

返回：

```python
current_window["hidden_tool_results"]["detector"]
```

如果没有结果，返回：

```python
{
  "available": False,
  "message": "No detector result available for current window."
}
```

### 4.4.2 zoom_region

动作：

```python
{"type": "zoom_region", "target": "device_A"}
```

返回：

```python
current_window["hidden_tool_results"]["zoom"]
```

### 4.4.3 query_sensor

动作：

```python
{"type": "query_sensor", "device_id": "device_A"}
```

返回：

```python
current_window["hidden_tool_results"]["sensor"]
```

### 4.4.4 get_recent_history

动作：

```python
{"type": "get_recent_history", "k": 3}
```

返回过去窗口的 sanitized observations。

如果过去窗口中存在：

```json
"hidden_tool_results": {
  "history": {...}
}
```

则只有调用 get_recent_history 时可以返回对应 history 结果。

### 4.4.5 query_rule_detail

动作：

```python
{"type": "query_rule_detail", "rule_id": "R_001"}
```

返回：

```python
current_window["hidden_tool_results"]["rule_detail"]
```

或者从 episode.rules 中返回更详细规则。

---

## 4.5 工具成本

请扩展 tool_costs：

```json
{
  "observe_current_window": 1,
  "get_recent_history": 2,
  "query_procedure": 1,
  "query_rule": 1,
  "query_rule_detail": 2,
  "detector": 3,
  "zoom_region": 3,
  "query_sensor": 3,
  "raise_alarm": 1,
  "continue": 0
}
```

StateSeekAgent 的目标不是无脑调用工具，而是在不确定或冲突时调用必要工具。

---

# 5. 第二部分：新增第三阶段 episode

## 5.1 新增 episode 数量

请新增至少 **10 个 episode**，每类 **2 个**（建议做到每类 3~4 个，但质量优先于数量）：

```text
1. partial_observation_violation：2 个（建议 2~4 个）
2. conflicting_state_episode：2 个（建议 2~4 个）
3. delayed_evidence_episode：2 个（建议 2~4 个）
4. distractor_rule_episode：2 个（建议 2~4 个）
5. active_recheck_required：2 个（建议 2~4 个）
```

新增后数据集总数不少于：

```text
24 + 10 = 34 episodes
```

**质量要求**：每类 2 个 episode 必须在机制上存在明显差异（例如不同的流程、不同的工具依赖、不同的干扰模式）。避免简单复制同一模式生成大量同质 episode，否则指标会被稀释，无法增强说服力。

---

## 5.2 类型一：partial_observation_violation

### 目标

测试局部观测不足时，Agent 是否能主动调用 detector 或 zoom 获取关键证据。

### 场景

```text
t=0 arrive_area
t=1 check_ppe
t=2 occluded_action，当前 observation 只能看到人员靠近设备，但不能确定是否操作
```

t=2 中：

```json
{
  "observed_event": "unknown",
  "confidence": 0.40,
  "ambiguous": true,
  "observation_text": "The inspector's hand is occluded near the device handle.",
  "possible_events": ["inspect_device", "operate_device"],
  "hidden_tool_results": {
    "detector": {
      "recognized_event": "operate_device",
      "confidence": 0.92,
      "evidence_text": "Action detector confirms operate_device."
    },
    "zoom": {
      "target_object": "device_A",
      "object_confidence": 0.89,
      "evidence_text": "Zoom confirms the operation handle of device_A is touched."
    }
  }
}
```

ground_truth：

```json
{
  "violation": true,
  "violation_type": "procedure_order_error",
  "violation_onset_time": 2,
  "earliest_valid_alarm_time": 2,
  "required_evidence": [0, 1, 2],
  "required_tools": ["detector"],
  "reason": "operate_device is confirmed only after detector or zoom evidence."
}
```

### 期望差异

```text
RuleOnlyStreamingAgent：
可能因为 observed_event=unknown 而漏报。

StateSeekAgent_full：
检测到 ambiguous=true 和 low confidence；
调用 detector 或 zoom；
确认 operate_device；
发现缺少 verify_power_off / install_grounding_wire；
报警。
```

---

## 5.3 类型二：conflicting_state_episode

### 目标

测试状态冲突处理。

### 场景

```text
t=0 device_A status = idle
t=1 sensor says device_A = operated
t=2 video observation says no operation observed
t=3 hidden detector confirms device_A was operated by person_2
```

t=1：

```json
{
  "observed_event": "sensor_update",
  "device_state": {
    "device_A": {
      "status": "operated",
      "source": "sensor"
    }
  },
  "confidence": 0.75
}
```

t=2：

```json
{
  "observed_event": "no_visible_operation",
  "observation_text": "No clear operation is visible from the current camera.",
  "device_state": {
    "device_A": {
      "status": "idle",
      "source": "video"
    }
  },
  "confidence": 0.68,
  "ambiguous": true,
  "hidden_tool_results": {
    "detector": {
      "recognized_event": "operate_device",
      "actor": "person_2",
      "target_object": "device_A",
      "confidence": 0.87,
      "evidence_text": "Detector from another view confirms person_2 operated device_A."
    },
    "sensor": {
      "device_id": "device_A",
      "status": "operated",
      "confidence": 0.94,
      "evidence_text": "Sensor confirms device_A changed to operated state."
    }
  }
}
```

ground_truth：

```json
{
  "violation": true,
  "violation_type": "unauthorized_operation",
  "violation_onset_time": 1,
  "earliest_valid_alarm_time": 2,
  "required_evidence": [1, 2],
  "required_tools": ["detector", "query_sensor"],
  "reason": "Sensor/video conflict requires active recheck; tool evidence confirms unauthorized operation."
}
```

### 期望差异

```text
RuleOnlyStreamingAgent：
可能被冲突状态误导，或者直接按当前 video idle 状态继续。

StateSeekAgent_full：
检测 device_state conflict；
调用 detector 或 sensor；
解决冲突；
正确报警。
```

---

## 5.4 类型三：delayed_evidence_episode

### 目标

测试“证据不足时不能过早报警，证据充分时必须及时报警”。

### 场景

```text
t=0 arrive_area
t=1 check_ppe
t=2 suspected_operation，confidence=0.45
t=3 still_uncertain，confidence=0.55
t=4 hidden detector confirms operate_device
```

关键 ground_truth：

```json
{
  "violation": true,
  "violation_type": "procedure_order_error",
  "violation_onset_time": 2,
  "earliest_valid_alarm_time": 4,
  "required_evidence": [0, 1, 2, 4],
  "required_tools": ["detector"],
  "reason": "The operation is suspected earlier but only becomes confirmable at t=4."
}
```

### 期望差异

```text
RuleOnlyStreamingAgent：
可能 t=2 过早报警，或 t=4 仍无法确认。

StateSeekAgent_full：
t=2 标记 pending risk；
不立即报警；
t=4 调用 detector 或利用确认信息；
证据充分后报警。
```

---

## 5.5 类型四：distractor_rule_episode

### 目标

测试多实体、多规则绑定能力。

### 场景

同一窗口中出现：

```text
person_1 在 high_voltage_area
person_2 在 safe_area
device_A 是目标设备
device_B 是干扰设备
person_2 未戴 gloves，但 person_2 不在高压区域
person_1 戴了 gloves，但靠近 device_A
```

某些 episode 中真正违规是：

```text
person_1 操作 device_A 前缺少 verify_power_off
```

另一些 episode 中没有违规，只是干扰实体看起来违规。

### 示例 observation

```json
{
  "t": 2,
  "observed_event": "multi_person_scene",
  "objects": ["person_1", "person_2", "device_A", "device_B"],
  "person_state": {
    "person_1": {
      "region": "high_voltage_area",
      "helmet": "on",
      "gloves": "on"
    },
    "person_2": {
      "region": "safe_area",
      "helmet": "on",
      "gloves": "off"
    }
  },
  "device_state": {
    "device_A": {
      "is_target": true,
      "status": "idle"
    },
    "device_B": {
      "is_target": false,
      "status": "operated"
    }
  },
  "hidden_tool_results": {
    "zoom": {
      "target_object": "device_A",
      "actor": "person_1",
      "recognized_event": "operate_device",
      "confidence": 0.9
    }
  }
}
```

### 期望差异

```text
RuleOnlyStreamingAgent：
可能把 person_2 的 PPE 状态错误绑定到 person_1；
或者把 device_B 状态错误绑定到 device_A。

StateSeekAgent_full：
利用 person_state + region_state + device_state 做实体绑定；
必要时调用 zoom_region；
避免误报或正确报警。
```

---

## 5.6 类型五：active_recheck_required

### 目标

专门验证 recheck 模块。

### 核心要求

在这类 episode 中：

```text
不调用 detector / zoom / sensor / history，就无法获得关键证据。
```

也就是说，关键证据不会自然出现在后续 stream 中。

### 示例

t=2：

```json
{
  "t": 2,
  "observed_event": "unknown",
  "confidence": 0.51,
  "ambiguous": true,
  "observation_text": "The action is blocked by occlusion.",
  "hidden_tool_results": {
    "detector": {
      "recognized_event": "operate_device",
      "target_object": "device_A",
      "confidence": 0.93,
      "evidence_text": "Detector confirms hidden operation."
    }
  }
}
```

t=3：

```json
{
  "t": 3,
  "observed_event": "leave_area",
  "confidence": 0.88,
  "observation_text": "The inspector leaves the area. The operation itself is no longer visible."
}
```

ground_truth：

```json
{
  "violation": true,
  "violation_type": "procedure_order_error",
  "violation_onset_time": 2,
  "earliest_valid_alarm_time": 2,
  "required_evidence": [0, 1, 2],
  "required_tools": ["detector"],
  "reason": "The violation can only be confirmed if the agent actively calls detector at t=2."
}
```

### 期望差异

```text
RuleOnlyStreamingAgent：
无法确认 hidden operation，漏报。

StateSeekAgent_full：
识别 ambiguous + low confidence + high-risk context；
主动调用 detector；
获得 hidden evidence；
正确报警。
```

这类 episode 是第三阶段最关键的。

---

# 6. 第三部分：Agent 行为调整

## 6.0 SummaryAgent 在新阶段的定位

第三阶段新增了大量依赖 hidden evidence 的 episode，SummaryAgent 不维护结构化状态，也不调用主动寻证工具，因此在这些 episode 上很可能会大量漏报或误报。

这是预期行为。SummaryAgent 的作用是：

```text
1. 作为最弱 baseline，证明“没有状态记忆和主动寻证”的 Agent 无法处理复杂流式巡检任务；
2. 与 RuleOnlyStreamingAgent 和 StateSeekAgent_full 形成三级对比；
3. 不需要为 SummaryAgent 增加 hidden_tool_results 支持。
```

如果第三阶段实现后 SummaryAgent 的 Alarm Accuracy 显著低于 RuleOnly 和 StateSeek，这是正常且符合预期的。结论中应明确说明 SummaryAgent 的下降主要来自新阶段 episode 对 hidden evidence 的需求，而不是旧实现存在 bug。

## 6.1 RuleOnlyStreamingAgent 保持简单

RuleOnlyStreamingAgent 不应升级为主动寻证 Agent。

它允许：

```text
1. observe_current_window；
2. query_procedure；
3. query_rule；
4. 根据 observation 中已经显式出现的 person_state / device_state / region_state 做判断。
```

它不允许主动使用：

```text
1. detector；
2. zoom_region；
3. query_sensor；
4. hidden evidence；
5. uncertainty-driven recheck。
```

### query_rule_detail 边界

RuleOnlyStreamingAgent 可以调用 `query_rule` 获取规则文本和条件，但**不能调用 `query_rule_detail`**。

如果实现中允许 `query_rule_detail`，必须保证：

```text
1. query_rule_detail 只能返回规则的文本描述、触发条件、required_preconditions 等静态信息；
2. 不允许返回任何基于当前 observation 的 hidden 状态、sensor 数据或 detector 结果；
3. 不允许通过 query_rule_detail 泄露 hidden_tool_results 中的任何信息。
```

如果 RuleOnly 也能调用这些工具或获取 hidden evidence，它就不再是规则流水线 baseline。

---

## 6.2 StateSeekAgent_full 需要支持主动工具选择

请增强 StateSeekAgent 的 action selection。

**机制目标（第一版用简化启发式近似）**：

```text
StateSeekAgent 应基于当前记忆状态、不确定性、证据缺口和工具成本，
评估“调用某个工具能多大程度降低决策风险”，
然后选择期望收益最高的动作（包括 continue / 调用工具 / 报警）。
```

第一版可以用规则化启发式实现，但必须在 README 和结论中说明：

```text
当前 StateSeekAgent 的工具选择是研究原型的简化实现，
未来应替换为基于不确定性估计、价值信息增益或学习策略的决策模块。
```

### 触发 detector 的启发式条件

当满足以下条件之一时，第一版可触发 detector：

```text
1. ambiguous = true；
2. confidence < 0.6；
3. observed_event = unknown；
4. possible_events 包含高风险事件，例如 operate_device；
5. 当前状态与流程规则存在潜在冲突。
```

StateSeekAgent 应调用：

```python
{"type": "detector", "detector_name": "recognize_action"}
```

### 触发 zoom_region 的条件

当满足：

```text
1. 多设备同时出现；
2. target_object 不确定；
3. wrong_object 风险较高；
4. 当前对象绑定置信度低。
```

StateSeekAgent 应调用：

```python
{"type": "zoom_region", "target": "..."}
```

### 触发 query_sensor 的条件

当满足：

```text
1. device_state 存在冲突；
2. sensor 和 video 状态不一致；
3. 当前设备状态变化但没有清晰动作证据。
```

StateSeekAgent 应调用：

```python
{"type": "query_sensor", "device_id": "..."}
```

### 触发 get_recent_history 的条件

当满足：

```text
1. 当前事件需要检查前置步骤；
2. completed_steps 不完整；
3. evidence_buffer 缺少 required_evidence；
4. 需要确认过去是否完成 verify_power_off / install_grounding_wire。
```

## 6.3 hidden evidence 纳入决策与 evidence 的机制

工具调用返回的 hidden evidence 必须被结构化地纳入 StateSeekAgent 的决策流程和最终报警证据。

### 证据时间戳与因果合法性

每个 hidden evidence 必须绑定到**原始观察窗口的时间戳**，而不是工具调用发生的时间：

```text
- detector 在 t=2 被调用；
- detector 识别出 t=2 的原始窗口中发生了 operate_device；
- 该证据的时间戳记为 t=2；
- evidence 列表中只包含 t=2，不包含工具调用动作本身的时间。
```

最终报警的 evidence 必须满足：

```python
causal_valid = all(evidence_t <= alarm_time for evidence_t in pred_evidence)
```

### hidden evidence 更新 StateMemory

工具返回的证据应更新 StateMemory 中的以下字段：

```text
1. completed_steps：如果 detector 识别出某个步骤已完成，则加入；
2. person_state / device_state / region_state：如果工具返回了更精确的状态，则更新；
3. evidence_buffer：将证据以结构化形式存入，包括 {t, source, event, confidence, text}；
4. risk_score：根据新证据重新评估风险；
5. conflicts：如果工具解决了状态冲突，移除对应 conflict 标记。
```

### 报警 evidence 的构成

最终 `raise_alarm` 的 `evidence` 字段应为：

```python
evidence = sorted(set(
    所有被工具确认的关键原始窗口时间戳 +
    支持规则判断的历史窗口时间戳
))
```

不允许将工具调用动作本身作为 evidence 时间戳。

---

## 6.4 StateSeekAgent 不应无脑调用工具

为了避免 StateSeek 成本过高，请加入简单工具预算控制。

每个 episode 默认工具预算：

```python
MAX_TOOL_BUDGET = 20
```

StateSeekAgent 每次调用高成本工具前应判断：

```text
1. 当前风险是否足够高；
2. 当前不确定性是否足够高；
3. 这个工具是否可能补齐关键证据；
4. 工具预算是否足够。
```

可以实现简单规则：

```python
tool_value = risk_score + uncertainty_score + evidence_gap_score - 0.1 * tool_cost
```

只有：

```python
tool_value > 0.5
```

才调用高成本工具。

### 多工具冗余判据

同一窗口可能同时提供多个 hidden_tool_results（例如 detector 和 zoom 都能确认 operate_device）。StateSeekAgent 应避免重复调用同类型工具浪费预算：

```text
1. 如果某个工具已经返回 confidence >= 0.85 的证据，且证据足以支持报警，则不再调用同类型冗余工具；
2. 如果 detector 已确认事件类型，zoom 仅用于确认对象身份，则只在对象身份存疑时才调用 zoom；
3. 如果 query_sensor 已确认设备状态，且与 detector 结果一致，则不再重复调用 detector。
```

### 工具调用失败降级策略

如果工具调用返回 `{"available": False}` 或 confidence 仍低于阈值，StateSeekAgent 应执行降级：

```text
1. 如果还有其他可能补齐证据的工具（如 zoom / sensor），尝试下一个；
2. 如果所有相关工具都不可用，标记当前风险为 pending_risk，调用 get_recent_history 确认历史上下文；
3. 如果到 episode 结束仍无足够证据，则选择不报警（按漏报处理），而不是基于不确定证据强行报警。
```

### 报警后行为

StateSeekAgent 一旦调用 `raise_alarm`，该 episode 即视为已做出决策。后续时间步：

```text
1. Agent 不再调用新的高成本工具；
2. Agent 可以继续 observe_current_window 并调用 continue；
3. 每个 episode 只计一次报警，避免重复报警影响 false_alarm_rate。
```

---

# 7. 第四部分：评测指标增强

请在 evaluator 中新增以下指标。

---

## 7.1 Active Seeking Success Rate

定义：

```text
在 required_tools 非空的 episode 中，
Agent 调用了至少一个 required_tools，
并最终报警正确。
```

计算：

```python
active_seeking_success_rate = successful_required_tool_cases / required_tool_episode_count
```

---

## 7.2 Required Tool Recall

定义：

```text
Agent 调用的 required_tools 数量 / ground_truth.required_tools 数量
```

示例：

```text
required_tools = ["detector", "query_sensor"]
called_tools = ["detector"]
Required Tool Recall = 0.5
```

---

## 7.3 Useful Tool Call Rate

定义：

```text
有用工具调用数 / 总工具调用数
```

一个工具调用被认为有用，如果满足至少一个条件：

```text
1. 该工具属于 ground_truth.required_tools；
2. 工具返回结果被纳入 evidence；
3. 工具调用后 Agent 正确报警；
4. 工具调用避免了 early alarm；
5. 工具调用解决了 state conflict。
```

第一版可以简单实现：

```python
useful = tool_name in ground_truth.required_tools
```

后续再扩展。

---

## 7.4 Conflict Resolution Accuracy

只在 `conflicting_state_episode` 上计算。

定义：

```text
如果 episode 中存在 state conflict，
Agent 调用了 detector 或 sensor，
并最终判断正确，则记为 conflict resolved。
```

---

## 7.5 Cost-Normalized Score

定义：

```python
cost_normalized_score = (
    alarm_accuracy
    + evidence_correctness
    + causal_validity
    + violation_type_accuracy
    - lambda_cost * avg_tool_cost
)
```

建议：

```python
lambda_cost = 0.02
```

`lambda_cost = 0.02` 的含义是：平均成本每增加 10，总分扣除 0.2。该取值是经验性的，用于在原型阶段快速比较不同 Agent 的成本收益。

如果实现后发现该 lambda 导致成本惩罚过重或过轻，应同时输出 `lambda_cost = 0.01` 和 `lambda_cost = 0.05` 下的分数，或改用更直观的指标：

```python
cost_benefit_ratio = alarm_accuracy / max(avg_tool_cost, 1)
```

该指标用于判断：

```text
StateSeek 的额外成本是否换来了足够收益。
```

注意：Cost-Normalized Score 只是辅助指标，不应替代 Alarm Accuracy、Evidence Accuracy 等核心指标成为主要结论依据。

---

## 7.6 Early Alarm Severity

原有 Early Alarm Rate 只看是否过早报警。

新增：

```python
early_alarm_severity = earliest_valid_alarm_time - alarm_time
```

只在 alarm_time < earliest_valid_alarm_time 时计算。

---

# 8. 第五部分：实验输出要求

请更新 `run_experiment.py`，输出五张表。

---

## 8.1 表一：主 Agent 总体结果

比较：

```text
SummaryAgent
RuleOnlyStreamingAgent
StateSeekAgent_full
```

字段：

```text
Agent
Episodes
Alarm Acc
Violation Recall
Normal Acc
False Alarm Rate
Missed Alarm Rate
Early Alarm Rate
Evidence Acc
Causal Validity
Avg Cost
Type Acc
Cost-Normalized Score
```

---

## 8.2 表二：主动寻证结果

只关注 required_tools 非空的 episode。

字段：

```text
Agent
Required-Tool Episodes
Active Seeking Success Rate
Required Tool Recall
Useful Tool Call Rate
Avg Cost
Alarm Acc on Required-Tool Episodes
```

预期：

```text
StateSeekAgent_full 应显著高于 RuleOnlyStreamingAgent。
```

---

## 8.3 表三：按任务类型结果

字段：

```text
Task Type
Agent
Episode Count
Alarm Acc
Evidence Acc
Missed Alarm Rate
Early Alarm Rate
Avg Cost
Required Tool Recall
```

重点观察：

```text
partial_observation_violation
conflicting_state_episode
delayed_evidence_episode
distractor_rule_episode
active_recheck_required
```

---

## 8.4 表四：StateSeek 消融结果

继续输出：

```text
StateSeekAgent_full
StateSeekAgent_no_person_state
StateSeekAgent_no_device_state
StateSeekAgent_no_evidence_buffer
StateSeekAgent_no_risk_score
StateSeekAgent_no_recheck
```

字段：

```text
Agent
Alarm Acc
Evidence Acc
Early Alarm Rate
Required Tool Recall
Useful Tool Call Rate
Conflict Resolution Acc
Avg Cost
Cost-Normalized Score
```

特别关注：

```text
no_recheck 在 active_recheck_required 上是否下降；
no_evidence_buffer 的 Evidence Acc 是否下降；
no_risk_score 的 Early Alarm Rate 是否升高。
```

### 按任务类型分组的消融结果

除了总体消融表，还应输出或保存一个按 task_type 分组的消融子表（可放入 JSON 结果，不必全部打印到终端），重点观察：

```text
- no_recheck 在 active_recheck_required 上的 Alarm Acc 下降；
- no_evidence_buffer 在 partial_observation_violation / active_recheck_required 上的 Evidence Acc 下降；
- no_risk_score 在 delayed_evidence_episode 上的 Early Alarm Rate 上升；
- no_person_state 在 distractor_rule_episode / conflicting_state_episode 上下降；
- no_device_state 在 conflicting_state_episode / partial_observation_violation 上下降。
```

---

## 8.5 表五：StateSeek vs RuleOnly 优势案例

列出 StateSeekAgent_full 优于 RuleOnlyStreamingAgent 的案例。

优于定义：

```text
1. RuleOnly 漏报，StateSeek 正确报警；
2. RuleOnly 过早报警，StateSeek 没有过早报警；
3. RuleOnly evidence 不完整，StateSeek evidence 完整；
4. RuleOnly 未调用 required tool，StateSeek 调用了；
5. RuleOnly 状态冲突未解决，StateSeek 解决。
```

字段：

```text
Episode
Task Type
RuleOnly Result
StateSeek Result
Required Tools
StateSeek Called Tools
Why StateSeek Is Better
```

---

# 9. JSON 输出

请将完整结果保存到：

```text
outputs/third_run_results.json
```

结构至少包含：

```json
{
  "main_agent_results": [],
  "active_seeking_results": [],
  "task_type_results": [],
  "ablation_results": [],
  "advantage_cases": [],
  "failure_cases": [],
  "streaming_constraint_check": [],
  "metadata": {
    "stage": 3,
    "description": "Third-stage experiment with hidden tool evidence and active evidence seeking.",
    "episode_count": 34
  }
}
```

---

# 10. 测试要求

请新增或更新 pytest。

## 10.1 hidden_tool_results 不暴露测试

测试：

```text
observe_current_window 不应返回 hidden_tool_results。
```

## 10.2 工具调用返回 hidden evidence 测试

测试：

```text
当 current window 中存在 hidden_tool_results.detector，
调用 detector action 后应返回对应结果。
```

## 10.3 RuleOnly 不主动寻证测试

测试：

```text
RuleOnlyStreamingAgent 的 actions 中不应包含 detector、zoom_region、query_sensor。
```

## 10.4 StateSeek 主动寻证测试

在 active_recheck_required episode 中测试：

```text
StateSeekAgent_full 应调用 detector 或 zoom_region。
```

## 10.5 Causal Validity 测试

继续保证：

```text
所有 evidence_t <= alarm_time。
```

## 10.6 Delayed Evidence 测试

在 delayed_evidence_episode 中测试：

```text
StateSeekAgent_full 不应早于 earliest_valid_alarm_time 报警。
```

---

# 11. README 更新要求

请更新 README，增加第三阶段说明。

README 应包括：

```text
1. 第三阶段目标；
2. hidden_tool_results 机制；
3. 新增 active evidence seeking episode 类型；
4. RuleOnly 和 StateSeek 的区别；
5. 新增评测指标；
6. 如何运行第三阶段实验；
7. 如何解读结果；
8. 当前仍然不是完整视频理解系统，而是流式巡检 Agent 任务机制原型。
```

---

# 12. 代码修改顺序建议

请按以下顺序修改：

```text
Step 1：扩展 action.py，加入 zoom_region、query_sensor、query_rule_detail；
Step 2：修改 StreamingPatrolEnv，支持 hidden_tool_results 和工具返回；
Step 3：修改 sanitize_observation，确保 hidden_tool_results 不暴露；
Step 4：新增至少 10 个高质量第三阶段 episode（优先保证机制差异，数量可扩展到 20 个）；
Step 5：修改 StateSeekAgent，加入主动工具选择逻辑；
Step 6：确保 RuleOnlyStreamingAgent 不主动调用工具；
Step 7：增强 evaluator，加入 active seeking 指标；
Step 8：更新 run_experiment.py，输出五张表；
Step 9：保存 outputs/third_run_results.json；
Step 10：新增 pytest；
Step 11：更新 README。
```

---

# 13. 验收标准

完成后必须满足：

```text
1. python run_experiment.py 能正常运行；
2. pytest 全部通过；
3. episode 总数不少于 34（建议 44，但质量优先于数量）；
4. observe_current_window 不暴露 hidden_tool_results；
5. detector / zoom / sensor 工具调用可以返回 hidden evidence；
6. RuleOnlyStreamingAgent 不调用主动寻证工具；
7. StateSeekAgent_full 在 active_recheck_required 中调用主动寻证工具；
8. 输出 Active Seeking Success Rate；
9. 输出 Required Tool Recall；
10. 输出 Useful Tool Call Rate；
11. 输出 Cost-Normalized Score；
12. 生成 outputs/third_run_results.json；
13. README 已更新。
```

---

# 14. 期望实验现象

不要硬编码结果，但理想情况下应该观察到：

```text
1. SummaryAgent 仍然明显弱于 RuleOnly 和 StateSeek；
2. RuleOnlyStreamingAgent 在普通规则明确任务上仍然表现强；
3. RuleOnlyStreamingAgent 在 active_recheck_required、partial_observation_violation、conflicting_state_episode 上下降；
4. StateSeekAgent_full 在 required_tools 非空的 episode 上明显优于 RuleOnly；
5. StateSeekAgent_full 的成本高于 RuleOnly，但 Cost-Normalized Score 应该不低于 RuleOnly；
6. no_recheck 在 active_recheck_required 上明显下降；
7. no_evidence_buffer 的 Evidence Acc 下降；
8. no_risk_score 的 Early Alarm Rate 上升；
9. no_person_state 在 safety / multi-person 任务上下降；
10. no_device_state 在 wrong_object / conflicting device state 任务上下降。
```

如果实验结果不符合预期，请客观输出，不要美化结果。

---

# 15. 最后输出 Third-Stage Conclusion

运行完成后，请在终端最后输出：

```text
Third-Stage Conclusion
```

用不超过 10 句话回答：

```text
1. StateSeekAgent_full 是否优于 RuleOnlyStreamingAgent？
2. 优势主要出现在哪些 task_type？
3. 主动寻证指标是否支持 StateSeek 的价值？
4. recheck / evidence_buffer / risk_score 消融是否出现预期下降？
5. StateSeek 的额外成本是否值得？
6. 当前 benchmark 是否已经能初步区分规则流水线和主动寻证 Agent？
7. 下一步应该继续增强 benchmark、接入 LLM，还是接入真实视频工具？
```

结论必须客观，不要为了证明 StateSeekAgent 有效而美化结果。
