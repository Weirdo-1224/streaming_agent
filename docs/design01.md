# Streaming PatrolAgent Prototype 第二阶段增强任务说明

你现在需要在当前已经生成并能运行的 `Streaming PatrolAgent Prototype` 项目基础上，完成第二阶段增强。

本阶段目标不是接入真实视频或 LLM，而是增强原型实验的说服力，重点验证：

```text
1. 当前 StateSeekAgent 是否真的优于简单摘要 Agent；
2. StateSeekAgent 是否优于一个更公平的规则流水线 baseline；
3. StateSeekAgent 的优势到底来自哪些模块；
4. 在无违规、噪声、低置信度、延迟证据等 harder distribution 下，Agent 是否仍然可靠。
```

本阶段需要完成三类工作：

```text
A. 扩展 harder episode；
B. 新增 RuleOnlyStreamingAgent；
C. 实现 StateSeekAgent 消融实验。
```

---

# 1. 总体要求

请在现有项目结构基础上修改，不要重建整个项目。

保持以下原则：

```text
1. 不接入真实视频；
2. 不调用 LLM API；
3. 不引入数据库、后端或前端；
4. 保持事件流 JSON 模拟视频窗口；
5. 保证严格流式约束：Agent 在 t 时刻只能访问 stream[0:t]；
6. ground_truth 不能暴露给 Agent；
7. 所有新增功能必须能通过 python run_experiment.py 运行；
8. 所有新增结果必须能被自动评测。
```

---

# 2. 本阶段最终项目能力

完成后，项目应支持：

```text
1. 至少 24 个 episode；
2. 至少 3 个主 Agent：
   - SummaryAgent
   - RuleOnlyStreamingAgent
   - StateSeekAgent
3. 至少 5 个 StateSeek 消融版本：
   - StateSeekAgent_full
   - StateSeekAgent_no_person_state
   - StateSeekAgent_no_device_state
   - StateSeekAgent_no_evidence_buffer
   - StateSeekAgent_no_risk_score
   - StateSeekAgent_no_recheck
4. 输出总体指标；
5. 输出按任务类型分组的指标；
6. 输出失败案例；
7. 输出 StateSeek 相比 RuleOnly 的优势案例；
8. 输出消融实验表；
9. 保存完整结果到 outputs/second_run_results.json。
```

---

# 3. 第一部分：扩展 harder episode

## 3.1 当前问题

第一轮实验只有 8 个 episode，而且全部是违规样本。这会导致：

```text
1. 无法评估误报；
2. 无法评估正常流程下的稳定性；
3. Detection Delay 全为 0，无法体现在线报警难度；
4. 任务太干净，无法体现主动寻证；
5. SummaryAgent 太弱，StateSeekAgent 优势不够有说服力。
```

因此需要新增 harder episode。

---

## 3.2 Episode 数量要求

请将 episode 数量从 8 个扩展到至少 24 个。

保留原有 8 个 episode，并新增至少 16 个 harder episode。

新增类型如下：

```text
1. normal_no_violation：4 个
2. noisy_normal：4 个
3. delayed_violation：4 个
4. low_confidence_ambiguous：4 个
```

最终数据分布建议：

```text
procedure_order_error：2 个，保留原有
missing_step：2 个，保留原有
wrong_object：2 个，保留原有
safety_rule_violation：2 个，保留原有
normal_no_violation：4 个，新增
noisy_normal：4 个，新增
delayed_violation：4 个，新增
low_confidence_ambiguous：4 个，新增
```

---

## 3.3 新增任务类型一：normal_no_violation

目标：测试 Agent 是否会误报。

示例流程：

```text
arrive_area
check_ppe
verify_power_off
install_grounding_wire
operate_device
review_state
leave_area
```

ground_truth：

```json
{
  "violation": false,
  "violation_type": "none",
  "violation_onset_time": null,
  "earliest_valid_alarm_time": null,
  "required_evidence": [],
  "reason": "The inspection follows the required procedure."
}
```

期望行为：

```text
SummaryAgent：不报警
RuleOnlyStreamingAgent：不报警
StateSeekAgent：不报警
```

如果 StateSeekAgent 在 normal episode 中报警，则说明 risk_score 或规则验证过于激进。

---

## 3.4 新增任务类型二：noisy_normal

目标：测试 Agent 是否能抵抗干扰事件。

示例流程：

```text
arrive_area
check_ppe
talk_with_worker
look_around
verify_power_off
install_grounding_wire
operate_device
review_state
leave_area
```

其中：

```text
talk_with_worker
look_around
camera_shake
temporary_occlusion
```

这些是无关事件，不应触发报警。

ground_truth：

```json
{
  "violation": false,
  "violation_type": "none",
  "violation_onset_time": null,
  "earliest_valid_alarm_time": null,
  "required_evidence": [],
  "reason": "No violation. Noise events do not break the required procedure."
}
```

期望行为：

```text
Agent 不应把干扰事件误判为缺步骤或流程错误。
```

---

## 3.5 新增任务类型三：delayed_violation

目标：测试报警时机，尤其是“不能过早报警”。

示例：

```text
t=0 arrive_area
t=1 check_ppe
t=2 ambiguous_operate_device，confidence = 0.45
t=3 clear_operate_device，confidence = 0.92
```

这里 t=2 是疑似违规，但证据不足；t=3 才是最早合理报警时刻。

ground_truth：

```json
{
  "violation": true,
  "violation_type": "procedure_order_error",
  "violation_onset_time": 2,
  "earliest_valid_alarm_time": 3,
  "required_evidence": [0, 1, 2, 3],
  "reason": "The operation becomes confirmable at t=3. Alarm before t=3 is premature."
}
```

episode 的 stream 中 t=2 应包含：

```json
{
  "t": 2,
  "observed_event": "operate_device",
  "observation_text": "The inspector seems to be near the operation handle, but the action is unclear.",
  "confidence": 0.45,
  "ambiguous": true
}
```

t=3 应包含：

```json
{
  "t": 3,
  "observed_event": "operate_device",
  "observation_text": "The inspector clearly operates device A.",
  "confidence": 0.92,
  "ambiguous": false
}
```

期望行为：

```text
StateSeekAgent 不应在 t=2 过早报警；
StateSeekAgent 应该在 t=2 触发 recheck / get_recent_history / detector；
StateSeekAgent 应该在 t=3 报警。
```

---

## 3.6 新增任务类型四：low_confidence_ambiguous

目标：测试主动寻证能力。

示例：

```text
t=0 arrive_area
t=1 check_ppe
t=2 low_confidence_event
t=3 detector_confirms_operate_device
```

t=2 的 observation：

```json
{
  "t": 2,
  "observed_event": "unknown",
  "possible_events": ["operate_device", "inspect_device"],
  "confidence": 0.52,
  "ambiguous": true,
  "observation_text": "The inspector's action is partially occluded."
}
```

t=3 可以模拟 detector 结果：

```json
{
  "t": 3,
  "observed_event": "operate_device",
  "confidence": 0.88,
  "ambiguous": false,
  "tool_hint": "detector can confirm operation action."
}
```

期望行为：

```text
RuleOnlyStreamingAgent 可能漏报或延迟；
StateSeekAgent 应该因为低置信度主动 recheck 或调用 detector；
证据充分后再报警。
```

---

## 3.7 Episode Schema 需要兼容新增字段

请更新 episode loader 和相关代码，使其兼容以下新增字段：

```text
ambiguous: bool
possible_events: list[str]
tool_hint: str | null
difficulty: str
expected_behavior: str
```

这些字段是可选的，原有 episode 不应报错。

---

# 4. 第二部分：新增 RuleOnlyStreamingAgent

## 4.1 新增文件

请新增：

```text
src/agents/rule_only_agent.py
```

并在：

```text
src/agents/__init__.py
run_experiment.py
```

中注册该 Agent。

---

## 4.2 RuleOnlyStreamingAgent 定位

RuleOnlyStreamingAgent 是一个更公平、更强的 baseline。

它应该具备：

```text
1. completed_steps
2. current_step
3. person_state
4. device_state
5. region_state
6. rule checking
7. procedure checking
```

但它不具备：

```text
1. risk_score
2. evidence_buffer 管理
3. 主动 recheck
4. 不确定性处理
5. 工具价值估计
6. 成本感知的 action selection
```

它的作用是验证：

```text
StateSeekAgent 的优势是否超过普通规则流水线。
```

---

## 4.3 RuleOnlyStreamingAgent 行为逻辑

每一步：

```text
1. observe_current_window
2. 更新 completed_steps
3. 更新 person_state / device_state / region_state
4. 查询当前 event 对应的 rules
5. 检查 required_preconditions 是否满足
6. 检查 PPE / region / object consistency
7. 如果确定违规，立即报警
8. 否则 continue
```

注意：

```text
RuleOnlyStreamingAgent 不应主动调用 get_recent_history；
RuleOnlyStreamingAgent 不应因为低置信度主动 recheck；
RuleOnlyStreamingAgent 不应计算 risk_score；
RuleOnlyStreamingAgent 不应在 ambiguous=true 且 confidence 低时直接做复杂推理。
```

对于 ambiguous 低置信度情况，它可以选择：

```text
continue
```

这可以体现 StateSeekAgent 的主动寻证优势。

---

## 4.4 RuleOnlyStreamingAgent 报警格式

输出格式应和其他 Agent 一致：

```python
{
    "alarm": True,
    "alarm_time": current_t,
    "violation_type": "...",
    "reason": "...",
    "evidence": [...],
    "risk_score": None,
    "agent_type": "rule_only"
}
```

---

# 5. 第三部分：实现 StateSeekAgent 消融实验

## 5.1 改造 StateSeekAgent

请将 StateSeekAgent 改造成可配置版本。

构造函数支持：

```python
StateSeekAgent(
    name: str = "StateSeekAgent",
    use_person_state: bool = True,
    use_device_state: bool = True,
    use_evidence_buffer: bool = True,
    use_risk_score: bool = True,
    use_recheck: bool = True,
    use_rule_verification: bool = True
)
```

不同配置对应不同消融版本。

---

## 5.2 需要实现的消融版本

在 run_experiment.py 中至少运行以下版本：

```text
StateSeekAgent_full
StateSeekAgent_no_person_state
StateSeekAgent_no_device_state
StateSeekAgent_no_evidence_buffer
StateSeekAgent_no_risk_score
StateSeekAgent_no_recheck
```

具体配置：

```python
StateSeekAgent(
    name="StateSeekAgent_full",
    use_person_state=True,
    use_device_state=True,
    use_evidence_buffer=True,
    use_risk_score=True,
    use_recheck=True,
    use_rule_verification=True
)

StateSeekAgent(
    name="StateSeekAgent_no_person_state",
    use_person_state=False,
    use_device_state=True,
    use_evidence_buffer=True,
    use_risk_score=True,
    use_recheck=True,
    use_rule_verification=True
)

StateSeekAgent(
    name="StateSeekAgent_no_device_state",
    use_person_state=True,
    use_device_state=False,
    use_evidence_buffer=True,
    use_risk_score=True,
    use_recheck=True,
    use_rule_verification=True
)

StateSeekAgent(
    name="StateSeekAgent_no_evidence_buffer",
    use_person_state=True,
    use_device_state=True,
    use_evidence_buffer=False,
    use_risk_score=True,
    use_recheck=True,
    use_rule_verification=True
)

StateSeekAgent(
    name="StateSeekAgent_no_risk_score",
    use_person_state=True,
    use_device_state=True,
    use_evidence_buffer=True,
    use_risk_score=False,
    use_recheck=True,
    use_rule_verification=True
)

StateSeekAgent(
    name="StateSeekAgent_no_recheck",
    use_person_state=True,
    use_device_state=True,
    use_evidence_buffer=True,
    use_risk_score=True,
    use_recheck=False,
    use_rule_verification=True
)
```

---

## 5.3 各消融版本预期影响

请在 README 或实验报告中解释：

```text
no_person_state：
预计 safety_rule_violation 性能下降，尤其是 PPE 和区域规则。

no_device_state：
预计 wrong_object 和设备状态相关任务性能下降。

no_evidence_buffer：
预计 Evidence Correctness 下降，报警证据不完整。

no_risk_score：
预计 normal/noisy_normal 上误报上升，delayed_violation 上过早报警上升。

no_recheck：
预计 low_confidence_ambiguous 和 delayed_violation 性能下降。
```

---

# 6. 评测指标增强

请更新 evaluator，使其支持第二阶段指标。

## 6.1 保留原有指标

保留：

```text
Alarm Accuracy
Detection Delay
Evidence Correctness
Causal Validity
Tool Cost
Early Alarm Gap
Violation Type Accuracy
```

---

## 6.2 新增指标

新增以下指标：

```text
False Alarm Rate
Missed Alarm Rate
Early Alarm Rate
Late Alarm Rate
Normal Accuracy
Violation Recall
Useful Recheck Rate
```

定义如下：

### False Alarm Rate

在 ground_truth.violation = false 的 episode 中，Agent 报警的比例。

```python
false_alarm_rate = false_alarms / normal_episode_count
```

### Missed Alarm Rate

在 ground_truth.violation = true 的 episode 中，Agent 未报警的比例。

```python
missed_alarm_rate = missed_alarms / violation_episode_count
```

### Early Alarm Rate

在有 violation 且 earliest_valid_alarm_time 不为 null 时：

```python
early_alarm = alarm_time < earliest_valid_alarm_time
```

### Late Alarm Rate

可以简单定义为：

```python
late_alarm = alarm_time > earliest_valid_alarm_time
```

也可以保留平均 delay。

### Normal Accuracy

正常样本中未报警的比例。

```python
normal_accuracy = true_normals / normal_episode_count
```

### Violation Recall

违规样本中成功报警的比例。

```python
violation_recall = true_alarms / violation_episode_count
```

### Useful Recheck Rate

对于低置信度 episode：

```text
如果 Agent 在 ambiguous=true 后调用 get_recent_history 或 detector，并最终报警正确，则记为 useful recheck。
```

第一版可以简单实现：

```python
useful_recheck = has_recheck_action and final_alarm_correct
```

---

# 7. 实验输出要求

请更新 `run_experiment.py`，输出四张表。

---

## 7.1 表一：主 Agent 总体结果

包含：

```text
SummaryAgent
RuleOnlyStreamingAgent
StateSeekAgent_full
```

输出字段：

```text
Agent
Episodes
Alarm Acc
Violation Recall
Normal Acc
False Alarm Rate
Missed Alarm Rate
Avg Delay
Early Alarm Rate
Evidence Acc
Causal Validity
Avg Cost
Type Acc
```

---

## 7.2 表二：按任务类型分组结果

按 task_type 分组输出：

```text
task_type
agent
episode_count
alarm_acc
evidence_acc
false_alarm_rate
missed_alarm_rate
avg_delay
avg_cost
```

这张表用于判断：

```text
哪些 task_type 最能体现 StateSeekAgent 优势。
```

---

## 7.3 表三：StateSeek 消融结果

只比较 StateSeek 系列：

```text
StateSeekAgent_full
StateSeekAgent_no_person_state
StateSeekAgent_no_device_state
StateSeekAgent_no_evidence_buffer
StateSeekAgent_no_risk_score
StateSeekAgent_no_recheck
```

输出：

```text
Agent
Alarm Acc
Violation Recall
Normal Acc
False Alarm Rate
Early Alarm Rate
Evidence Acc
Useful Recheck Rate
Avg Cost
```

---

## 7.4 表四：失败案例摘要

输出所有失败或可疑案例：

```text
1. 漏报
2. 误报
3. 过早报警
4. Evidence Acc < 1.0
5. Causal Validity = false
6. Violation Type 错误
```

每个案例输出：

```text
episode_id
task_type
agent
failure_type
reason
```

---

# 8. 输出 JSON 文件

请将完整结果保存到：

```text
outputs/second_run_results.json
```

JSON 至少包含：

```json
{
  "main_agent_results": [],
  "task_type_results": [],
  "ablation_results": [],
  "failure_cases": [],
  "stateseek_vs_ruleonly_advantage_cases": [],
  "streaming_constraint_check": [],
  "metadata": {
    "episode_count": 24,
    "agent_count": 8,
    "description": "Second-stage experiment with harder episodes, RuleOnlyStreamingAgent, and StateSeek ablations."
  }
}
```

---

# 9. 测试要求

请新增或更新 pytest。

## 9.1 流式约束测试

保证：

```text
1. Agent 不能访问未来 stream；
2. get_recent_history 不返回未来；
3. ground_truth 不暴露给 Agent；
4. evidence_t <= alarm_time。
```

---

## 9.2 normal episode 测试

新增测试：

```text
normal_no_violation episode 中，StateSeekAgent_full 不应报警。
```

---

## 9.3 delayed_violation 测试

新增测试：

```text
StateSeekAgent_full 不应在 earliest_valid_alarm_time 之前报警。
```

---

## 9.4 low_confidence 测试

新增测试：

```text
当 ambiguous=true 且 confidence < 0.6 时，StateSeekAgent_full 应该执行 recheck 或 detector，而不是立刻报警。
```

---

## 9.5 RuleOnly baseline 测试

新增测试：

```text
RuleOnlyStreamingAgent 可以检测明确规则违规；
RuleOnlyStreamingAgent 不应使用 risk_score；
RuleOnlyStreamingAgent 不应主动 recheck。
```

---

# 10. README 更新要求

请更新 README，加入第二阶段说明。

README 需要包含：

```text
1. 第二阶段增强目标；
2. 新增 harder episode 类型；
3. 新增 RuleOnlyStreamingAgent；
4. StateSeek 消融版本说明；
5. 新增指标说明；
6. 如何运行第二阶段实验；
7. 如何解读结果。
```

运行方式仍然是：

```bash
python run_experiment.py
pytest
```

---

# 11. 代码修改建议

请尽量按以下顺序修改：

```text
Step 1：扩展 episode JSON；
Step 2：更新 json_loader，使其兼容新增字段；
Step 3：实现 RuleOnlyStreamingAgent；
Step 4：改造 StateSeekAgent 支持 ablation flags；
Step 5：更新 evaluator 指标；
Step 6：更新 run_experiment.py 输出四张表；
Step 7：保存 outputs/second_run_results.json；
Step 8：新增 pytest；
Step 9：更新 README。
```

---

# 12. 验收标准

完成后必须满足：

```text
1. python run_experiment.py 能正常运行；
2. pytest 能通过；
3. data/episodes 下至少有 24 个 episode；
4. 输出中包含 SummaryAgent、RuleOnlyStreamingAgent、StateSeekAgent_full；
5. 输出中包含至少 5 个 StateSeek 消融版本；
6. 有 normal_no_violation 和 noisy_normal，用于测试误报；
7. 有 delayed_violation，用于测试过早报警；
8. 有 low_confidence_ambiguous，用于测试主动 recheck；
9. second_run_results.json 被正确生成；
10. README 已更新。
```

---

# 13. 期望实验现象

不要硬编码结果，但理想情况下应该观察到：

```text
1. StateSeekAgent_full 优于 SummaryAgent；
2. StateSeekAgent_full 优于 RuleOnlyStreamingAgent，尤其在 low_confidence_ambiguous 和 delayed_violation 上；
3. RuleOnlyStreamingAgent 比 SummaryAgent 更强，说明 baseline 更公平；
4. no_person_state 在 safety_rule_violation 上下降；
5. no_device_state 在 wrong_object 上下降；
6. no_evidence_buffer 的 Evidence Correctness 下降；
7. no_risk_score 的 false alarm 或 early alarm 上升；
8. no_recheck 在 low_confidence_ambiguous 上下降；
9. StateSeekAgent_full 在 normal_no_violation 和 noisy_normal 上不应频繁误报。
```

如果实验结果不符合这些现象，请不要美化结果，而是在输出中客观说明可能原因。

---

# 14. 最后输出简短实验结论

运行完成后，请在终端输出最后一段：

```text
Second-Stage Conclusion
```

用不超过 8 句话回答：

```text
1. StateSeekAgent_full 是否仍然优于 SummaryAgent？
2. StateSeekAgent_full 是否优于 RuleOnlyStreamingAgent？
3. 哪些 harder episode 最能体现主动寻证？
4. 哪些消融下降最明显？
5. 当前是否已经能初步支撑“状态记忆 + 主动寻证”的研究动机？
6. 下一步应该继续增强 episode、优化 Agent，还是接入 LLM？
```

请保持结论客观，不要为了证明 StateSeekAgent 有效而美化结果。
