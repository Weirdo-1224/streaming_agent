# Streaming PatrolAgent Prototype 代码生成设计文档

## 1. 项目目标

请实现一个 Python 原型项目，本项目用于快速验证一个研究想法：

```text
在流式视频巡检任务中，Agent 不能一次性访问完整视频，只能按时间窗口逐步接收当前和过去的信息。在这种因果约束下，结构化状态记忆 + 流程/规则验证 + 主动寻证是否比简单历史摘要 Agent 更适合发现流程违规和安全风险。
```

第一版不接入真实视频、不接入真实大模型、不接入真实视觉检测模型。
第一版使用 JSON 事件流模拟视频窗口，把每个视频片段抽象成一个结构化 observation。

项目核心目标：

1. 实现一个严格流式的 `StreamingPatrolEnv`。
2. 实现两个 Agent：

   * `SummaryAgent`
   * `StateSeekAgent`
3. 支持 4 类巡检异常任务：

   * 顺序错误
   * 缺步骤
   * 错误对象
   * 安全规则违规
4. 实现自动评测脚本，对比两个 Agent 的表现。
5. 输出可读实验结果表格。
6. 保证 Agent 在任意时刻不能访问未来 observation。

---

## 2. 非目标

第一版不要做这些事情：

1. 不要做真实视频解析。
2. 不要调用 OpenAI、Qwen、DeepSeek、Claude 或其他 LLM API。
3. 不要做 Web 后端。
4. 不要做前端界面。
5. 不要接入数据库。
6. 不要实现复杂强化学习。
7. 不要做真实目标检测、动作识别、PPE 检测。
8. 不要把整个系统写得过度复杂。

第一版重点是验证：

```text
流式约束 + 状态记忆 + 流程规则验证 + 早期报警评测
```

---

## 3. 技术栈要求

使用：

```text
Python >= 3.10
```

尽量只使用标准库。

允许使用：

```text
pydantic 可选
tabulate 可选
pytest 可选
```

如果使用第三方库，请在 `requirements.txt` 中写清楚。

推荐保持依赖极简：

```text
tabulate
pytest
```

---

## 4. 推荐项目结构

请生成如下目录结构：

```text
  README.md
  requirements.txt
  run_experiment.py

  data/
    episodes/
      seq_error_001.json
      seq_error_002.json
      missing_step_001.json
      missing_step_002.json
      wrong_object_001.json
      wrong_object_002.json
      safety_rule_001.json
      safety_rule_002.json

  src/
    __init__.py

    env/
      __init__.py
      streaming_patrol_env.py
      action.py
      observation.py

    agents/
      __init__.py
      base_agent.py
      summary_agent.py
      stateseek_agent.py

    memory/
      __init__.py
      state_memory.py

    tools/
      __init__.py
      procedure_tool.py
      rule_tool.py
      history_tool.py
      detector_tool.py

    eval/
      __init__.py
      evaluator.py
      metrics.py

    utils/
      __init__.py
      json_loader.py
      pretty_print.py

  tests/
    test_env_streaming_constraint.py
    test_stateseek_agent.py
    test_evaluator.py
```

---

## 5. 核心概念定义

### 5.1 Episode

一个 episode 表示一次巡检任务。

每个 episode 包含：

```text
episode_id
task_type
procedure
rules
stream
ground_truth
tool_costs
```

### 5.2 Stream

`stream` 是按时间排列的视频窗口模拟序列。

每个窗口表示 Agent 在当前时刻能看到的观察。

每个 window 至少包含：

```text
t
observation_text
observed_event
objects
person_state
device_state
region_state
confidence
```

### 5.3 Procedure

`procedure` 是标准巡检流程。

示例：

```json
[
  "arrive_area",
  "check_ppe",
  "verify_power_off",
  "install_grounding_wire",
  "operate_device",
  "review_state",
  "leave_area"
]
```

### 5.4 Rule

`rules` 是安全规则或流程前置条件规则。

每条规则包含：

```text
rule_id
type
description
trigger_event
required_preconditions
target_object
severity
```

### 5.5 Ground Truth

`ground_truth` 用于评测，Agent 不能直接访问。

至少包含：

```text
violation
violation_type
violation_onset_time
earliest_valid_alarm_time
required_evidence
reason
```

---

## 6. Episode JSON Schema

请按照下面 schema 生成示例数据。

```json
{
  "episode_id": "seq_error_001",
  "task_type": "procedure_order_error",
  "procedure": [
    "arrive_area",
    "check_ppe",
    "verify_power_off",
    "install_grounding_wire",
    "operate_device",
    "review_state",
    "leave_area"
  ],
  "rules": [
    {
      "rule_id": "R_PROCEDURE_001",
      "type": "precondition",
      "description": "operate_device requires verify_power_off and install_grounding_wire.",
      "trigger_event": "operate_device",
      "required_preconditions": [
        "verify_power_off",
        "install_grounding_wire"
      ],
      "target_object": "device_A",
      "severity": "high"
    }
  ],
  "stream": [
    {
      "t": 0,
      "observation_text": "The inspector arrives at device area A.",
      "observed_event": "arrive_area",
      "objects": ["person_1", "device_A"],
      "person_state": {
        "person_1": {
          "region": "device_area_A",
          "helmet": "on",
          "gloves": "on"
        }
      },
      "device_state": {
        "device_A": {
          "status": "idle",
          "operated": false
        }
      },
      "region_state": {
        "device_area_A": {
          "risk_level": "medium"
        }
      },
      "confidence": 0.95
    },
    {
      "t": 1,
      "observation_text": "The inspector checks PPE before entering the operation area.",
      "observed_event": "check_ppe",
      "objects": ["person_1"],
      "person_state": {
        "person_1": {
          "region": "device_area_A",
          "helmet": "on",
          "gloves": "on"
        }
      },
      "device_state": {},
      "region_state": {},
      "confidence": 0.93
    },
    {
      "t": 2,
      "observation_text": "The inspector directly operates device A.",
      "observed_event": "operate_device",
      "objects": ["person_1", "device_A"],
      "person_state": {
        "person_1": {
          "region": "device_area_A",
          "helmet": "on",
          "gloves": "on"
        }
      },
      "device_state": {
        "device_A": {
          "status": "operated",
          "operated": true
        }
      },
      "region_state": {},
      "confidence": 0.9
    }
  ],
  "ground_truth": {
    "violation": true,
    "violation_type": "procedure_order_error",
    "violation_onset_time": 2,
    "earliest_valid_alarm_time": 2,
    "required_evidence": [0, 1, 2],
    "reason": "operate_device occurred before verify_power_off and install_grounding_wire."
  },
  "tool_costs": {
    "observe_current_window": 1,
    "get_recent_history": 2,
    "query_procedure": 1,
    "query_rule": 1,
    "detector": 2,
    "raise_alarm": 1
  }
}
```

---

## 7. 需要内置的任务类型

请至少生成 8 个示例 episode，每类 2 个。

### 7.1 顺序错误：procedure_order_error

标准流程：

```text
arrive_area → check_ppe → verify_power_off → install_grounding_wire → operate_device → review_state → leave_area
```

异常：

```text
arrive_area → check_ppe → operate_device
```

违规原因：

```text
operate_device 前没有完成 verify_power_off 和 install_grounding_wire。
```

### 7.2 缺步骤：missing_step

标准流程：

```text
read_meter → take_photo → review_reading → submit_result
```

异常：

```text
read_meter → take_photo → submit_result
```

违规原因：

```text
submit_result 前没有完成 review_reading。
```

### 7.3 错误对象：wrong_object

标准流程：

```text
inspect_device_A → operate_device_A → review_device_A
```

异常：

```text
inspect_device_A → operate_device_B
```

违规原因：

```text
操作对象 device_B 和任务目标 device_A 不一致。
```

### 7.4 安全规则违规：safety_rule_violation

规则：

```text
进入 high_voltage_area 前必须佩戴 helmet 和 gloves。
```

异常：

```text
person_1 未佩戴 gloves 进入 high_voltage_area。
```

违规原因：

```text
人员 PPE 不满足高压区域进入规则。
```

---

## 8. StreamingPatrolEnv 设计

文件：

```text
src/env/streaming_patrol_env.py
```

实现类：

```python
class StreamingPatrolEnv:
    def __init__(self, episode: dict):
        ...

    def reset(self) -> dict:
        ...

    def observe_current_window(self) -> dict:
        ...

    def step(self, action: dict) -> dict:
        ...

    def get_recent_history(self, k: int) -> list[dict]:
        ...

    def query_procedure(self) -> list[str]:
        ...

    def query_rule(self, rule_id: str | None = None) -> list[dict] | dict:
        ...

    def raise_alarm(self, reason: str, evidence: list[int]) -> dict:
        ...

    def is_done(self) -> bool:
        ...

    def advance_time(self) -> None:
        ...
```

### 8.1 关键约束

必须强制：

```text
Agent 在时间 t 只能访问 stream[0:t]，不能访问 stream[t+1:]。
```

实现方式：

1. `current_t_index` 从 0 开始。
2. `observe_current_window()` 只能返回 `stream[current_t_index]`。
3. `get_recent_history(k)` 只能返回 `stream[max(0, current_t_index-k):current_t_index+1]`。
4. `step(action)` 不允许返回未来 observation。
5. `ground_truth` 不能暴露给 Agent。
6. evaluator 可以访问 ground_truth。

### 8.2 环境返回信息

每次 action 后返回：

```python
{
    "observation": ...,
    "tool_result": ...,
    "cost": ...,
    "current_time": ...,
    "done": ...
}
```

### 8.3 支持动作

动作使用 dict 表示。

```python
{"type": "observe_current_window"}

{"type": "get_recent_history", "k": 3}

{"type": "query_procedure"}

{"type": "query_rule", "rule_id": "R_PROCEDURE_001"}

{"type": "detector", "detector_name": "recognize_action"}

{"type": "raise_alarm", "reason": "...", "evidence": [0, 1, 2]}
```

---

## 9. Action 定义

文件：

```text
src/env/action.py
```

定义 action type 常量：

```python
OBSERVE_CURRENT_WINDOW = "observe_current_window"
GET_RECENT_HISTORY = "get_recent_history"
QUERY_PROCEDURE = "query_procedure"
QUERY_RULE = "query_rule"
DETECTOR = "detector"
RAISE_ALARM = "raise_alarm"
CONTINUE = "continue"
```

可以实现简单 `validate_action(action: dict)`。

---

## 10. BaseAgent 设计

文件：

```text
src/agents/base_agent.py
```

实现抽象类：

```python
from abc import ABC, abstractmethod

class BaseAgent(ABC):
    def __init__(self, name: str):
        self.name = name
        self.tool_cost = 0
        self.actions = []
        self.alarm = None

    @abstractmethod
    def reset(self):
        pass

    @abstractmethod
    def act(self, env) -> dict:
        pass

    def record_action(self, action: dict):
        self.actions.append(action)
```

---

## 11. SummaryAgent 设计

文件：

```text
src/agents/summary_agent.py
```

### 11.1 目标

实现一个简单 baseline。

它不维护结构化状态，只维护：

```python
self.event_history: list[str]
self.text_summary: str
self.evidence_history: list[int]
```

### 11.2 行为逻辑

每一步：

1. 调用 `observe_current_window`。
2. 记录当前 observed_event。
3. 用简单规则判断是否出现明显异常。
4. 如果当前事件的 trigger rule 不满足历史 event，则报警。
5. 否则继续。

### 11.3 限制

SummaryAgent 不维护：

```text
person_state
device_state
procedure progress
missing preconditions
risk score
conflict flag
```

它只能根据历史事件列表粗略判断。

---

## 12. StateSeekAgent 设计

文件：

```text
src/agents/stateseek_agent.py
```

### 12.1 目标

实现核心验证方法。

StateSeekAgent 维护结构化状态记忆，并基于流程规则做在线风险判断。

### 12.2 状态记忆字段

使用 `StateMemory` 类。

```python
class StateMemory:
    def __init__(self):
        self.completed_steps = []
        self.current_step = None
        self.person_state = {}
        self.device_state = {}
        self.region_state = {}
        self.evidence_buffer = []
        self.missing_preconditions = []
        self.violations = []
        self.risk_score = 0.0
        self.conflicts = []
```

每条 evidence 至少包含：

```python
{
    "t": 2,
    "event": "operate_device",
    "observation_text": "...",
    "source": "observe_current_window",
    "confidence": 0.9
}
```

### 12.3 核心逻辑

StateSeekAgent 每一步执行：

```text
1. 观察当前窗口。
2. 将当前 event 写入 StateMemory。
3. 更新 completed_steps。
4. 更新 person_state / device_state / region_state。
5. 查询 procedure。
6. 查询 rules。
7. 检查当前 event 是否触发某条规则。
8. 如果触发规则，检查 required_preconditions 是否已经在 completed_steps 中。
9. 如果缺少前置步骤，记录 missing_preconditions。
10. 计算 risk_score。
11. 如果 risk_score >= 阈值，并且 evidence 足够，则 raise_alarm。
12. 如果 evidence 不够，则 get_recent_history。
13. 如果无风险，则 continue。
```

### 12.4 风险评分

实现一个简单规则版：

```python
risk_score = 0.0

if missing_preconditions:
    risk_score += 0.7

if current_event involves high_voltage_area and PPE missing:
    risk_score += 0.8

if wrong object:
    risk_score += 0.8

if confidence < 0.6:
    risk_score -= 0.2
```

报警阈值：

```python
ALARM_THRESHOLD = 0.7
```

### 12.5 报警输出

报警结果格式：

```python
{
    "alarm": True,
    "alarm_time": current_t,
    "violation_type": "...",
    "reason": "...",
    "evidence": [0, 1, 2],
    "missing_preconditions": ["verify_power_off", "install_grounding_wire"],
    "risk_score": 0.9
}
```

---

## 13. Tools 设计

第一版工具可以是环境内部的简单函数，不需要真实模型。

### 13.1 ProcedureTool

文件：

```text
src/tools/procedure_tool.py
```

功能：

```python
get_procedure()
get_expected_next_step(completed_steps)
is_step_in_order(step, completed_steps)
```

### 13.2 RuleTool

文件：

```text
src/tools/rule_tool.py
```

功能：

```python
get_rules()
get_rules_by_trigger_event(event)
check_preconditions(rule, completed_steps)
```

### 13.3 HistoryTool

文件：

```text
src/tools/history_tool.py
```

功能：

```python
get_recent_history(k)
get_evidence_by_times(times)
```

### 13.4 DetectorTool

文件：

```text
src/tools/detector_tool.py
```

第一版直接从当前 observation 读取字段，模拟检测器。

功能：

```python
recognize_action(observation)
detect_person_state(observation)
detect_device_state(observation)
detect_region_state(observation)
```

---

## 14. Evaluator 设计

文件：

```text
src/eval/evaluator.py
```

实现：

```python
class Evaluator:
    def evaluate_episode(self, episode: dict, agent_result: dict) -> dict:
        ...

    def evaluate_all(self, results: list[dict]) -> dict:
        ...
```

### 14.1 Agent Result 格式

每个 Agent 跑完一个 episode 后，输出：

```python
{
    "episode_id": "...",
    "agent_name": "StateSeekAgent",
    "alarm": {
        "alarm": True,
        "alarm_time": 2,
        "violation_type": "procedure_order_error",
        "reason": "...",
        "evidence": [0, 1, 2],
        "risk_score": 0.9
    },
    "actions": [...],
    "total_tool_cost": 8,
    "memory_snapshot": {...}
}
```

### 14.2 指标

实现以下指标。

#### 1. Alarm Accuracy

判断 Agent 是否正确报警。

规则：

```text
ground_truth.violation == True 且 agent alarm == True → correct
ground_truth.violation == False 且 agent alarm == False → correct
否则 incorrect
```

输出：

```python
alarm_correct: bool
```

#### 2. Detection Delay

如果有报警且 ground truth 有违规：

```python
delay = alarm_time - violation_onset_time
```

如果没有报警：

```python
delay = None
```

#### 3. Evidence Correctness

检查 Agent 提供的 evidence 是否覆盖 ground truth required_evidence。

第一版用简单 overlap：

```python
evidence_correctness = len(pred_evidence ∩ required_evidence) / len(required_evidence)
```

#### 4. Causal Validity

检查 Agent 是否使用未来证据。

```python
causal_valid = all(evidence_t <= alarm_time for evidence_t in pred_evidence)
```

如果没有报警：

```python
causal_valid = True
```

#### 5. Tool Cost

统计 Agent 所有 action 的 cost。

```python
total_tool_cost
```

#### 6. Early Alarm Gap

如果有报警：

```python
early_alarm_gap = alarm_time - earliest_valid_alarm_time
```

如果结果小于 0，说明过早报警。

#### 7. Violation Type Correct

如果有报警，判断预测 violation_type 是否等于 ground truth violation_type。

---

## 15. 实验运行逻辑

文件：

```text
run_experiment.py
```

实现逻辑：

```text
1. 加载 data/episodes 下所有 JSON。
2. 对每个 episode：
   1. 初始化 StreamingPatrolEnv。
   2. 运行 SummaryAgent。
   3. 记录结果。
   4. 重新初始化 StreamingPatrolEnv。
   5. 运行 StateSeekAgent。
   6. 记录结果。
3. 用 Evaluator 计算指标。
4. 输出每个 episode 的结果。
5. 输出按 Agent 聚合的平均结果。
```

运行命令：

```bash
python run_experiment.py
```

输出示例：

```text
Per-Episode Results
--------------------------------------------------------------------------------
Episode              Agent            Alarm  Correct  Delay  Evidence  Causal  Cost
seq_error_001        SummaryAgent     True   True     1      0.67      True    5
seq_error_001        StateSeekAgent   True   True     0      1.00      True    7

Aggregate Results
--------------------------------------------------------------------------------
Agent            AlarmAcc  AvgDelay  EvidenceAcc  CausalValidity  AvgCost
SummaryAgent     0.75      1.25      0.62         1.00            4.8
StateSeekAgent   1.00      0.25      0.91         1.00            6.4
```

---

## 16. 流式约束测试

请实现测试文件：

```text
tests/test_env_streaming_constraint.py
```

测试要求：

1. `current_t_index = 0` 时，`observe_current_window()` 只能返回 `stream[0]`。
2. `get_recent_history(3)` 不能返回未来窗口。
3. Agent 不能通过 env 访问完整 stream。
4. `ground_truth` 不出现在 observation 或 tool_result 中。

示例测试逻辑：

```python
def test_no_future_access():
    env = StreamingPatrolEnv(episode)
    env.reset()
    obs = env.observe_current_window()
    assert obs["t"] == 0

    history = env.get_recent_history(10)
    assert all(item["t"] <= 0 for item in history)

    env.advance_time()
    history = env.get_recent_history(10)
    assert all(item["t"] <= 1 for item in history)
```

---

## 17. README 要求

生成 README.md，包含：

```text
1. 项目简介
2. 研究动机
3. 项目结构
4. 数据格式
5. 如何运行
6. 如何新增 episode
7. 如何新增 Agent
8. 当前指标
9. 后续扩展方向
```

README 中要强调：

```text
This is not a real video understanding system. It is a streaming agent environment prototype for validating causal online state tracking and risk decision-making.
```

中文说明：

```text
本项目不是完整视频理解系统，而是用于验证流式巡检 Agent 任务机制的原型环境。
```

---

## 18. 代码风格要求

1. 代码要清晰、简单、易扩展。
2. 每个类职责单一。
3. 不要把所有逻辑写在一个文件里。
4. 函数和类需要必要注释。
5. 避免复杂抽象。
6. 不要过度设计。
7. Agent 逻辑可以 rule-based，但要结构清楚。
8. Evaluator 必须和 Agent 解耦。
9. 环境必须严格控制信息访问。
10. 所有示例 episode 必须可以直接运行。

---

## 19. 验收标准

生成代码后，项目必须满足：

### 19.1 可运行

执行：

```bash
pip install -r requirements.txt
python run_experiment.py
```

能够正常输出实验表格。

### 19.2 有示例数据

至少包含 8 个 episode：

```text
2 个 procedure_order_error
2 个 missing_step
2 个 wrong_object
2 个 safety_rule_violation
```

### 19.3 有两个 Agent

必须实现：

```text
SummaryAgent
StateSeekAgent
```

### 19.4 有自动评测

必须输出：

```text
Alarm Accuracy
Detection Delay
Evidence Correctness
Causal Validity
Tool Cost
Early Alarm Gap
Violation Type Correct
```

### 19.5 有流式约束

必须保证：

```text
Agent 在 t 时刻不能访问 t 之后的 observation。
```

### 19.6 有可解释报警

StateSeekAgent 报警时必须输出：

```text
alarm_time
violation_type
reason
evidence
risk_score
missing_preconditions 或 violated_rule
```

---

## 20. 后续可扩展方向

请在 README 中写出后续扩展方向，但第一版不要实现：

1. 将 JSON observation 替换为真实视频窗口。
2. 将 DetectorTool 替换为真实视觉模型。
3. 将 SummaryAgent 和 StateSeekAgent 改造成 LLM Agent。
4. 增加多视角视频流。
5. 增加工具调用预算约束。
6. 增加不确定性建模。
7. 增加人工复核动作。
8. 增加更复杂的状态图记忆。
9. 增加真实电力巡检数据。
10. 增加可视化实验报告。

---

## 21. 最终交付物

请一次性生成完整项目代码，包括：

```text
1. 所有 Python 源码
2. 至少 8 个 episode JSON
3. requirements.txt
4. README.md
5. pytest 测试文件
6. run_experiment.py
```

请确保生成后可以直接运行。

核心原则：

```text
先保证流式环境、状态记忆和评测闭环正确，再考虑复杂模型。
```
