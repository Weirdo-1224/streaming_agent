# Streaming PatrolAgent Prototype

This is not a real video understanding system. It is a streaming agent environment prototype for validating causal online state tracking and risk decision-making.

本项目不是完整视频理解系统，而是用于验证流式巡检 Agent 任务机制的原型环境。

## 项目简介

本项目使用 JSON observation 模拟流式视频窗口。Agent 在任意时刻只能访问当前和过去窗口，不能访问未来 observation。项目对比两个 rule-based Agent：

- `SummaryAgent`: 只维护事件历史和文本摘要的 baseline。
- `StateSeekAgent`: 维护结构化状态记忆，结合流程规则、安全规则和对象一致性检查做在线报警。

## 研究动机

目标是快速验证：在因果流式约束下，结构化状态记忆、流程/规则验证和主动寻证是否比简单历史摘要更适合发现巡检违规和安全风险。

第一版不接入真实视频、真实视觉模型、真实 LLM、Web 后端、数据库或强化学习。

## 项目结构

```text
README.md
requirements.txt
run_experiment.py
data/episodes/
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

`ground_truth` 只允许 evaluator 使用，环境不会通过 observation 或 tool result 暴露给 Agent。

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

## 如何新增 Agent

继承 `src/agents/base_agent.py` 中的 `BaseAgent`，实现：

- `reset()`
- `act(env)`

Agent 应通过 `env.step(action)` 调用工具，不要读取 evaluator-only 数据。

## 当前指标

当前内置 8 个异常 episode：

- 2 个 `procedure_order_error`
- 2 个 `missing_step`
- 2 个 `wrong_object`
- 2 个 `safety_rule_violation`

`run_experiment.py` 输出：

- Alarm Accuracy
- Detection Delay
- Evidence Correctness
- Causal Validity
- Tool Cost
- Early Alarm Gap
- Violation Type Correct

在当前样例上，`StateSeekAgent` 的聚合结果为 AlarmAcc `1.00`、EvidenceAcc `1.00`、CausalValidity `1.00`；`SummaryAgent` 作为 baseline 会漏掉安全规则和错误对象。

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
