# PEFA 基线稳定化与实验记录（反馈 v3）

这份改动用于 COHERENT 的 PEFA 符号环境实验。它不启动 Isaac Sim/OmniGibson，不提供 RGB 观测，也不能证明真实机器人执行成功。

本版保留完整原始日志，另生成每轮一行的 `feedback.txt` 和 `feedback.jsonl`。旧实验文件不覆盖、不重标。运行新版本时使用独立目录 `log/baseline-v3`，并以 metadata 中的代码指纹、`coherent-protocol-3`、`coherent-feedback-3` 和 schema_version=3 区分版本。

v3 针对 task9 日志补齐三点：恢复语法分隔符转义和省略成对尖括号的候选动作；将 Judge 生成/API 异常设为可追溯诊断；通过独立配置控制推理强度和各阶段 token 上限。原有 v2 配置文件仍可保留，新旧实验参数不可混为一组。

## 改了什么

- 共用解析模块 `src/experiment/planner_protocol.py` 支持 `**YES I CAN.**`、代码块、单个选项字母及候选动作文本。拒绝不存在的动作、多个动作以及相互冲突的字母和动作，不随机补动作。
- 修复 PEFA 中短拒绝回答越界、未定义的 `message`、无效 Oracle 指令后的机器人索引异常，以及所有异常统一归因给 Oracle 的问题。
- PEFA、PEFA_wo_history、CRMS、DRMS 使用同一动作解析器；PEFA 与无历史版本使用同一机器人回答流程和 Oracle 格式解析器。其他方法的批量实验记录/API 适配尚未迁移，不能据此宣称已完成四种方法的公平实验。
- 保留 Oracle 推理、指令提取、机器人推理、动作选择、judge 的原有顺序；没有加入额外模型重试、自动换机器人或故障恢复策略。无合法动作时不再请求 judge 声称“无动作已完成任务”。网络层仍最多尝试三次。
- `--top_p` 现在实际传入 API。历史日志中这个参数曾未生效；旧实验和新实验应分开保存。仍保留原有预算：`rounds <= 2*GT` 内成功才计为成功；第 `2*GT+1` 轮即使目标满足，也计为超预算，原始目标状态另行记录。
- 每次重复运行深拷贝初始任务；每轮保存独立图快照，防止后续状态覆盖历史。
- 能力声明允许出现在回答后部的独立行或句首；冲突声明、条件语句和引用示例不会自动变成可执行动作。识别到能力声明后仍调用原有动作选择阶段，不从解释段落直接猜动作。
- 在 PEFA 的五个调用阶段检查截断、空回答和非正常结束。前四个决策阶段遇到 `finish_reason=length` 时即使有部分动作文本也拒绝继续处理；Judge 异常按下述策略单独处理。生成错误不额外自动重试，预算只由显式配置决定。
- 对 Oracle 提取出的显式 `<名称>(ID)` 检查对象存在性和名称一致性，不猜测或修正 ID。此检查不等于完整自然语言指令验收。
- 拒绝默认保持中性；只有可验证的符号证据才标记前置条件未满足。目前具体实现机械臂向无人机篮筐装载时的降落前置条件。其他未覆盖情况记录 `agent_declined`，不假称验证通过。
- Oracle 获得简短的状态与必要约束；完整模型解释和 judge 输出仍在原始日志中。judge 的“已执行”表述不再直接加入 Oracle 历史。

## 先跑一次当前配置

在 Ubuntu 上激活已有环境，进入 PEFA：

```bash
conda activate /home/ps/fhb/Coherent/conda-env
cd /home/ps/fhb/Coherent/Code/src/experiment/PEFA
python -m unittest discover -s tests -v
```

离线测试不会联网，也不需要密钥。如果没有安装 openai/backoff，测试仅替代 API 边界；它不检验 SDK 安装或服务端兼容性。

继续使用已经成功调用 API 的终端，其 `OPENAI_API_KEY` 必须有效。如果新开了终端，可隐藏输入：

```bash
read -rsp "GLM API key: " OPENAI_API_KEY; printf '\n'
export OPENAI_API_KEY
```

为尽量保持你当前提示词不变，首轮建议使用之前的简化提示词文件：

```bash
python main.py \
  --config configs/glm53_feedback_v3.json \
  --config_name glm53_existing_simple_feedback_v3 \
  --oracle_prompt_path ./prompt/oracle_prompt_qwen_simple.txt \
  --task 2 9 --repeat 1 \
  --log_dir ./log/baseline-v3
```

上述 `oracle_prompt_qwen_simple.txt` 沿用你 Ubuntu 上的文件，本改动包不会覆盖它。新增的 `oracle_prompt_simple_v1.txt` 是单独的提示词版本，不能假定与旧文件逐字相同；不指定 `--oracle_prompt_path` 时，simple 配置使用新增版本。

成功的模型回答不保证每次运行都成功。以 `result.json` 中的 `success`、`termination_reason` 和逐轮证据判断，不以 API 返回 200 判断任务完成。

## 小批量检查

单任务正常后，在相同配置下运行三个任务，各重复三次：

```bash
python main.py \
  --config configs/glm53_feedback_v3.json \
  --config_name glm53_existing_simple_feedback_v3 \
  --oracle_prompt_path ./prompt/oracle_prompt_qwen_simple.txt \
  --task 2 4 9 --repeat 3 \
  --log_dir ./log/baseline-v3
```

原始提示词作为独立对照：

```bash
python main.py --config configs/glm53_feedback_v3.json \
  --config_name glm53_original_prompt_feedback_v3 \
  --oracle_prompt_path ./prompt/oracle_prompt.txt --log_dir ./log/baseline-v3
```

这是 3 个任务 × 3 次运行的小规模检查，不是论文全部任务。需要其他环境时使用 `--env env1 --task ...` 明确选择。命令行参数优先于 JSON 配置。温度为 0 也不代表远程 API 完全确定；模型 ID 固定也不能阻止服务商更新模型。因此同时记录运行时间、返回的模型标识和响应 ID。

## 结果在哪里

每个命令创建唯一目录 `log/baseline-v3/<UTC时间>-<随机ID>/`，不会接着写入旧实验：

```text
metadata.json              模型、实际参数、任务集合、代码与提示词 SHA256、依赖版本
environment.json           本次使用的完整环境任务文件
code_snapshot/             本次本地 Python 源码快照
prompts/                   冻结的原始提示词；运行时读取这些副本
summary.json               总体与分任务统计、失败类型、各次运行结果
summary.csv                每次运行一行，便于表格分析
env0-task2-repeat01/
  task.json                初始任务与环境图
  env0.txt                 便于人工查看的文本记录
  feedback.txt             每轮一行：状态、动作或原因、必要提示
  feedback.jsonl           紧凑的研究记录，每行关联原始证据
  events.jsonl             每行一个事件；原始请求/回答、解析、动作、图变化、验收
  trajectory.json          每轮独立的状态快照
  result.json              本次任务结果、轮次、动作数、API 次数和 token 用量
```

`rounds` 是决策循环次数，一轮可能包含多次 API 请求。`valid_actions` 是返回给执行层的合法动作数；`executed_actions` 是调用环境执行接口的次数，含抛出执行异常的尝试；`completed_transitions` 是执行接口正常返回次数。动作是否达成效果，需再看 `subtask_validation`。`no_action_rounds` 是未发出执行调用的轮次，不应作为技能执行失败数。

`api_request` 事件保存实际发送的提示词与参数；`api_response` 保存原始文字、finish_reason、响应模型及 token 用量；`capability_result` 和 `action_parse_result` 保存解析证据。所有事件带有运行、任务、重复编号及轮次。记录过程不写入 API 请求头或 API key，并对运行密钥做文本替换。`billing_cost: null` 表示费用未知，不能把旧代码中的 cost=0 解读成免费。

API 请求与响应通过 `call_id` 配对。每轮通过 `decision_id` 定位；`feedback.jsonl` 的 `evidence_ref` 指向同目录 `events.jsonl` 中确切的一行，从该原始轮次再查完整环境图、提示词、回答、候选动作、声明位置与拒绝理由。简洁记录不是原始记录的替代品。

## 简洁反馈如何满足当前研究需求

`feedback.txt` 示例（展示格式，不是新增真实实验结果）：

```text
Round 04 | blocked | Robot(24): NOT_EXECUTED; agent_reasoning/carrier_not_landed. Quadrotor(22) must land on surface(13) before loading basket(25).
Round 05 | executed | Robot(22): EXECUTED [land_on] <dining table>(13); symbolic_effect=passed.
```

`feedback.jsonl` 保留以下机器可读字段，避免以后从长篇解释中重新猜测标签：

| 字段 | 研究用途 |
|---|---|
| run_id、attempt_id、env、task_id、repetition、decision_id、round | 唯一定位实验与决策；关联配置、GT 和剩余轮次预算 |
| robot_id、action、status | 区分谁决策、执行哪个动作、被阻塞还是执行错误 |
| failure.category / reason / stage | 独立统计根因、具体原因和产生阶段 |
| warnings、judge_status | Judge 非阻塞诊断及是否获得完整回答；不作动作失败标签 |
| format_recovered | 该轮是否恢复了动作转义/省略尖括号等格式；不等同于失败 |
| execution_status | 未调用、正常返回或抛出执行异常；不是物理成功标签 |
| action_validation、instruction_validation | 区分原子动作效果验收与完整指令验收；保留 not_evaluated |
| physical_execution | 当前始终 not_observed，防止误当成真实机器人样本 |
| task_complete | 当轮目标是否满足；最终是否在预算内成功仍看 result.json |
| message、evidence_ref | 简短可读反馈及可复查的原始证据行号 |

原始 `round_result.failure_root.evidence` 保存更详细的验证依据，如无人机状态、表面/篮筐/物体 ID、缺少的候选动作、API finish_reason 和 token 详情。模型原话保存在 raw_outputs/model_refusal，属于模型陈述；`precondition_unmet` 的证据来自明确的符号规则，两者不混用。

`result.json` / `summary.json` 新增 `failure_reason_counts`、`failure_stage_counts`；API 汇总新增截断数、空回答数和 reasoning_tokens。截断与空回答可能出现在同一次响应，二者不能相加当作失败轮次数。缺少推理 token 字段时单独计入 `reasoning_usage_missing_responses`，不假设用量为零。

v3 增加 `warning_counts`（键为 `阶段/原因`）和 `format_recoveries`（格式恢复次数）。`warnings` 与 `failure` 可以同轮存在：例如 Judge 不可用后执行接口又抛异常，前者为诊断、后者为失败。API 的 `truncated_responses` 仍包含 Judge 截断，因此不能直接等同于未执行轮次。`format_recovered` 仅统计扩展格式匹配，不统计已有 Markdown 去除、大小写规范化或单字母选项。

这些字段支持当前符号实验的失败分析与复现。后续空间/任务置信度研究仍需接入 RGB、物理技能反馈、持久子任务标识与相应验收证据，不能把当前符号标签直接替代它们。

## 失败分类

| failure_category | 含义与判断依据 |
|---|---|
| `generation_error` | 截断、正文为空、结束原因不支持；分别看 output_truncated / empty_output / unsupported_finish_reason。 |
| `output_format_error` | 缺少明确能力声明或存在矛盾声明。 |
| `instruction_invalid` | Oracle 机器人身份、对象 ID、名称或引用格式不合法。 |
| `action_invalid` | 动作选择不属于候选表、多个动作或选项冲突。 |
| `agent_declined` | 模型拒绝，但原因没有独立环境证据；不是已证实的能力不足。 |
| `precondition_unmet` | 明确规则由当前机器人符号观测验证，例如 carrier_not_landed；不是技能执行失败。 |
| `parse_error` | 解析程序自身抛出异常；与正常拒绝不合规回答分开。 |
| `execution_error` | 合法动作已提交，但符号环境执行接口抛出异常；可能已有局部修改，因此结束该次任务，保留前后图，不在受污染状态上继续。 |
| `subtask_validation_failed` | 执行接口正常返回，但所选原子动作的符号后置条件不满足，例如 open 后仍是 CLOSED。 |
| `api_error` | SDK 请求失败，含认证、限流、连接等；单独记录，不归入模型推理错误。 |
| `program_error` | 其他程序异常，不冒充上述任何一种模型/机器人错误。 |

`round_budget_exceeded` 是任务的终止原因，不是某一轮的技能失败。目标尚未全部完成的正常中间步骤，也不是验收失败。

目前验收范围明确为 `selected_action_symbolic_effect`：例如 grab 检查 HOLD，putinto 检查 INSIDE 且机器人不再 HOLD。Oracle 自然语言指令的完整语义验收标记为 `not_evaluated`；物理执行标记为 `not_observed`。judge 输出只保留为模型陈述，不充当验收真值。后续接入物理仿真和传感器证据时，需要扩展执行反馈与验收器，不能直接用当前标签训练真实机器人空间/任务置信度。

离线测试覆盖真实任务图、Markdown 回答、两轮无动作后五次有效执行、独立重复运行、超预算边界、解析程序故障、执行异常、符号效果验收失败、API 错误和密钥隐藏。它们不调用真实 GLM，也不提供 GLM 成功率。

数据检查发现 `env3` 的任务索引 18 含重复节点 ID，选择该任务时会在 API 调用前明确报错；本次没有修改数据集，也没有悄悄跳过该任务。

## 历史日志离线回放

```bash
python replay_feedback.py \
  --batch-dir ./log/baseline/20261201T072429Z-e347dec9 \
  --task 9 --output ./task9-v3-replay.json
```

此工具只读取历史 events.jsonl，并写到原批次目录之外的新文件；不覆盖已有报告。它不会联网、重跑环境或重写旧成功率。`would_request_action_selection` 只表示新规则允许继续询问动作，不能理解为已经证明下一次会成功。

单次目录使用 `--attempt-dir /path/to/attempt --output ./attempt-v3-replay.json`。回放的 `action_accepted` 仅表示原观测与原候选表下动作通过解析，`would_dispatch_with_judge_warning` 表示新策略允许提交。修复前面轮次会改变后续状态，因此不能把旧轮次简单拼接为新的成功轨迹，也不能用回放验证新增 token 预算的实际效果。

## v3 参数与 Judge 策略

| 参数 | 新配置值 | 含义 |
|---|---:|---|
| reasoning_effort | low | 降低 GLM 推理强度；不关闭思考 |
| reasoning_max_tokens | 8192 | Oracle 推理、机器人推理的输出预算 |
| max_tokens | 4096 | 指令提取、动作选择预算；未单设阶段预算时的默认值 |
| judge_max_tokens | 2048 | Judge 预算 |
| judge_policy | advisory | Judge 生成/API 错误只记诊断；合法动作可继续执行 |
| api_timeout | 120 | 单次 API 超时秒数；网络重试上限仍为 3 次 |

GLM-5.3 与 GLM-5.3-Flash 不支持关闭思考，支持 low/high/max，故不发送 `thinking.type=disabled`。配置通过 `extra_body` 发送 `reasoning_effort`；未配置时为 `default`，不发送该字段。依据：[智谱思考模式文档](https://docs.bigmodel.cn/cn/guide/capabilities/thinking)。增加预算可能增加用量与等待时间，不保证消除截断；以新日志中的实际请求、finish_reason 和 reasoning_tokens 判断。

`advisory` 仍须先通过指令引用、能力声明和当前候选动作匹配；仅在 Judge 生成/API 异常时保留已选合法动作。Judge 文本无论声称成功还是失败，都不是执行或子任务验收证据。程序自身异常仍中止本次任务。`--judge_policy required` 可恢复 v2“Judge 回答不完整就不执行”的门槛，但不会恢复旧解析器；严格复现旧版本须使用旧代码快照。

新配置是新的实验条件。比较解析器或 Judge 策略的单独效果时，应固定提示词、模型和各阶段预算，仅改变被比较因素；正式跨方法比较也要统一适配参数和记录逻辑。metadata 保存有效阶段预算、Judge 策略、推理强度和超时，api_request 保存实际发出的参数。

## 关键代码与注释位置

| 文件/函数 | 用途 |
|---|---|
| planner_protocol.py / normalize_action_text、candidate_pattern、parse_action | 仅恢复格式，整句匹配候选动作；名称、ID、连接词和选项必须一致 |
| planner_protocol.py / run_robot_turn | 原始证据、拒绝路径、Judge 策略；不吞掉程序错误 |
| planner_feedback.py / generate_text、compact_feedback | 阶段预算不相互污染，短记录保留必要研究字段 |
| PEFA/model_client.py | 实际 API 参数、调用 ID、响应和用量 |
| PEFA/LLM_oracle.py / step | 按真实执行顺序更新状态、计数、失败与诊断 |
| PEFA/replay_feedback.py | 只读回放与原日志哈希校验，明确区别于闭环实验 |

以上关键分支已加入中文注释。当前日志没有物理反馈与完整指令语义验收，因此保留 `not_observed` / `not_evaluated`；不会补造置信度真值。
