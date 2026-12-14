# PEFA 基线稳定化与实验记录

这份改动用于 COHERENT 的 PEFA 符号环境实验。它不启动 Isaac Sim/OmniGibson，不提供 RGB 观测，也不能证明真实机器人执行成功。

## 改了什么

- 共用解析模块 `src/experiment/planner_protocol.py` 支持 `**YES I CAN.**`、代码块、单个选项字母及候选动作文本。拒绝不存在的动作、多个动作以及相互冲突的字母和动作，不随机补动作。
- 修复 PEFA 中短拒绝回答越界、未定义的 `message`、无效 Oracle 指令后的机器人索引异常，以及所有异常统一归因给 Oracle 的问题。
- PEFA、PEFA_wo_history、CRMS、DRMS 使用同一动作解析器；PEFA 与无历史版本使用同一机器人回答流程和 Oracle 格式解析器。其他方法的批量实验记录/API 适配尚未迁移，不能据此宣称已完成四种方法的公平实验。
- 保留 Oracle 推理、指令提取、机器人推理、动作选择、judge 的原有顺序；没有加入额外模型重试、自动换机器人或故障恢复策略。无合法动作时不再请求 judge 声称“无动作已完成任务”。网络层仍最多尝试三次。
- `--top_p` 现在实际传入 API。历史日志中这个参数曾未生效；旧实验和新实验应分开保存。仍保留原有预算：`rounds <= 2*GT` 内成功才计为成功；第 `2*GT+1` 轮即使目标满足，也计为超预算，原始目标状态另行记录。
- 每次重复运行深拷贝初始任务；每轮保存独立图快照，防止后续状态覆盖历史。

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
  --config configs/glm53_simple.json \
  --config_name glm53_existing_simple_v1 \
  --oracle_prompt_path ./prompt/oracle_prompt_qwen_simple.txt \
  --task 2 --repeat 1 \
  --log_dir ./log/baseline
```

上述 `oracle_prompt_qwen_simple.txt` 沿用你 Ubuntu 上的文件，本改动包不会覆盖它。新增的 `oracle_prompt_simple_v1.txt` 是单独的提示词版本，不能假定与旧文件逐字相同；不指定 `--oracle_prompt_path` 时，simple 配置使用新增版本。

成功的模型回答不保证每次运行都成功。以 `result.json` 中的 `success`、`termination_reason` 和逐轮证据判断，不以 API 返回 200 判断任务完成。

## 小批量检查

单任务正常后，在相同配置下运行三个任务，各重复三次：

```bash
python main.py \
  --config configs/glm53_simple.json \
  --config_name glm53_existing_simple_v1 \
  --oracle_prompt_path ./prompt/oracle_prompt_qwen_simple.txt \
  --task 2 4 9 --repeat 3 \
  --log_dir ./log/baseline
```

原始提示词作为独立对照：

```bash
python main.py --config configs/glm53_original.json --log_dir ./log/baseline
```

这是 3 个任务 × 3 次运行的小规模检查，不是论文全部任务。需要其他环境时使用 `--env env1 --task ...` 明确选择。命令行参数优先于 JSON 配置。温度为 0 也不代表远程 API 完全确定；模型 ID 固定也不能阻止服务商更新模型。因此同时记录运行时间、返回的模型标识和响应 ID。

## 结果在哪里

每个命令创建唯一目录 `log/baseline/<UTC时间>-<随机ID>/`，不会接着写入旧实验：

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
  events.jsonl             每行一个事件；原始请求/回答、解析、动作、图变化、验收
  trajectory.json          每轮独立的状态快照
  result.json              本次任务结果、轮次、动作数、API 次数和 token 用量
```

`rounds` 是决策循环次数，一轮可能包含多次 API 请求。`valid_actions` 是返回给执行层的合法动作数；`executed_actions` 是调用环境执行接口的次数，含抛出执行异常的尝试；`completed_transitions` 是执行接口正常返回次数。动作是否达成效果，需再看 `subtask_validation`。`no_action_rounds` 是未发出执行调用的轮次，不应作为技能执行失败数。

`api_request` 事件保存实际发送的提示词与参数；`api_response` 保存原始文字、finish_reason、响应模型及 token 用量；`capability_result` 和 `action_parse_result` 保存解析证据。所有事件带有运行、任务、重复编号及轮次。记录过程不写入 API 请求头或 API key，并对运行密钥做文本替换。`billing_cost: null` 表示费用未知，不能把旧代码中的 cost=0 解读成免费。

## 失败分类

| failure_category | 含义与判断依据 |
|---|---|
| `model_output_invalid` | 没有得到可执行的合法指令，如身份/ID 不一致、格式不符、拒绝执行、候选表为空、输出多个动作；具体看 `failure_reason`。它不自动等同于推理错误。 |
| `parse_error` | 解析程序自身抛出异常；普通格式不合规返回 rejected，属于上一类。 |
| `execution_error` | 合法动作已提交，但符号环境执行接口抛出异常；可能已有局部修改，因此结束该次任务，保留前后图，不在受污染状态上继续。 |
| `subtask_validation_failed` | 执行接口正常返回，但所选原子动作的符号后置条件不满足，例如 open 后仍是 CLOSED。 |
| `api_error` | SDK 请求失败，含认证、限流、连接等；单独记录，不归入模型推理错误。 |
| `program_error` | 其他程序异常，不冒充上述任何一种模型/机器人错误。 |

`round_budget_exceeded` 是任务的终止原因，不是某一轮的技能失败。目标尚未全部完成的正常中间步骤，也不是验收失败。

目前验收范围明确为 `selected_action_symbolic_effect`：例如 grab 检查 HOLD，putinto 检查 INSIDE 且机器人不再 HOLD。Oracle 自然语言指令的完整语义验收标记为 `not_evaluated`；物理执行标记为 `not_observed`。judge 输出只保留为模型陈述，不充当验收真值。后续接入物理仿真和传感器证据时，需要扩展执行反馈与验收器，不能直接用当前标签训练真实机器人空间/任务置信度。

离线测试覆盖真实任务图、Markdown 回答、两轮无动作后五次有效执行、独立重复运行、超预算边界、解析程序故障、执行异常、符号效果验收失败、API 错误和密钥隐藏。它们不调用真实 GLM，也不提供 GLM 成功率。

数据检查发现 `env3` 的任务索引 18 含重复节点 ID，选择该任务时会在 API 调用前明确报错；本次没有修改数据集，也没有悄悄跳过该任务。
