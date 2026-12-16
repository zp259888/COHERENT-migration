# T2 v2 苹果协同运输反馈验收

本包基于本地 T1 v20。建议先做正常运行，再做预算不足试验。两个试验都沿用原容器和验收标准，不需要安装 ROS 2。包内的 `T2-evidence-v2` 是本机 CPU 实验和历史回放记录，验证机产生的新日志单独保存。

## 1. 在验证机上运行

把 `T2-v2-standalone.zip` 放在验证机的 `/home/ps/fhb/Coherent`。沿用原来的 `sim-runtime`、容器和数据路径。在该目录中执行以下命令。

```bash
cd /home/ps/fhb/Coherent
unzip -n T2-v2-standalone.zip
COHERENT_REPO= TEST_ROOT="$PWD/sim-runtime" bash merom-video-t2-v2/run.sh all
```

本包自带本地 T1 v20 控制代码、T2 反馈代码、OmniGibson 0.2.1 项目模块和启动脚本。无需保留任何 Code-T1 目录或 T2 v1 文件。解压到同一目录即可。请继续使用验证机已有的 Isaac Sim、Docker 镜像、依赖、数据与资产。启动时先检查文件摘要，应出现 `T2_CODE_VERIFIED`，随后 `TEST_CODE` 路径以 `Code-T2-v2` 结尾。再次实验无需解压。请分别保存各次的 `OUTPUT_DIRECTORY`。

```bash
COHERENT_REPO= TEST_ROOT="$PWD/sim-runtime" bash merom-video-t2-v2/run.sh all skill-budget
COHERENT_REPO= TEST_ROOT="$PWD/sim-runtime" bash merom-video-t2-v2/run.sh all task-budget
```

脚本通过自身路径定位同级的 Code-T2-v2。若仿真环境放在另一目录，可用 `COHERENT_HOME` 指定环境根目录。保持 `COHERENT_REPO` 为空即可启用包内文件校验。保持原来的 GPU 选择方式，默认设备 1。

## 2. 判断是否通过

每次运行后打开对应 `OUTPUT_DIRECTORY` 下的 `feedback.txt` 和 `result.json`。容器使用直连调用。它能验证真实技能反馈和调度判断，原生 ROS 2 验证见第 4 节。

| 试验 | 预期表现 |
| --- | --- |
| 正常运行 | `t2_feedback.verified=true`、`plan_complete=true`、`halted=false`。当前苹果计划含 9 个子任务、21 批技能。整体目标另看顶层 `status=goal_verified` 和 `goal.json` |
| 技能预算不足 | `status=budget_verified`，`t2_feedback.verified=true`，`halted=true`，失败项 `status=timeout`、`info.limit_source=skill_budget` |
| 任务预算不足 | 同样停止后继，来源应为 `global_task_budget` |
| 真实技能失败 | 即使 `t2_feedback.verified=true`，仍可出现 `skill_failed`。检查 `failure_result` 中的阶段和原因，失败后不得再派发依赖命令 |
| 日志缺失、截断或与执行记录矛盾 | `verified=false`。原本通过的正常或预算试验降为 `feedback_unverified`，保留独立的物理失败诊断 |

`feedback-t2.jsonl` 保存每次派发、反馈与调度决定。`events.jsonl` 保存动作、参数、执行前后采样和技能结果。`execution-t1.jsonl` 保留原文件名，新增协议标识。复核时请保留前三个日志及 `result.json`、`feedback.txt` 和 `execution-budget.json`。正常任务另保留 `goal.json`。可用下列命令回放，将路径替换为对应实验目录。

```bash
OUT=/实际的/OUTPUT_DIRECTORY
python3 Code-T2-v2/OmniGibson/Benchmark/feedback_protocol.py "$OUT/feedback-t2.jsonl"
```

回放只读取日志并重新计算调度决定。正常结束时会显示 `advanced`、`halted`、`plan_complete` 和最后一条结果。日志截断或记录决策不一致会报错。它无法从历史记录还原缺失的物理过程。

## 3. 无 GPU 离线复测

只回放已有记录需要 Python 标准库。运行 CPU 测试需要 Python 3.10 或 3.12、NumPy、SciPy、PyYAML，并允许本机回环 TCP。录像适配测试还需要带视频编码支持的 OpenCV。以下命令从验证机的解压目录执行。第一条命令只做文件校验。

```bash
python3 -B merom-video-t2-v2/verify.py
B="$PWD/Code-T2-v2/OmniGibson/Benchmark"
python3 "$B/feedback_protocol.py" T2-evidence-v2/trials/v19-input.jsonl
python3 -B -m unittest discover -s "$B/tests"
COHERENT_TEST_REPO="$PWD/Code-T2-v2" python3 -B -m unittest discover -s merom-video-t2-v2
python3 -B "$B/tests/t2_loopback.py" "t2-cpu-$(date +%s)"
```

最后一条命令会新建目录并运行正常抓取、空抓、预算不足三个 CPU 用例。使用真实 TCP、实际执行器及桥接和调度回调。测试用消息类根据项目的 `.msg` 定义加载，DDS 话题由内存队列替代。

## 4. 可选的原生 ROS 2 验证

在已安装 ROS 2 Humble、colcon 和项目依赖的 Ubuntu 主机上使用。T2 改动了 `Action.msg`、`Result.msg`、`ResultInfo.msg`，需在新目录重新构建，旧消息不能混用。此用例无需 Isaac 或 GPU，使用独立 ROS 命名空间与本机随机端口。

```bash
cd /home/ps/fhb/Coherent
python3 -B merom-video-t2-v2/verify.py
export COHERENT_PATH="$PWD/Code-T2-v2"
cd "$COHERENT_PATH/OmniGibson/Benchmark"
bash ros2_hademo_ws/build.sh
source /opt/ros/humble/setup.bash
source ros2_hademo_ws/install/setup.bash
python3 -B tests/t2_native_ros.py
```

预期第一条移动成功、第二条空抓失败、第三条命令被阻止，打印 `PASS` 和日志路径。若使用原生完整仿真环境，构建后可另行执行 `bash run_ros2.sh Merom_1_int_Task1`。该入口和容器录像入口使用不同的仿真启动流程。

## 5. 协议和参数

- 协议版本为 `2.0`。一次运行分配一个 `episode_id`，每批分配唯一 `command_id`，同一条文本计划拆出的多批使用相同的 `subtask_id`。调度器同时检查任务、执行者、技能、目标和累计预算。
- 首个有效 `ready` 只启动首条派发。后续 `ready`、过期和错误标识消息不会消耗队列。启动、阶段变化、周期反馈属于 `progress`，多执行者批次还会发送 `member_end`。仅全体成员的匹配 `result` 均为 `succeeded` 才释放后继。失败、超时、未知或不完整终态均会阻止推进。
- `COHERENT_PROGRESS_STEPS` 默认 30 个活动仿真步，设为 0 仅关闭周期反馈。阶段变化与周期重合时只发一次。最后一步发生的阶段变化随终态返回。`sim_step` 按 T1 活动仿真步计数，不包含初始化、空闲和整体目标观测。`steps_used` 是本技能已用步数，`budget_remaining` 是任务剩余步数。
- 在 ROS 2 路径中，`COHERENT_FEEDBACK_TIMEOUT` 默认为 180 秒，从派发或最近一次有效新进度开始。连接中断或失去反馈时调度器会记为 `unknown`。预算耗尽记为 `timeout`。断线后不自动恢复。可用 `COHERENT_FEEDBACK_LOG` 指定每次运行独立的新日志路径。
- 每项结果的 `info` 保留结构化诊断和 T1 预算字段，显示文字单独生成。ROS 字段中的嵌套对象以 UTF-8 JSON 传输。`completed_progress` 记录实际可用的航点与验收帧数。`evidence` 仅透传显式提供的证据，默认空对象。原始物理诊断未接入规划器，视觉证据与真值隔离仍属后续工单。
