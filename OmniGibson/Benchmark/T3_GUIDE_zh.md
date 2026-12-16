# T3 v2.1 苹果协同运输验证指南

本包从本地 T3 v2 复制并修改，包含完整的 Code-T3-v2.1 和 merom-video-t3-v2.1。保留原有验证环境、资产目录和 T2 反馈协议。无需旧版代码或联网，原版目录可留作对照。

## v2.1 标签修正

全局预算在命令开始前耗尽时，执行器先确定 timeout 终态，再计算到位标签。零步且未启动的命令记录为 not_evaluated。技能执行了接近动作但未到位时仍记录为 not_arrived。主机审计会拒绝把全局预算不足导致的零步未启动误记成未到位。动作、物理参数、步数上限和验收阈值沿用 v2。两个一步限额用例在第 2 条命令停止，均没有最终目标观测，也无需生成 goal.json。

v2 的三次验证机记录仍按原版本保留。v2.1 的结果来自离线测试与模拟容器入口，真实 GPU 运行记录需单独标明版本。

## 在原验证机运行

将 T3-v2.1-standalone.zip 放到 /home/ps/fhb/Coherent。首次使用时在此目录解压。若目录中已有同名 T3 文件，先放到另一个干净目录，避免版本混用。启动时会检查文件摘要，发现差异会停止并保留本地文件。

```bash
cd /home/ps/fhb/Coherent
unzip -n T3-v2.1-standalone.zip
COHERENT_REPO= TEST_ROOT="$PWD/sim-runtime" bash merom-video-t3-v2.1/run.sh all
```

原有 Docker 镜像、Isaac Sim 2022.2.0、sim-runtime 和 assets 仍需在验证机上。默认沿用 GPU 1，可用 OG_GPU_DEVICE 指定。若在单独的新目录解压，可把 COHERENT_HOME 设为 /home/ps/fhb/Coherent 并用 TEST_ROOT=/home/ps/fhb/Coherent/sim-runtime，脚本仍优先读取本包代码。

本次先复测正常运行。若接管仍失败，先保留这次的整个输出目录，两个预算用例可以后续再测。

## 本次重点

1. 第 10 条技能释放苹果。第 11 条为 Aliengo 撤臂，先以实测夹爪位姿为基准竖直抬升 90 毫米，再回到初始姿态。回位目标仍需通过原有位姿检查。若苹果离开载篮或漂移超过 15 毫米，立即停止。
2. 第 12 条 quadrotor_set_attached_prim_path 负责载篮接管。先确认夹爪与载篮原点的水平距离至少 180 毫米，再复核落稳、支撑和自由稳定。建立约束后仍须连续 5 帧通过检查。第 13 条才允许起飞。
3. 正常时在 result.json 查看 t3_verification.handover。失败时优先保留 feedback.txt、result.json、events.jsonl、feedback-t2.jsonl、execution-budget.json 和 t3-policy.json。接管相关技能的 info.verification 中包含 binding_trace、binding_issues 和可用的 joint_frames。诊断轨迹含局部位置、接触对象、速度和角速度。若能获取，另保留第三视角录像和 native.log.gz。
4. 本版本的复测记录见 T3-evidence-v2.1。可保留 v2 便于对照，启动命令请使用 v2.1 文件夹。

## 后续预算回归

```bash
COHERENT_REPO= TEST_ROOT="$PWD/sim-runtime" bash merom-video-t3-v2.1/run.sh all skill-budget
COHERENT_REPO= TEST_ROOT="$PWD/sim-runtime" bash merom-video-t3-v2.1/run.sh all task-budget
```

每次输出到独立的 sim-runtime/logs/merom-video-t3-v2.1-* 子目录。终端会打印 OUTPUT_DIRECTORY。直接调用路径与 ROS 使用同一验收器，本命令仅覆盖直接调用。

## 核对结果

| 场景 | 应核对的证据 |
| --- | --- |
| 正常 | result.json 中 status 为 goal_verified，health_after 为 passed，t2_feedback.verified 和 t3_verification.verified 均为 true。当前计划有 22 条技能，最后一条为 franka_verify_apple_goal。实际总步数允许变化。 |
| 技能限额 | budget_verified，test_scope 为 budget_mechanism_only。正常的第一条准备动作完成后，移动执行 1 步并因 skill_budget 超时。 |
| 全局限额 | budget_verified，累计仅 1 步。第二条命令派发后未开始，技能耗时为 0，global_task_budget、pre_execution、execution_started=false 和 operation_started=false 应同时出现。 |
| 证据不足 | 记录 reobserve 过程，持续冲突或遮挡返回 unknown，预算先耗尽则 timeout。失败或未确认均停止后继命令。 |

建议分别保留每个运行目录的 result.json、feedback.txt、feedback-t2.jsonl、events.jsonl、execution-budget.json、t3-policy.json 和存在时的 goal.json。异常时再保留 native.log.gz、manifest.json、video.json、画面与 execution-t1.jsonl。不同运行的文件不要混放。

## 怎么解读验收

- 配置位于 Code-T3-v2.1/OmniGibson/Benchmark/t3_policy.json。参数版本 merom-apple-t3.2.1。每个终态带版本和配置 SHA-256。PhysX 和 USD 数据用于评测，未训练视觉模型。当前简化运动和辅助固定关节仍在使用。
- 每次完成物理步后计数，补观测和最终稳定窗口都计入技能与全局限额。初始化和场景健康检查另计。全局与技能同时耗尽时优先报全局。默认任务 20000 步，单技能 1200 步。
- 在 events.jsonl 的 skill_end 中看 info.verification。sufficient、marginal 均允许后续操作，not_arrived 不能进入操作。未获预算的零步派发记 not_evaluated。到位包含航点后实测位姿复核和操作前角色、目标、可达范围检查。半径承担粗筛，仍须通过控制器的 IK 和接触检查。
- 抓取按首次闭爪、装篮按开始下放、最终放置按开始下降分割操作步数。arrival_steps 是当前技能内到操作起点之前消耗的步数，operation_budget_at_start 取当时两种剩余额度的较小者。操作是否启动看 info.operation_started，技能是否开始调用看 info.execution_started。仅移动不计作抓取或放置。
- Aliengo 和 Franka 均要求两指接触、足够提起、相对位置稳定和单一持有者。装篮读取 /World/quadrotor_0/basket 刚体与网格实际范围。在验证落稳、支撑、发送方释放、自由稳定后才允许绑定，绑定后再检查 5 帧。重点看 before_bind_m、basket.apple_local_m、max_bind_shift_m 和 max_payload_drift_m。接管位移上限 40 毫米，飞行相对漂移上限 20 毫米，还必须始终在有效区内。两者均为本版本工程阈值，需要实机日志复核。
- 最终目标检查四面围挡、允许的支撑物、中心误差不超过 40 毫米、支撑间隙绝对值不超过 1 毫米、完全释放和连续 20 个稳定刚体样本。浅篮原生 Inside、OnTop 可能均为 false，独立物理证据满足时仍可通过。原生肯定而实测不符时先补观测，最多补 3 步。只有列表结束不能通过验收。
- 运行中出现异常时，优先看首次非成功的 skill_end、reason、verification 和对应画面。T3 负责停止与留证，后续恢复属于 T5。

## 离线复测

用已安装 NumPy 和 SciPy 的 Python 环境在解压根目录运行。回环测试只使用本机 TCP。

```bash
python3 -B merom-video-t3-v2.1/verify.py
python3 -B -m unittest discover -s Code-T3-v2.1/OmniGibson/Benchmark/tests
python3 -B -m unittest discover -s merom-video-t3-v2.1
python3 -B merom-video-t3-v2.1/t3_trials.py t3-local-cpu
```

T3-evidence-v2.1/cpu 是利用 T2 正常日志中的动作边界、技能时长、终态位姿、接触数据和目标测量构造的 CPU 实验。中间动态、关节状态与最终稳定采样由测试装置提供。recorded_jump 使用 v1 实测的绑定前后位置。完整 CPU 场景的步数沿用历史时长，竖直撤臂动作另由控制器单测覆盖。T3-evidence-v2.1/tcp 是回环与历史记录复核。真实 GPU 接触、载篮运动、视频和原生 ROS 2 仍需在对应环境单独验证。
