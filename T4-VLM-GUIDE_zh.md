# T4-VLM-v2.9 腕部视觉抓取与复验指南

本版沿用 v2.8 的腕部相机、连续 RGB-D 和 Franka 多视角搜索。验收时，VLM 识别可见夹持，本地算法测量相对运动与支撑区域变化。补看期间独立判断机械臂静稳和图像可用性。完成第 1 节后，后续各节均从项目根目录执行。

## 1　校验与配置

在原 Ubuntu 验证机上使用同一个 Bash 终端。沿用 Isaac Sim 2022.2.0、NVIDIA Docker、`coherent/isaac-og-base:2022.2.0-v1` 镜像、`sim-runtime` 依赖与数据集、资产及仿真密钥。压缩包包含项目代码、启动脚本、测试和校验清单。外部运行环境、API Key 和历史日志由验证机提供。

将 ZIP 和同名的 `.sha256` 文件放到下方目录。若目标目录已经存在，请保留原目录，改在新的空目录解压，避免混入旧文件。

```bash
export COHERENT_HOME=/home/ps/fhb/Coherent
cd "$COHERENT_HOME" &&
sha256sum -c T4-VLM-v2.9.zip.sha256 &&
test ! -e Code-T4-VLM-v2.9 &&
unzip -n T4-VLM-v2.9.zip &&
cd Code-T4-VLM-v2.9 &&
python3 -B merom-video-t4-v3/verify.py
```

确认出现 `T4_CODE_VERIFIED` 和 `376 files` 后再继续。保留已验证的 `TEST_ROOT`、`ISAAC_DIR`、`ASSET_DIR` 和 `OG_GPU_DEVICE`。启动器默认使用 1 号 GPU，单卡主机可执行 `export OG_GPU_DEVICE=0`。主机预检需要 NumPy，离线复算还使用 SciPy，完整录像测试需要 OpenCV。

```bash
export COHERENT_T4_MODE=vlm COHERENT_T4_FRANKA_MOUNT=wrist
export COHERENT_T4_WRIST_MOUNT="${COHERENT_T4_WRIST_MOUNT:-original}"
export COHERENT_T4_LIFT_SEGMENTS=4
unset COHERENT_T4_MODEL COHERENT_T4_STAGE
export COHERENT_VLM_URL=https://models.hunnu.edu.cn/v1/chat/completions
export COHERENT_VLM_MODEL=qwen4-35b-a3b
export COHERENT_VLM_TIMEOUT=45 COHERENT_SKILL_SECONDS=240
```

机械狗沿用已有的 `original` 或 `offset` 安装配置。Franka 相机固定在 `panda_hand` 腕部上方，随腕转动。无人机继续使用 `basket` 相机。相机数量不变。

**复用当前终端中已经可用的 Key。** `COHERENT_VLM_API_KEY` 和 `COHERENT_VLM_KEY_FILE` 只设置一个。文件方式使用仅含原始令牌的可读文件，建议权限 600。若两者都为空，下方命令会提示输入，不回显内容。只输入令牌，省略 `Bearer` 前缀。

```bash
if [[ -z "${COHERENT_VLM_API_KEY:-}" && -z "${COHERENT_VLM_KEY_FILE:-}" ]]; then
    read -rsp 'API Key ' COHERENT_VLM_API_KEY
    printf '\n'
    export COHERENT_VLM_API_KEY
fi
```

## 2　离线检查

在同一个终端的代码根目录依次运行。第一组不调用机器人、Docker 或 VLM。主机 Python 需要 NumPy、SciPy。光流诊断可用 OpenCV，缺失时仅记录不可用。完整回归还需已有测试依赖。

```bash
python3 -B merom-video-t4-v3/validate_mount.py &&
python3 -B merom-video-t4-v3/validate_transfer.py &&
python3 -B merom-video-t4-v3/validate_motion.py &&
python3 -B merom-video-t4-v3/validate_motion.py --settle
```

各项应有 `"verified": true`。最后一项复用同一套模拟执行器轨迹。正常样例只制动一次，达到 3 个连续静稳样本后显示 `ready`。注入恒定 0.502 rad/s 偏差的样例显示 `blocked / observation_velocity_disagreement`，只能申请诊断曝光。该值仅用于故障注入，不是控制阈值。模拟步数不要求在 Isaac 中相同。

若保留了 v2.8 调试包，解压后选择**同时含 planner、sensor、model、evaluation 的运行目录**。此项可跳过。

```bash
read -rp 'v2.8 原始运行目录 ' OLD
python3 -B merom-video-t4-v3/validate_motion.py --history "$OLD"
```

对 `fc9uowot` 记录，预期只看到一次抓后调用，步号为 `[50,198,212]`。第 292 步是补看超时的末帧，未发给模型。旧记录末帧测得的最大关节速率约 0.502 rad/s，剩余距离 0.436 mm，缺少逐关节时间序列，不能据此断定读数有偏差。新算法对同批 RGB-D 复算的原支撑区新露出比例为 39.94% 和 79.63%。它们分别相对第 198 步计算，不能相加。复算不调用模型，不改历史判决，也不证明新控制器已在真实仿真中通过。

## 3　服务预检与仿真健康检查

依次运行，失败时先处理当前步骤。保存每次终端打印的 `OUTPUT_DIRECTORY`。

```bash
bash merom-video-t4-v3/run.sh preflight &&
bash merom-video-t4-v3/run.sh preflight-temporal &&
bash merom-video-t4-v3/run.sh preflight-source &&
bash merom-video-t4-v3/run.sh health
```

| 步骤 | 成功标志 | 验证内容 |
| --- | --- | --- |
| `preflight` | `preflight` 为 `passed` | 接口、双图输入及末图定位 |
| `preflight-temporal` | `preflight_temporal` 为 `passed` | 两臂三张图的五项可见证据格式 |
| `preflight-source` | `preflight_source` 为 `passed` | 来源定位、裁剪复核、错源、空源和遮挡 |
| `health` | `health_passed` | 仿真、相机、深度、腕部位姿及接触接口 |

三种预检仅向服务发送合成图。查看对应目录内 `report.json` 的 `stage`、`error`、`checks` 和 PNG，可定位失败用例。`invalid_key` 常见于令牌中有空白，`ambiguous_key_source` 表示配置了两种凭据，`http_401` 表示服务拒绝认证。预检运行于宿主机，真实任务运行于容器，两者都需要能访问 API。`health` 不验证 Key。模型服务可能因采样或服务状态返回不同结果，请保留每轮记录。

## 4　分段运行真实仿真

每次命令从初始场景独立启动，使用同一套相机、同一条技能路线和同一组安全、视觉、物理核验条件。每次都要付出仿真和模型调用开销。可逐条执行，也可复制整个命令块，失败会阻止后续运行。建议在同一台验证机上固定模型、相机安装、场景、资产、GPU、抬升分段和预算。保存各次输出，重复测试时分开统计接口失败、观测失败、执行失败及最终成功。

```bash
COHERENT_T4_STAGE=pick bash merom-video-t4-v3/run.sh all normal &&
COHERENT_T4_STAGE=handover bash merom-video-t4-v3/run.sh all normal &&
COHERENT_T4_STAGE=receive bash merom-video-t4-v3/run.sh all normal &&
COHERENT_T4_STAGE=full bash merom-video-t4-v3/run.sh all normal
```

| 阶段 | 通过后停止的位置 | 验收标志 |
| --- | --- | --- |
| `pick` | 机械狗完成抓取、抬升和验收，尚未搬运 | `stage_verified`，累计 5 个技能 |
| `handover` | 完成装载和飞行，无人机已落桌 | `stage_verified`，累计 15 个技能 |
| `receive` | Franka 完成来源检查、抓取和抬升验收 | `stage_verified`，累计 17 个技能 |
| `full` | 完成最终放置和独立目标验收 | `goal_verified`，累计 22 个技能 |

验收还要求命令退出码为 0。前三段为前缀验证，没有完整任务成功标记。默认不设置 `COHERENT_T4_STAGE` 时，原命令 `bash merom-video-t4-v3/run.sh all normal` 仍执行完整路线。分段运行不能在上一段的仿真状态上接着跑。

## 5　抓取验收与主动补看

1. **抓前定位。** 机械狗和 Franka 都用各自的腕部 RGB 与深度确定抓取位置。Franka 先定位来源和目标，再用全图与裁剪图确认目标归属。证据不足时，张爪状态下最多观察 5 个视角，最多移动 4 次。历史视角帮助选方向、发现矛盾，只有当前通过检查的视角能提供抓取点。没有安全候选或超出预算时停止。
2. **等待稳定。** `pre` 表示实际通过定位的最后一帧，可能是 `before`、`pre_retry` 或 `pre_view3` 至 `pre_view5`。`k3` 是闭爪锚点，`k5` 是抬升结束帧。本地连续跟踪抬升过程。技能完成时，`k5` 之后须有连续 3 个物理步的腕部相机位姿样本，各样本相对末步位置差不超过 6 mm、姿态差不超过 4°。未稳定或三张图缺少可辨变化时停止验收，保留原因。
3. **按传感器能看到的事实判断。** VLM 只接收抓前、闭爪、最新三张 RGB，报告目标身份 `target_identity`、是否在指间 `between_fingers`、可见滑脱 `slipping`、遮挡 `occlusion` 和支撑参照 `support_view`。支撑参照可填 `gap`、`same_site`、`obscured` 或 `unknown`。看不见底部不能判目标仍在原地。VLM 不负责估计真实三维随动。自然语言理由只留档。编码器、RGB-D 跟踪和图像质量均在本地检查。
4. **原支撑区域变化。** 以抓前视觉定位、目标尺度和 K3 深度为基准，在腕部标定坐标中拟合局部支撑平面。将 K3 时被目标表面遮住、后来露出支撑面的采样点，除以整个核心区域的采样点数，得到 `revealed_fraction`。同时复核参考环、纹理、平面变化、有效覆盖和静止残留。缺乏配准条件、支撑移动或画面缺深度时记为 `unknown`，不凭空推定目标已离开。
5. **证据融合。** 可见夹持明确且连续深度随动通过时，底部被挡不构成否决。模型总体不确定但结构化字段明确为同一目标、仍在指间、无滑脱且遮挡可接受时，仍需强跟踪加可见间隙或已配准的支撑区露出。若首轮明确见到目标留在原位而深度指示随动，须用新视角再次确认夹持，同时确认间隙或强跟踪与新露出区域。明确滑脱、错物、夹空、编码器异常、静止反证和模型接口错误均不能靠露出面积放行。光流在决策完成后记录，不决定补看、选向或验收。
6. **持物最多补看一次。** 仅对可补证的遮挡、局部表面缺失或视觉冲突申请补看。在直退和相机横向偏移不超过 4 mm 的候选间比较支撑区露出、背景参照和目标保留。缺少可靠增益时优先直退。两臂仍各自执行工作空间、碰撞、运动学、关节、夹爪与接触检查。没有安全路径就停止。
7. **到位后保持。** 进入目标容差后，按当前关节位置下发一次保持和零速度目标，停止追逐旧的逆解目标。用仿真时间计算关节差分，核对实测速率、腕部位移和转角、累计漂移及夹持状态。连续 3 个样本同时合格才有运动许可，实测速率和差分阈值为 0.08 rad/s。单次动作最多 80 步，到位后另有 0.80 s 静稳预算，两者取先到者。末端位姿稳定但速度持续不一致时，在满足额外静稳和接触条件后可以采诊断帧，`capture_only=true` 时即使 VLM 返回成功也禁止搬运。速度突跳、时钟异常和失去接触不能走这条通道。
8. **新观测必须提供新证据。** 第二组送图前，校验换位距离、末三步 `ks1 → ks2 → after` 的相机、帧序及 RGB-D 稳定性，以及相对首次验收的真实画面变化。两张静稳采样只留在本地。位置到位、运动静稳和图像有效是三个独立条件。

| 场景 | 第一次抓后请求 | 第二次抓后请求 |
| --- | --- | --- |
| 一次完成验收 | `[pre, k3, after]` | 无 |
| 申请补看 | `[pre, k3, k6]`，其中 `k6` 保存第一次稳定帧 | 仅获有效新视角时发送 `[pre, k3, after]` |

## 6　核对实际输入与失败阶段

将 `all normal` 输出的目录路径粘贴到提示处，只粘贴等号后面的路径。不要混用 `health` 或预检目录。

```bash
read -rp 'all normal 的 OUTPUT_DIRECTORY ' OUT
cat "$OUT/feedback.txt"
python3 -B -S OmniGibson/Benchmark/t4_audit.py "$OUT"
```

用浏览器打开 `$OUT/evaluation/review.html` 查看逐帧证据。`result.json` 里先看 `status` 和 `phase`，再看 `t4_evidence.wrist_diagnostics` 的 `temporal_requests`、`skip_reason`、`fusion_reason`、`fused_state`。若 Franka 没有开始抓取，查看 `t4_evidence.source_diagnostics` 的实际搜索视角和每轮原因。结合 `arm-pose-diagnostics.json`、`camera-diagnostics.json` 与 `execution-t1.jsonl` 区分相机问题、动作未完成和验收未通过。

有完整抓取记录时运行前两项。执行到 Franka 来源检查后可运行第三项。命令仅复算已有记录，不会再次请求 VLM 或执行机器人动作。

```bash
python3 -B merom-video-t4-v3/validate_motion.py --history "$OUT"
python3 -B merom-video-t4-v3/replay_wrist.py "$OUT"
python3 -B merom-video-t4-v3/replay_source.py "$OUT"
```

在 `validate_motion.py --history` 输出中，逐条核对 `checks[].post_requests`。

- `roles` 应符合上表，`uses_accepted_pre` 应为 `true`。`steps` 是各图片对应的仿真步，首轮 `endpoint_after_lift_steps` 至少为 3。
- 若补看成功，第二组末图的步号应更大，`uses_terminal` 应为 `true`。`k5` 与稳定末帧可能像素相同，机器人静止时应结合步号、采样记录与整组图判断。原始图片在 `planner/rgb/`，深度在 `sensor/`，请求记录在 `model/decisions.jsonl`。
- 复算通过表示证据可重现。任务是否成功仍看 `all normal` 的最终状态。失败过早时可能没有完整序列或来源检查，此时先查 `feedback.txt`、`events.jsonl` 和 `console.log`。

查看 `checks[].support_recomputed` 和 `checks[].observation`。在 `evaluation/truth.jsonl` 的 `observation_traces` 中按补看起始步号保存控制读数，包含逐关节名称、位置、实测速率、位置差分、腕部位姿和控制时钟。这些记录仅用于离线排查。图像若不稳定，只有一轮抓后请求也可能是正确行为。

| 记录 | 判断和下一步 |
| --- | --- |
| `motion_phase=move` 并出现 `observation_motion_timeout` | 查看末端剩余距离、实际移动量、路径检查、关节命令和步数 |
| `observation_settle_timeout` | 已进入保持但未静稳，查看 `test` 中的关节差分、漂移、腕部抖动或速度异常 |
| `observation_velocity_disagreement` | 对照 `fastest_joint`、`measured_rad_s`、`difference_rad_s`、时钟和速度通道索引。诊断帧无法恢复运动权限 |
| `unsteady_images` 或 `insufficient_view_change` | 检查三帧顺序、深度覆盖、画面差异和新视角位移。禁止复用旧图 |
| `unregistered_support` 或 `insufficient_coverage` | 检查局部参照、遮挡与平面质量，按未知处理 |
| `model_error` | 检查三图服务预检、超时和 JSON 字段。没有回退到全知模式的入口 |

## 7　导出调试包

```bash
python3 -B merom-video-t4-v3/pack_debug.py "$OUT"
```

若要同时附上一次预检，改用下方命令。仅有预检目录时可单独传 `"$PREFLIGHT"`。

```bash
read -rp '预检的 OUTPUT_DIRECTORY ' PREFLIGHT
python3 -B merom-video-t4-v3/pack_debug.py "$OUT" "$PREFLIGHT"
```

工具在主目录生成 `T4-VLM-v2.9-debug-*.zip` 并打印路径，按白名单收集已有日志、位姿诊断、关键帧、深度、第一与第三视角视频和离线评测记录。请核对文件计数。若运行在生成 `manifest.json` 之前中断，导出器无法确认版本。导出不会上传文件。分享前请检查画面、路径和评测数据，切勿附上密钥文件。

## 8　离线回归和使用边界

以下测试不调用远程服务。`test_runner.sh` 使用模拟的 Docker 调用。相机安装几何、合成 RGB-D 及模拟执行结果不能代替真实仿真验证。

```bash
python3 -B merom-video-t4-v3/validate_mount.py &&
python3 -B merom-video-t4-v3/validate_transfer.py &&
python3 -B merom-video-t4-v3/validate_motion.py &&
python3 -B -m unittest discover -b -s OmniGibson/Benchmark/tests &&
python3 -B -m unittest discover -b -s merom-video-t4-v3 &&
bash -n merom-video-t4-v3/run.sh &&
bash merom-video-t4-v3/test_runner.sh
```

**非全知边界。** 远程模型只接收公开任务描述、判断规则和所需的机器人 RGB 图像或裁剪。深度、标定及本体读数保留在本地。视觉策略无法读取目标真值位姿、分割 ID、接触对象名称、绑定状态、第三视角、技能成败标签或评测真值。技能可使用匿名指端接触信号。物理接触辅助、仿真安全联锁和独立裁判仍能读取必要的仿真状态，并可阻止动作或判失败。它们不能向视觉策略补发抓取点或将未知改为成功。

**迁移边界。** 两臂共用判断流程。`COHERENT_T4_TARGET`、`COHERENT_T4_PICK_SUPPORT`、`COHERENT_T4_SOURCE` 和 `COHERENT_T4_DESTINATION` 仅修改识别名词。启动器仍运行 Merom 固定路线，使用已知导航站位、会合与放置区、机器人自身定位及共享的无人机位置。迁移到其他任务还需适配路线、机器人标定和夹爪运动学，另行验证遮挡、支撑面和目标可辨性。当前演示的结果不能证明跨场景成功率。
