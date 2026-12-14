# T1 v20 最终验收

把 `T1-v20-container-place.zip` 放到验证机的 `/home/ps/fhb/Coherent`，运行正常任务。

```bash
cd /home/ps/fhb/Coherent
unzip -o T1-v20-container-place.zip
COHERENT_REPO= TEST_ROOT="$PWD/sim-runtime" bash merom-video-t1-v20/run.sh all
```

首次运行自动创建 `Code-T1-v20`，优先复制 `Code-T1-v19`，旧目录保持原样。若缺少 v19，依次查找 `Code-T1-v18`、`Code-T1-v15` 和 `Code-T1` 补齐平台文件。控制台的 `TEST_CODE` 应以 `Code-T1-v20` 结尾。重复实验只运行最后一行。

## 看结果

打开 `OUTPUT_DIRECTORY` 下的 `result.json`。正常任务只有 `status` 为 `goal_verified` 才算整项通过。在 `feedback.txt` 查看 `verification_basis`。

| 字段值 | 含义 |
| --- | --- |
| `native` | 仅原生关系成立 |
| `physical_containment` | 仅物理几何证据成立 |
| `both` | 两种证据都成立 |
| `none` | 最终条件未通过，查看 `goal_blockers` 和 `physical_issues` |

## 验收条件

v19 与 v20 的控制代码相同。开爪时仍要求底部间隙为 0–5 毫米。全部技能完成、苹果解除夹持且无搬运约束、归位后苹果稳定、仿真健康检查通过，都是整项成功的必要条件。稳定性仍检查 20 个有效刚体样本，要求最大两点距离小于 30 毫米、最大线速度小于 0.05 米/秒、最大角速度小于 0.5 弧度/秒。

v19 要求目标藤篮的 `Inside` 或 `OnTop` 为真。v20 保留该条件，并增加一条可独立证明苹果已放入目标藤篮的路径。归位后，在稳定性采样结束时重新测量，以下四项必须同时成立。

1. 从苹果底部对应位置沿水平四个方向都检测到目标藤篮内壁。
2. 苹果刚体原点与篮筐包围盒中心的水平距离不超过 40 毫米。
3. 支撑面来自目标藤篮，或来自四面篮壁内的指定餐桌。其他桌面不算。
4. 苹果底部与实测支撑面的间隙绝对值不超过 1 毫米。该容差仅用于静置后的接触验收。

缺测或无效数据不能通过几何验收。`goal.json` 保存原始关系、测量值、判定依据和稳定性样本。汇报实验时可分别统计 `native_relation_verified` 与 `physical_containment_verified`。若目标条件已通过但整项未通过，检查 `health_after` 和运行状态。
