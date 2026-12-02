# 研究数据精简存储与整理

本更新建立在反馈 v3 之上，仅改变存储与导出，不改变模型调用、提示词、动作解析、失败分类或任务成功预算。原始反馈 schema 仍为 3，分析归档版本为 coherent-storage-1。

## 实测与保留原则

你的 task4、task9 各三次运行，共 6 次试验、59 个决策轮次。原目录为 6.39 MB，其中 events.jsonl 4.37 MB、trajectory.json 0.75 MB、env0.txt 0.37 MB。提示词、观测、前后状态图在多个位置重复出现。精简版本约 0.71 MB，减少约 88.9%；84 个原始文件的内容均可逐字节恢复，未删除失败轮次或缩短回答。数值采用十进制 MB。

按研究计划，本阶段采用“小索引 + 原始归档”：分析时读小索引，复核原话、状态或请求时按引用读 raw.zip。压缩率来自当前文本与符号图，未来 JPEG/视频本身已压缩，不能套用相同压缩率。

## 每个批次的七个文件

| 文件 | 用途 |
|---|---|
| overview.json | 批次及分任务统计，不重复嵌入全部试验结果 |
| episodes.jsonl | 每次试验一行：任务、重复编号、成功、轮次、动作数、预算、失败统计、API 用量、整次记录耗时 |
| decisions.jsonl | 每轮一行：分配对象、指令、动作、派发前预算、执行及验收结果、失败/诊断、原始证据引用 |
| feedback.txt | 六次试验统一的简短人读记录，包含试验编号和轮次 |
| metadata.json | 原实验配置、模型、代码指纹与提示词哈希；内容来自原 metadata |
| raw.zip | 全部原始文件：原 metadata、summary、提示词、代码快照、环境、task、events、env0、feedback、trajectory、result 等 |
| manifest.json | 存储版本、索引生成代码哈希、所有原始文件和分析文件的 SHA256、大小、研究适用范围 |

原始数据没有“只保留失败”的采样偏差。现有重复的原始文件进入 ZIP 后不常驻为多个展开副本；既有工具需要旧目录结构时可以完整恢复。所有现有 evidence_ref 行号在原始 events 文件内保持不变；新索引引用同时注明 archive、member、line。

## 今后的实验自动使用精简存储

在现有成功运行命令上增加 `--storage_mode compact`，例如：

```bash
conda activate /home/ps/fhb/Coherent/conda-env
cd /home/ps/fhb/Coherent/Code/src/experiment/PEFA
python main.py \
  --config configs/glm53_feedback_v3.json \
  --config_name glm53_existing_simple_feedback_v3 \
  --oracle_prompt_path ./prompt/oracle_prompt_qwen_simple.txt \
  --task 4 9 --repeat 3 \
  --storage_mode compact \
  --log_dir ./log/baseline-v3
```

继续使用已设置 OPENAI_API_KEY 的终端。运行中仍按原逻辑写入原始文件；整批结束后创建 `<run_id>-compact/`，逐文件验证归档后，才按清单收起本批次展开文件。它不处理其他批次。模型调用、各轮动作和失败判据不变；时间比较应使用记录内时间，不包含结束后的压缩耗时。

省略参数仍为 `full`，便于兼容现有工具。中途终止的批次保留展开文件，不自动删除。归档校验失败时停止处理并保留原始数据；收起阶段若异常，已验证归档仍可完整恢复。运行时临时占用仍接近原始体积，节省的是已完成批次的长期占用。

## 整理已有日志：不改变源目录

传入包含 metadata.json、summary.json、prompts/、code_snapshot/ 和各次试验文件夹的完整批次目录。不要只传某个 repeat 文件夹。

```bash
python log_storage.py pack \
  --batch-dir ./log/baseline-v3/你的批次目录 \
  --output ./log/compact/新的批次目录
```

输出目录必须不存在，而且不能是源目录的父目录或子目录。工具读取全部原始文件，只写新输出目录，不删除历史源文件。保留两套目录时总占用会暂时增加；日常整理可使用精简目录，原目录作为已有备份另行管理。

校验、查某轮、完整恢复的命令分别是：

```bash
python log_storage.py verify --dataset ./log/compact/新的批次目录
python log_storage.py show --dataset ./log/compact/新的批次目录 \
  --attempt env0-task9-repeat03 --round 5
python log_storage.py restore --dataset ./log/compact/新的批次目录 \
  --output ./log/restored/新的恢复目录
```

restore 写入一个新的独立目录，不覆盖现有文件；恢复后原来的 replay_feedback.py 等工具可直接使用。ZIP 也可用常规解压工具查看，但上述恢复命令会先检查哈希。

## 对照研究计划：哪些现在保留，哪些以后采集

| 研究需求 | 本阶段保留的数据 | 尚缺的实际采集内容 |
|---|---|---|
| 整体任务表现 | 成功/终止原因、GT、决策轮次、执行调用数、API 用量、试验墙钟时间 | 物理技能耗时、能耗；API 时间不能替代物理执行时间 |
| 分工与约束 | 被选机器人、当前动作候选的原始证据、指令、拒绝和失败记录 | 全部候选机器人/小组、角色、显式技能/资源/依赖约束检查结果 |
| 空间置信度 | 派发前该机器人可见的符号观测与证据引用 | 派发前 RGB/位姿/力反馈、规定到位预算、未到位/边缘到位/充分到位标签及判定依据 |
| 任务置信度 | 动作执行状态、符号效果、完整指令验收状态 | 已到位条件、剩余技能预算、持久子任务 ID、独立子任务验收标签 |
| 故障恢复 | 全部拒绝/失败轮次、后续决策、完整前后图和原始回答 | 故障 ID/类型/注入节点、恢复 episode、影响任务、局部修复/再分配决策 |
| 交接与资源 | 能复核交接动作的状态证据 | 显式交接/同步事件、资源锁与冲突、机器人等待起止时间 |
| 概率校准 | 原记录完整留存，不凭结果补造概率 | 派发前两阶段分数、融合分数、模型/特征版本及对应的独立真值 |

`subtask_id`、`arrival_label`、`subtask_acceptance_label` 暂为 null，`confidence_training_eligible=false`。这不是把所有样本标为负类，而是说明当前不能直接用于空间/任务置信度监督训练。`action_validation=passed` 只说明符号动作后置条件满足，不等同于整段指令验收，更不等同于物理验收。

决策的唯一键为 sample_id（run_id + 原 decision_id）；trial 用 run_id + attempt_id。当前程序没有独立持久子任务，不能将每轮 decision_id 冒充子任务 ID。`rounds_remaining_before` 使用原程序 2×GT 决策轮次预算；它不是研究计划中的到位动作预算或技能执行预算。

发生能力声明冲突时，主分类仍保持 v3 规则；环境中其他潜在原因可从原始图复核。本更新不重标历史根因，也不补入尚未验证的新分类。

## 导出待标注样本

```bash
python log_storage.py export-samples \
  --dataset ./log/compact/新的批次目录 \
  --output ./datasets/新的样本文件.jsonl.gz
```

这是便于后续标注、特征开发和审计的导出，不是已经具备有效置信度真值的训练集。成功与失败轮次全部导出；在 Oracle 尚未选中机器人时，机器人观测/候选字段可为 null。

- features：仅使用该轮派发前的选中机器人观测、指令、当前动作候选和当时剩余轮次。
- targets：实际动作、执行状态、符号效果、失败和任务状态；真实到位与子任务验收标签仍未知。
- evidence_ref：回查原始事件、全局状态、API 提示词与回答。
- split_group：env/task，提示按场景/任务及其重复试验分组。不要随机把相邻轮次拆到训练集和测试集。只有两个任务尚不足以建立可靠的训练/验证/测试划分。

程序不把执行后状态、最终成功、拒绝原因当作派发前预测特征，避免结果泄漏。完整原始图仍可用于独立标注和核验。程序也没有假定未选中的机器人被执行过，不能给它们伪造反事实成功率。

后续接入物理环境时，应把媒体文件按内容哈希存一次，以相对路径、哈希、时间戳、机器人/传感器 ID 关联；不要把图片 Base64 重复嵌入每轮 JSON。保留派发前、到位判定、验收和故障/恢复关键节点的证据；力反馈或运动窗口依据验收规则采集，不能未经研究定义就删成单帧。新物理标签需要升级分析 schema；当前导出器会拒绝将物理批次套用为符号标签。

## 验证范围

44 项离线测试覆盖原始恢复、索引与证据、成功及失败记录、API 请求与结果不变、导出特征边界、源文件变化检测、路径与覆盖保护，以及已有 v3 回归。真实 6 次试验的 84 个文件已完成哈希比较与解压恢复检查。未调用真实模型，也未在你的 Ubuntu 上执行新版存储模式；安装后可先跑本地测试验证环境。
