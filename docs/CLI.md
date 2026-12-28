# 星野工具箱命令行与 AI 调用

按目标组合命令。脚本可以先分析素材，保存用户的判断，再按相同输入重放处理。命令不需要打开编辑窗口。鼠标绘制、拖动与现场预览仍在桌面程序里完成。

## 从本机开始

在 Windows 发行目录中打开 PowerShell，保留两个程序及同级的 `_internal` 目录。

```powershell
.\MeteorStudioCLI.exe list
.\MeteorStudioCLI.exe describe video.render
.\MeteorStudioCLI.exe describe photo.compose
```

在已安装项目依赖的源码目录中，Windows 和 macOS 都可以用 `python -m meteor_cli` 代替上面的可执行文件名。用 `list` 读取当前版本的命令名与用途。用 `describe 命令名` 读取 `result.schema` 中的输入字段、类型、必填项和枚举。命令提供 `result.outputs` 时，可据此查看输出字段。不同版本的能力以正在运行的程序返回值为准。

银拱跨底图真星锚点可用 `describe panorama.transfer_anchors` 查询。它只读取两张原始 PTGui 360° Mercator TIFF/PTS 和一份已验证参考项目，输出带原底星点代理、训练/留出误差、命名亮星局部星场审核的清单。`panorama.align`、`panorama.align_project` 接受其 `target_transfer_manifest`，仍须逐轨通过原 RAW 与目标原底的局部实星及地景可见性审核。详情见 [银拱合成工作流](PANORAMA_COMPOSITE.md)。

## 检测组件与兼容性自检

```powershell
python -m meteor_cli run components.inspect --json '{}'
'{"check":true,"keys":["raw","screening","composite","video","siril"]}' | python -m meteor_cli run components.inspect --input -
```

默认发现全部组件，设置 `check` 后对支持的能力运行隔离自检。每项返回 `found`（已找到）、`passed`（自检通过）、`unverified`（尚未验证）或 `needs_attention`（需处理）。视频分别报告 FFmpeg 和 ffprobe。自检用合成样本验证 DNG 解码、CPU 模型推理、两种融合及 16 位 TIFF、可信 FFmpeg 的 H.264 编码和解码。可验证的 Siril 安装会在临时配置环境查询 CLI 版本；StarNet 权重加载及许可、PTGui 授权与渲染保留待验证状态。诊断只包含组件、状态、来源类别和可确认的版本。

命令与桌面共用程序路径配置。手动选择失效时，请在桌面组件管理中重新选择或恢复自动检测。隔离测试可用 `METEOR_QT_SETTINGS` 指向临时 `settings.ini`，组件读取同目录的 `settings.software.json`。

## 在 Windows 源码环境中使用显卡筛片

在项目目录中运行下列命令。首行检查隔离的 DirectML 运行库并用实际筛片模型验证后端。后两行分别查看分析参数和运行已经准备好的分析任务。

```powershell
python -m meteor_accel status --verify-model
python -m meteor_accel cli describe photo.analyze
python -m meteor_accel cli run photo.analyze --input analyze.json
```

确认返回的 `gpu_active` 为 `true`、`actual_model_provider` 为 `DmlExecutionProvider`。只运行 `status` 可以查看运行库，无法确认模型实际使用的设备。需要桌面交互时运行 `python -m meteor_accel gui`。加速入口只切换本次进程的推理环境，普通入口照常可用。

隔离运行库放在 `.local-inference-runtime/dml`，不随源码提交。机器上尚未准备运行库时，使用项目的 Windows Python 解释器执行一次 `python -m pip install --no-deps --target .local-inference-runtime/dml onnxruntime-directml==1.22.0`。允许在隔离运行库不可用时改用普通入口，可在 `cli` 或 `gui` 前加 `--fallback-cpu`。发生模型初始化或运行错误时仍按筛片工作区的规则回退，实际后端以运行日志为准。

### 天空分割的实验选项

默认的加速入口使用 DirectML 运行 MetDetPy 流星检测，SkySeg 天空分割仍使用 CPU。`status --verify-model` 中的 `gpu_active` 说明 MetDetPy 的实际设备。查询状态时没有分析照片，不能据此判断 SkySeg 的实际设备。

程序先核对断点和缓存。待算帧数达到 24 张、可用内存至少 3 GiB、DirectML 模型确实可用且 CPU 天空分割已就绪时，程序可用独立进程准备后续画面的天空蒙版。进程数按待算数量和可用内存调整，每个进程最多排队两帧。大量 RAW 会为精查解码预留更多内存。初筛可直接读取相机内嵌预览，精查仍按原模式读取传感器数据。整批复用或只补算少量照片时无需启动子进程。返回值 `stats.incremental_cache` 中的 `sky_process_workers`、`sky_process_jobs` 分别记录进程数和完成的任务数。

同一个应用进程内，CPU 分割子进程退出后，主进程仍可在已有的 64 MiB 内存预算中保留近期天空蒙版。后续工作流可复用图像像素、模型和后端一致的结果。直接命中主进程内存的任务不计入 `sky_process_jobs`。此项复用无需写入磁盘，独立启动的两次 CLI 命令不能共享这块内存。

在支持的 Windows 混合架构处理器上，SkySeg 子进程会优先使用性能核。程序会尊重现有的处理器限制。若要用系统原有调度进行对照，可在启动前设置环境变量 `METEOR_SKYSEG_CPUSETS_DISABLE=1`。其他平台继续由操作系统调度。

Windows 的 SkySeg 子进程会在首次导入 NumPy 前为自身设置 `OPENBLAS_NUM_THREADS=1`，减少额外线程的内存预留。已经配置过该变量时沿用原值。此设置不影响主程序、其他应用和 ncnn 分割自身的线程数。

标准两阶段初筛在 DirectML 可用且至少有两个 SkySeg 子进程时，会在当前批次提交后提前处理后续最多 6 张已解码的照片。Windows 上还会结合系统剩余可提交内存决定并发数。在没有已启动子进程的情况下，新开 1、2、3 个分割进程分别要求至少剩余 4、7、9 GiB 的可提交内存。可用物理内存、素材规模和 RAW 解码预算仍可能进一步降低进程数。该检查不会改变系统分页文件设置，无法限制其他应用的内存占用。

在支持 Vulkan 的 Windows 设备上，可以显式试用 `python -m meteor_accel --experimental-sky-vulkan gui`。命令行写法是 `python -m meteor_accel --experimental-sky-vulkan cli run photo.analyze --input analyze.json`。该路径关闭 Vulkan 半精度运算。在最终尺寸的天空概率接近判定阈值时，程序让 CPU 复核；相同画幅连续触发复核时会切回 CPU。某些夜景序列会因此比默认路径慢。设备不可用、驱动不兼容或出现异常时，使用默认 CPU 分割路径。

## 批量筛片与重启后复用

在桌面端打开 **设置 → 分析缓存…**，可查看使用量、可用空间和实际额度，也能修改目录、停用或清理。命令行和桌面端读取同一套配置。查看状态和配置字段可以用以下命令。

```powershell
python -m meteor_cli run cache.status --json '{}'
python -m meteor_cli describe cache.configure
```

若需修改设置，可将下列对象保存为 UTF-8 的 `cache-settings.json`，再运行 `python -m meteor_cli run cache.configure --input cache-settings.json`。

```json
{
  "max_mb": 128,
  "min_free_gb": 32,
  "disabled": false
}
```

默认主库上限是 128 MiB，默认保留 32 GiB 可用空间。Windows 系统卷的主库上限最多为 192 MiB。SQLite 写入可能短暂产生事务日志。指定 `directory` 时请选择专用空目录。更换目录后不会自动删除原目录内容。需要回收原目录空间时，先在原目录执行清理。命令行清理当前分析缓存用 `python -m meteor_cli run cache.clear --json '{}'`。照片、项目、人工判断和输出目录不属于这项清理的范围。

当可用空间不足时，已存在的缓存库会显示“空间不足，只读（暂停写入）”。此时 `cache.status` 返回 `reason=low_space_readonly`、`readable=true` 和 `writable=false`。命中时可以继续读取，缺失的结果照常计算，空间恢复后可以继续写入。尚无缓存库时会跳过创建。

空间不足且缓存已启用时，未能写入磁盘的单帧筛片结果可以在同一进程内复用。按序列化数据、键和每条记录的估算开销合计，预算为 12 MiB，优先淘汰最近最少使用的记录。这里不存照片像素，模型、解码缓冲等另计。`stats.incremental_cache.memory_hits` 记录本批从该缓冲命中的次数，`memory_bytes` 为其计量字节数。退出应用后这部分结果随进程释放。两次独立启动 CLI 不能共享它。同一桌面进程或一次 `workflow.run` 中可复用。关闭缓存会禁用这项功能，清理当前缓存也会清除同进程的这些记录。

对于重复执行的 `photo.analyze`，每批先校验输入文件内容及配对关系。单帧结果取决于本帧、前后各最多 3 帧、分析模式和模型环境。插入、删除或更换一张照片时，受影响的邻域会重新分析，整组重复轨迹判断也会更新。完整内容校验仍需要读盘，尤其是大批量 RAW。重算过程不依赖上一次的输出目录。可在返回的 `stats.incremental_cache` 中分别检查初筛与精查的命中、重算和解码计数。断点文件仍用于续跑指定的分析任务。

程序还可复用相同输入、同一模型和后端生成的全尺寸二值天空蒙版。蒙版在最终尺寸完成分类后才无损压缩，不缓存原片。更换模型、设备或输入会使相关条目失效。空间不足、缓存已淘汰或校验失败时会回到正常计算。磁盘缓存与下文的内存像素缓存分别计量。

筛片和合成还可以共享单张照片的模型轨迹、置信度和检测框。程序核对实际 RGB 像素、检测范围、模型、处理版本和推理后端。DirectML 与 CPU 结果各自存储。相邻照片变化时，未改动照片可复用模型结果，再用新邻帧重新计算时序判断。人工标签不会进入模型结果缓存。

在 `stats.incremental_cache` 中查看 `model_hits`、`model_misses`、`model_forwards`，可区分模型复用、查询未命中和实际调用单帧检测的次数。这三个计数取当前进程在任务前后的差值，同一进程并发分析时可能包含其他任务的调用。每次单帧检测仍按原顺序做多尺度分块推理。完整文件校验按顺序汇总结果，较大的本地批次可同时校验多个文件。查看 `identity_bytes` 与 `identity_seconds` 可估算这一步的读盘量和耗时。

默认目录位于当前用户的本机缓存目录。程序不会自动切换到其他盘。命令行也可以直接传入配置，如 `python -m meteor_cli run cache.configure --json '{"max_mb":128,"disabled":false}'`。环境变量 `METEOR_CACHE_DIR`、`METEOR_CACHE_MB`、`METEOR_CACHE_MIN_FREE_GB`、`METEOR_CACHE_DISABLE` 可覆盖保存的配置。`METEOR_CACHE_CONFIG` 可指定独立配置文件，供隔离测试使用。`cache.status` 中的命中、跳过计数只统计当前进程，查看上一批的复用数量请用该次分析的 `stats.incremental_cache`。

## 多步工作流如何复用像素

同一桌面进程或一次 `workflow.run` 中，筛片、对齐、合成预览与色彩分析可复用读取方式相同的 TIFF 和全尺寸 JPEG、PNG 像素。分多次启动 CLI 会创建独立的内存缓存。共享解码缓存最多保留 384 MiB，按可用内存收缩，单张超过 256 MiB 时跳过缓存。调用方持有的图片、模型与临时数组另计。不同解码策略的 RAW、缩小的 JPEG 预览和原始像素分别处理，正式合成导出会重新读取原始素材。

## 试跑一张照片

把下列内容保存为 UTF-8 的 `job.json`。将示例路径改成已有的输入文件和单独的结果目录。JSON 路径使用正斜杠可以避免转义。

```json
{
  "source": "D:/星空素材/夜空 01.tif",
  "output_dir": "D:/星空结果",
  "settings": {"warmth": 10, "tint": -5}
}
```

```powershell
.\MeteorStudioCLI.exe run color.white_balance --input .\job.json
```

同样的命令可以用 `--input -` 从标准输入读取一个 JSON 对象，也可以用 `--json` 传入一个完整的 JSON 参数。涉及中文时，直接传 UTF-8 文件可避免旧版终端的管道编码问题。素材保持只读，导出会创建单独的带时间戳目录。脚本应从响应读取实际路径，避免拼接或猜测目录名。

## 把步骤保存成可重放的工作流

把多条命令放进同一份 JSON 文件的 `steps` 数组。每一步的 `id` 在文件中唯一，`command` 是 `list` 中的命令名，`input` 使用该命令的输入格式。步骤按数组顺序运行。先预检，再执行。

```powershell
.\MeteorStudioCLI.exe run workflow.validate --input .\workflow.json
.\MeteorStudioCLI.exe run workflow.run --input .\workflow.json
```

例如，第一步校色，第二步对校色后的 TIFF 生成画质报告。可以复制 [白平衡和画质报告示例](workflows/white_balance_quality.json)，也可以使用下面的内容。将路径换成本机路径。两个步骤可以共用一个结果根目录，各自生成独立的子目录。

```json
{
  "steps": [
    {
      "id": "balance",
      "command": "color.white_balance",
      "input": {
        "source": "D:/星空素材/夜空 01.tif",
        "output_dir": "D:/星空结果",
        "settings": {"warmth": 10, "tint": -5}
      }
    },
    {
      "id": "report",
      "command": "laboratory.quality",
      "input": {
        "sources": [{"$ref": {"step": "balance", "path": ["result", "result_path"]}}],
        "output_dir": "D:/星空结果"
      }
    }
  ]
}
```

- `$ref` 只能引用已完成的步骤。按顺序从该步骤的响应中取值，字符串表示对象的键，数字表示从 0 开始的数组下标。示例中 `sources` 要求数组，前一步只返回一条 TIFF 路径，所以把引用放在数组中。引用可作为一个参数或数组项，不能直接替换整个 `input`。工作流不能嵌套。
- 预检检查命令、依赖关系和能静态判断的参数。文件是否可读、检测是否有结果、下游实际取得的数据类型仍需在执行时确认。预检不会分析或导出照片。
- 成功后从 `result.steps` 读取各步结果，`result.last` 是最后一步的处理结果。执行中失败时，检查 `error.failed_step`、`error.failed_command` 和 `error.completed`。返回部分结果的步骤也会停止串联，此时检查 `error.failed_output`。之前生成的文件保留，可将它们的路径填入后续任务，避免重复处理。
- 当下一步需要人工复核时，分开保存两段流程。先导出候选，再把明确的判断写入后续输入。请在本机指定可信的外部程序，避免将上游数据用作软件路径。

## 常用工作流

| 目的 | 组合方式 |
| --- | --- |
| 找出一组照片里的候选 | `photo.scan` 检查 `source_dir`，再用 `photo.analyze` 运行与桌面共享的筛选流程。需要至少三张连续照片。原有 `photo.screen` 保留为快速探测入口 |
| 复核并保存选择 | 将上一步的 `result.result_path` 交给 `photo.select` 的 `result_path`。照片取舍用 `decisions`，具体轨迹用 `candidate_labels`。照片入选不会自动把候选标为真流星 |
| 复制选定的原片 | 仅在需要导出独立原片时调用 `photo.export_selected`，输入 `photo.select` 返回的 `result.review_path` 和单独的 `output_dir`。直接继续对齐、合成或下一轮复核时可跳过这步 |
| 对齐并合成 | `photo.align` 使用 `reference` 和待对齐的 `meteor_files`，每张生成独立工程。使用 `photo.compose` 对同尺寸的 `base` 和 `source` 叠加明确轨迹，输出 16 位 TIFF |
| 在同一张底图上合成多张素材 | `composite.create` 接收一张 `base`、一组 `sources` 和可选的已确认轨迹，生成桌面可打开的项目。已有项目可直接从 `composite.inspect` 开始 |
| 调整并交付合成项目 | `composite.detect` 分析候选，`composite.edit` 锁定候选或修改单颗流星，`composite.optimize` 计算自动参数，`composite.preview` 查看融合与来源，`composite.export` 输出 16 位成片。每次改动都将新的 `result.project_path` 交给下一步 |
| 超大幅 PTGui 银拱合成 | `panorama.create` 从同夜已确认 RAW 轨迹 CSV 按 ID 或组建立可编辑项目；`panorama.attach` 接入原片星点投影，`panorama.inspect` 检查待处理原因，`panorama.export` 分块输出 RGBA16 TIFF、无标记预览和来源标注。桌面合成页也有“银拱合成…”入口 |

银拱全局曝光只作用于启用流星信号，不修改底图。`panorama.edit` 的 `global_exposure` 每次设置绝对 EV 值；每颗流星的 `exposure_ev` 在此基础上相加。编辑命令总是返回新的 `project_path`，后续导出须传新路径：

要逐批增加同夜流星，可用 `panorama.append` 传已有 `project_path`、冻结的 `selection_csv`、独立 `output_dir` 和明确的 `ids` 或 `groups`。它返回保留旧轨迹、来源和参数的新项目副本；再以该新路径运行 `panorama.align_project`，传 `new_only:true` 只解算新增轨迹，并用 `panorama.attach` 接入结果。重复 ID 和同底跨相机重复事件会拒绝。

```json
{"project_path":"G:\\...\\银拱项目.json","output_dir":"G:\\...\\结果","action":"global_exposure","global_exposure_ev":0.5}
```

`panorama.inspect` 可核对 `global_exposure_ev`、逐颗启停和待处理原因。几何通过但目标地景可见性未核对的流星保持 `review_visibility` 且不启用；在原底图实际复核后，才可对单条运行 `panorama.edit` 的 `action="confirm_visible"`、`track_id`。`panorama.export` 返回原尺寸 RGBA16 经典 TIFF（Adobe Deflate 标签 8）的 `output_tiff`、`preview_jpg`、`labeled_jpg` 和 `composed_ids`。底图原始 alpha、ICC 与未覆盖像素保留。可选输入 `export_meteor_layer:true` 另得同尺寸、同 ICC、真黑底 RGB16 经典 TIFF `meteor_layer_tiff` 和所需的 `meteor_layer_blend_mode`；经典 TIFF 接近 4GB 时明确报错，详见 [银拱操作说明](PANORAMA_COMPOSITE.md)。
| 把对齐结果交给合成 | `photo.alignment.inspect` 检查 `manifest_path` 和各张照片的状态，再用 `photo.alignment.handoff` 按复核结果生成可编辑的项目副本 |
| 整组生成控制点 | 用 `photo.control_points.inspect` 检查现有工程的照片与控制点。`photo.control_points` 接收整组 `images` 或现有 `project_file`，输出整组工程。外部处理需要本机安装并配置 Siril 和 PTGui |
| 多颗流星在选定片段内出现 | `video.probe` 检查视频，`video.analyze` 提取候选，复核后把 `events` 交给 `video.render`。使用 `playback_mode` 值 `same_screen` 与所选流星的 `base_event_frame`。同屏为无声输出，默认播完消失 |
| 复核和剪辑视频 | `video.interval_scan` 扫描并保存剪辑项目，`video.interval_review` 复核后生成副本，`video.interval_plan` 计算时长和区间。按需要用 `video.frame` 导出原尺寸 PNG 查看源帧 |
| 已入选实拍流星同屏 | 使用现有区间项目调用 `video.interval_same_screen`，传入 `project_path`、独立的 `output_dir`、`selected_indices`（候选原始序号，如 `[10,22]`）及其中一颗的 `base_index`（如 `10`）。用 `onset_min_seconds` 和 `onset_max_seconds` 设置从成片开头计时的随机出场区间，每颗叠加流星独立选择一帧，相同设置可复现；两值相同则同时出场。旧 `first_onset_seconds` 和 `last_onset_seconds` 可作为区间两端的别名，未传区间时仍支持 `stagger_seconds`。背景和叠加流星保持原速。已调边界并由有效手动区间保留的轨迹使用手动范围；没有空间轨迹的纯手动时间段只可作原片背景，不能叠加。无需重扫原视频 |
| 导出视频片段或整段变速 | 计划中的 `result.source_ranges` 可传给 `video.clip` 的 `ranges`，每项为含起点、不含终点的两个帧号。将 `result.intervals` 交给 `video.intervals` 可按完整时间线变速 |
| 选择校色基准并处理整组 | `color.white_balance.suggest` 推荐中性参考点。确认后，用 `color.white_balance.sample` 在原图像素坐标取样，或用 `color.white_balance.preset` 读取预设。将 `result.settings` 交给 `color.white_balance` 或 `color.white_balance_batch` |
| 分析和校正光污染 | `color.light_pollution.analyze` 分析背景，`color.light_pollution.preview` 输出预览。确认设置后用 `color.light_pollution` 导出 |
| 叠加及画质检查 | `laboratory.trails` 叠加固定机位星轨，`laboratory.mean` 平均已对齐照片，`laboratory.metrics` 读取单张指标，`laboratory.quality` 导出整组画质 CSV |
| 缩星 | `laboratory.star_reduction` 调用与 Qt 暗房共享的缩星核心处理 `original_path` 原片和 `starless_path` 无星图，输出 16 位 TIFF。`method` 默认 `local`，可选 `strong` |

`video.interval_same_screen` 的可选参数 `onset_density` 接受 `even`（均匀）、`early`（开头密集）、`late`（结尾密集）、`middle`（中段密集）、`waves`（两波出场），或 `[0.2, 0.9, 0.1, 0.7, 0.4]` 这样的五点数组。五点在出场区间内等距分布，值越高该段安排的流星越多，至少一点须大于零。省略该参数会沿用原有出场排程。已固定的背景片段以能播完整条轨迹的出场帧为准。实拍余量按成片可用帧裁切，两端最多各 0.24 秒。

### 从筛选交接到合成

`photo.analyze` 的 `analysis_mode` 默认使用“标准两阶段”，也可使用“快速预筛”、“标准＋弱迹复核”或“最高精度”。“标准＋弱迹复核”沿用标准两阶段，只在首轮没有候选、且原流程不会原片精查的照片中，用首轮已有代理图、前后邻帧和检测有效区域寻找短弱线；每连续 32 帧最多新增 1 条低优先级候选，不再运行模型或原片精查。此类 `weak_review` 候选固定 0 分，位置仅来自代理差分，须由用户逐条判断，不会自动入选或成为训练标签。需要断点续跑时，保留 `result.checkpoint_path`，使用相同的照片序列和分析模式，把上次的路径传给 `checkpoint_path`。程序核对照片序列、模型和算法版本后在新目录使用工作副本。断点记录的是分析进度。复核请使用 `result.result_path` 指向的候选文件。

弱迹复核是有界的补查提示：缺任一紧邻代理帧、三帧尺寸不合、解码或分析失败时不生成；前后正差分覆盖过密、廉价平移配准不可信时跳过该帧。即使发现差分线，也可能是飞机、卫星或被 SkySeg 误划入天空的地景光迹；0 分表示未经模型原片精查，不能视为流星置信度。它保留原标准首轮与原有精查结果，不提高分数门槛，也不把未选照片当负例。额外耗时和人工复核量取决于整组照片，不能由候选数量推断真实召回。

每条候选可单独记录 `temporal_status`：`possible_motion` 表示仅有相邻轨迹线索，分数不变；`continuous_motion` 表示至少三帧运动一致，自动候选降到低优先级，原分保存在 `detection_score`；`proxy_only` 表示首轮代理图候选未在原始像素精查中重现；`weak_review` 表示可选模式提出、未经原片精查的差分短线。`temporal_matches` 是匹配到的邻帧数。这些状态不是用户确认标签；照片取舍和训练反馈仍按各自字段处理。复核时按当前结果文件的候选索引定位，同帧候选的显示顺序可能随时序证据变化。

“优先复核”是照片列表的过滤选项，筛出仍有未判断且达到当前分数门槛轨迹的照片；“未确认候选”是轨迹判断状态，两者都不表示用户已确认流星。跨帧同向线仍可由用户逐条查看和明确判断；一张照片里的其他轨迹不随它自动判负。

返回值 `result.stats.timings` 和结果文件中的 `stats.timings` 记录本次分析的耗时，单位为秒。恢复断点时，仅计入本次执行的工作。

| 字段 | 计时范围 |
|---|---|
| `elapsed_seconds` | 从筛片核心开始到完成统计的实际用时。CLI 启动、前置检查和最后写出结果另计 |
| `source_scan_wall_seconds`、`source_identity_wall_seconds` | 发现和排序素材、核对输入与缓存 |
| `first_pass_wall_seconds`、`refine_wall_seconds` | 初筛、精查各自经过的时间，含阶段内保存断点的时间 |
| `checkpoint_write_wall_seconds`、`checkpoint_write_count` | 保存断点累计用时和次数 |
| `decode_worker_total_seconds`、`skyseg_wait_worker_total_seconds`、`meteor_model_call_worker_total_seconds` | 各工作线程累加的解码时间、等待天空分割结果的时间、调用流星模型的时间。并发任务可能重叠，模型调用包含等待时间 |

比较批次速度时看整体用时。各线程的累计值用于定位等待原因，不能相加推算总耗时或作为 GPU 运算时间。恢复整批完成的断点时，初筛和精查的新增用时都可能为零。

批量筛片默认根据可用内存和待处理照片数安排天空分割。Windows 系统盘和系统提交余量同时紧张时，程序会降低分割子进程上限。若希望为其他应用多留内存，可以在启动环境中设置 `METEOR_SKYSEG_MAX_WORKERS=1`。可选上限为 `1`、`2` 或 `3`，桌面程序和 CLI 共用。设置较高的上限仍受实际资源限制，未设置或值无效时使用自动调度。限制并发可能增加处理时间，分割模型、分辨率和检测阈值保持不变。

将 `photo.analyze` 或 `photo.screen` 返回的候选文件路径传给 `photo.select`。使用候选文件中记录的原图完整路径标识照片。下例假定用户已确认这张照片的第 1 条候选是流星，候选序号从 0 开始。

```json
{
  "result_path": "D:/星空结果/候选/候选文件.json",
  "output_dir": "D:/星空结果",
  "decisions": {"D:\\星空素材\\夜空 01.tif": "accept"},
  "candidate_labels": {"D:\\星空素材\\夜空 01.tif": {"0": "meteor"}}
}
```

后续复核时，使用上次的 `result.review_path` 作为 `photo.select` 的 `result_path`，这样可以带回先前的判断。如要手动补标，`manual_tracks` 按原图完整路径分组，每条记录包含 `start` 和 `end` 两个归一化的坐标点。补标前先核对照片与轨迹。

将选择结果里的 `result.source_paths` 作为 `photo.align` 的 `meteor_files`，将 `result.result_path` 作为 `screening_handoff`。在底图与原图已处于同一坐标系时，也可以直接交给 `photo.compose`。缺少镜头信息的对齐任务需要明确提供焦距，`focal_length` 与 `reference_focal_length` 的单位为毫米。

也可以跳过筛选，用已经量好的轨迹合成。以下为另一种 `photo.compose` 输入。每个点用相对于图像宽高的坐标表示，左上为 [0, 0]，右下为 [1, 1]。一次只选择 `strokes` 或 `screening_handoff` 一种轨迹来源。

```json
{
  "base": "D:/底图/干净底图.tif",
  "source": "D:/对齐图/夜空 01.tif",
  "output_dir": "D:/星空结果",
  "blend_mode": "screen",
  "strokes": [{"points": [[0.17, 0.42], [0.29, 0.35]], "width": 12, "feather": 6}]
}
```

### 从逐张对齐转入合成

- 如果只需要逐张 PTGui 工程，将 `photo.align` 的 `export_layers` 设为 `false` 即可。需要继续合成时，使用默认值导出对齐图。
- 用返回的 `result.manifest_path` 调用 `photo.alignment.inspect`。逐张确认状态和来源。必要时在 `photo.alignment.handoff` 的 `decisions` 里按原图路径指定 `aligned`、`original` 或 `discard`。需要另选共享底图时传入 `base`。
- 交接只将已投影的轨迹放在对齐图上。选择原始素材时使用原始坐标。若 `result.unmapped_tracks` 报告了缺少对应坐标的轨迹，请先复核或补标，避免漏掉流星。
- 用 `result.project_path` 打开合成项目或继续运行下列命令。只想给整组照片建立控制点时，请直接运行 `photo.control_points`。它会保留原工程，`remove_existing_points` 只影响输出副本。

### 将 RAW 流星对齐到已有 PTGui 银河拱

若只有 PTGui PTS 工程及其可访问原片，可先运行 `panorama.generate_base_from_pts`，输入
`reference_pts`、独立的 `output_dir`；它在输出目录创建工程副本并调用 PTGui 生成
100% 原生 16 位底图，返回实际 `base_path`、`base_size`。这一步不会读取已有后期
银拱 TIFF，也不会修改原 PTS。`fraction_of_optimum` 仅供快速几何预览，正式合成
使用默认的 1.0。新画布可能与后期底图尺寸不同，不能拉伸混用。

若只有现成 16 位底图而没有 PTS，可建立 `panorama.create` 项目，再运行
`panorama.relative_align_project`（`project_path`、独立 `output_dir`）。它使用原 RAW
与底图实际星点尝试相对配准，并返回可交给 `panorama.attach` 的 manifest；不满足
训练星点及独立留出门槛的原片列入 `failed_frames`，不得当作已对齐流星。
自动定位失败时，可选 `star_pairs_by_source`，键为项目内原 RAW 完整路径，值为
至少两个 `{ "source_xy": [x,y], "base_xy": [x,y] }` 同星点对（原始全尺寸像素）。
这只用于定位星区；软件随后从 RAW16 重新投影局部，须通过流星附近实际星点
训练与独立留出验证，否则仍拒绝自动接入。此后路不需要星名、星表、旧解或预对齐素材。
对已审核并启用的项目，可用 `panorama.export_ps_layers` 导出 Photoshop 分层工程。

对于已有 360° Mercator PTS 工程（包括横向裁切输出）与其原始 16 位 TIFF 底图，使用 `panorama.align`。此入口逐张盲解原 RAW，先按用户在底图上点选的至少四颗同名亮星确定目标投影，再用原底图与 RAW 的局部实星匹配和留出星验证。它输出每条流星的局部 RGB16 对齐图及原底图偏移，不会为每颗流星制造整幅数 GB 的 TIFF，也不会改动原 RAW、PTS 或底图。

可用 `python meteor_cli.py run panorama.stars --json '{}'` 查询已安装 Siril 星表的亮星名及 RA/Dec。单张请求示例（端点和星点像素须替换为实际原片、底图坐标）：

```json
{
  "base": "D:/银拱/原底图.tif",
  "reference_pts": "D:/银拱/原工程.pts",
  "source_raw": "D:/流星/DSC00001.ARW",
  "tracks": [{"id": "DSC00001_0", "raw_endpoints_xy": [[6000, 2000], [5400, 1400]]}],
  "anchors": [{"name": "Sirius", "x": 20000, "y": 16000}, {"name": "Rigel", "x": 21000, "y": 15000}, {"name": "Betelgeuse", "x": 19500, "y": 14000}, {"name": "Aldebaran", "x": 19000, "y": 12000}],
  "output_dir": "D:/银拱对齐结果"
}
```

将 JSON 存为文件后运行 `python meteor_cli.py run panorama.align --input 请求.json`。同底批量时，将 `source_raw` 和 `tracks` 替换为 `sources: [{"source_raw": "...", "tracks": [...]}, ...]`；某帧失败会在批量 manifest 中单列原因，不妨碍其他帧。每张 RAW 的星图重新解算，底图亮星初始点复用。`geometry_status=verified` 仅表示星点几何通过；`visibility_status=unknown` 时仍须逐轨审核地景遮挡，合成默认不启用。SkySeg 未给出真实天空时不会把整图称作天空。`alignment_solution` 可供正式导出调用 `render_aligned_track_roi` 从原 RAW16 重新生成局部源图。

宽角原片的中心盲解失败时，对齐器还会从实际代理图的紧凑星峰和局部噪声选择分散的窄星场作为 ASTAP 搜索窗；搜索窗及其原点写入解算记录，原 RAW 的天空、地景和流星像素都不会因此裁切。若已有**同一相机**经星点核验的 `alignment_solution.json`，单帧请求可传 `reference_source_solution`，批量请求可在对应 `sources[]` 项传同名字段，按真实同机星点单应映射及留出星误差复核。固定地景不能充当星点：参考匹配仍须在当前 RAW 的实测星表上重新拟合并通过独立留出。跨时段固定机位可改传 `sidereal_reference_solution`：使用两张 RAW 的 EXIF 时间和恒星时旋转参考相机解，仅作为当前 RAW 星表拟合的初值；必须通过同型号、尺寸、当前实星和留出误差检查。`panorama.align_project` 可传 `reference_source_solutions` 或 `sidereal_reference_solutions`，键为项目中的原 RAW 完整路径、值为参考解路径。参考解失败时继续尝试盲解；所有路线均失败的帧保持失败与禁用，不能用参考解强贴。

已有银拱项目可运行 `panorama.align_project`，输入 `project_path`、`reference_pts`、`output_dir`，它直接读取项目中的原片端点和底图锚点，返回可交给 `panorama.attach` 的合并清单。外部软件仅调整曝光并导出同主文件名的 16 位 sRGB RGB TIFF 后，可运行 `panorama.replace_sources`，输入 `project_path`、`replacement_dir`、`output_dir`、`declared_color_space: "srgb"`。命令逐片核对方向、尺寸、真实恒星几何和颜色约定，输出项目副本及逐轨高光裁切比例警示；原 RAW 继续作为几何依据，预览和正式导出从外调 TIFF 重新投影。`action: "restore"` 会生成恢复原 RAW 的项目副本。

### 继续编辑多张照片的合成项目

现有桌面项目可直接传给 `composite.inspect` 的 `project_path`。新建项目时，`sources` 使用文件主名互不重复的 TIFF、RAW、JPG 或 PNG。允许同一批次同时包含对齐图和其他目录里的原片。默认 `output_mode` 为 `combined`，`base` 指向一张共享底图。如果要按文件主名配对并分别输出，把 `output_mode` 设成 `separate`，将 `base` 指向存放同名底图的文件夹。

下面是 `composite.create` 的输入示例。笔画点使用归一化坐标，宽度和羽化使用像素。每个键都是对应流星素材的完整路径。已有筛选交接文件时，可以使用 `screening_handoff` 代替 `strokes`，前提是轨迹与当前素材处于同一坐标系。

```json
{
  "base": "D:/底图/干净底图.tif",
  "sources": ["D:/流星/001.tif", "D:/流星/002.tif"],
  "strokes": {
    "D:/流星/001.tif": [{"points": [[0.12, 0.2], [0.32, 0.4]], "width": 12, "feather": 6}],
    "D:/流星/002.tif": [{"points": [[0.8, 0.35], [0.65, 0.6]], "width": 10, "feather": 5}]
  },
  "output_dir": "D:/星空结果"
}
```

1. 用 `composite.inspect` 读取当前副本。按来源文件及索引定位笔画或候选。需要根据分数批量选取当前照片的自动蒙版时，先运行 `composite.detect` 生成候选，再把新项目的 `project_path`、该张照片的 `source`、`score_cutoff`（例如 55）和 `output_dir` 交给 `composite.threshold`。它和桌面的“AI 分数阈值”共用选取规则，保留手绘和锁定笔画。更改阈值、删除、锁定或重新检测后，重新读取新副本中的索引。
2. `composite.edit` 的 `action` 可选 `add`、`delete`、`lock_candidate` 或 `set`。例如，指定 `source`、`index`、`action` 为 `set` 并传入 `changes` 值 `{"brightness_override":110}`，只修改亮度。对允许空值的覆盖字段，传入 `null` 可恢复继承。
3. 检查最新的 `project_path`。使用 `composite.preview` 查看结果，或回到桌面打开这个项目继续修蒙版。导出时，给 `composite.export` 传入最终的 `project_path` 和独立的 `output_dir`。重新使用原项目路径会导出修改前的版本。

### 检查标注和训练独立模型

用 `composite.feedback` 统计合成项目中有效的标记。如果 `photo.select` 返回了非空的 `result.feedback_path`，可将此路径传给 `screening_feedback`。照片是否入选不会赋予某条候选训练标签。检查 `result.eligible_for_training`、正样本数和总样本数。至少需要 30 条有效样本，且同时有正例和负例。后续还会进行分组验证。

确实需要训练时，给 `composite.learn` 传入同样的项目路径、反馈文件和独立输出目录。请检查训练报告中的验证结果。只有达到模型质量要求才会生成新的模型副本。命令行不替换桌面当前使用的个人模型。

### 让多颗流星同时播放

1. 向 `video.analyze` 提交 `video_path`。分析没有给出可用候选时，停止这条流程。
2. 在 `result.events` 中复核每颗流星的 `accepted`。将完整事件列表传入 `video.render` 的 `events`，保留排除项供处理原片中已有的轨迹。
3. 传入原来的 `video_path`、独立的 `output_dir` 和 `playback_mode` 值 `same_screen`。用所选流星的帧号填写 `base_event_frame`，不要填列表序号。需要动态底片段时使用 `use_base_clip` 值 `true`。需要播完消失时使用 `retain_finished` 值 `false`。
4. 读取返回的 `result.video_path`。如使用单独的参考视频，分析与导出应携带同一个 `clean_video_path`，不用时省略该字段。

`video.analyze` 的可选布尔参数 `use_gpu` 默认是 `true`。Windows 优先使用可用的 DirectML，GPU 不可用或执行失败时以 CPU 继续。传入 `false` 可固定使用 CPU。`result.review.backend` 是最后成功的后端，没有成功复核时为 `null`。`backends_used` 列出此次成功使用过的后端，`reviewed_frames` 返回成功复核的帧数。筛选用的 `threshold` 默认是 72。

### 视频单条轨迹学习

桌面视频工作区的「轨迹学习」可选中候选中的具体线条，并标记这条是流星或不是流星。同帧有多条时，从下拉框逐条选择，画布用蓝色线框提示当前位置。延时工作区手动画出一条新轨迹会保存正例。实拍中的手动时间区间、整组判断、普通保留和排除只影响项目与导出，学习需要单独的轨迹标记。

命令行使用 `video.track_feedback`。以下输入示例对应用户已明确确认的一条延时轨迹，`frame` 从 0 开始，`line` 使用归一化端点。`mode` 为 `live` 时可提供包含末帧的 `last_frame`。手工补标可传入 `manual: true`。

```json
{
  "mode": "timelapse",
  "action": "label",
  "video_path": "D:/video/source.mp4",
  "frame": 17,
  "line": [0.20, 0.30, 0.23, 0.28],
  "label": "meteor"
}
```

将 `action` 改为 `status` 或 `train` 时只需提供 `mode`。每种视频类型训练自己的模型，至少要有 8 条明确的流星和 8 条非流星，覆盖 3 个视频来源，每类至少来自 2 个来源。验证按内容指纹分组留出，相同文件的拷贝不会增加来源数。不同编码或有重叠的剪段可能得到不同指纹，请把同一原片的此类片段当作一个来源准备样本。新模型须达到留出召回率 75%、特异性 50% 和平衡准确率 65%，通过后才更新本地推理。数据默认保存在 MeteorComposer 的本地模型目录，`METEOR_TRACK_LEARNING_DIR` 可将样本库和模型一起隔离到单独目录。

默认候选流程依靠轨迹形状、地景和颜色证据，个人模型只辅助复核排序。实拍用同机位的可测位移与帧间隔拟合辐射点，只给方向和速度一致的弱候选提序。镜头标定缺失时使用同片段的近似相机尺度。延时视频编码帧率无法还原单条流星在曝光内的角速度，缺乏速度依据时沿用常规复核。

### 在时间线上保留或排除流星

视频剪辑使用区间项目，视频动态使用事件列表。两者的时间和判定结构不同。要按原片时间剪辑，先用 `video.interval_scan` 保存项目，查看项目文件的 `candidates`。复核后，用 `video.interval_review` 将判断写入副本。例如，对一个至少有两个候选的项目，以下输入保留第一条并排除第二条。

```json
{
  "project_path": "D:/星空结果/扫描/interval_project.json",
  "output_dir": "D:/星空结果",
  "action": "decide",
  "decisions": [
    {"index": 0, "decision": "accept"},
    {"index": 1, "decision": "reject"}
  ]
}
```

将副本的 `result.project_path` 交给 `video.interval_plan`，检查预计时长和源帧区间。没有保留的区间时先停止，避免导出空合集。若已使用计划里加过前后余量的 `clip_ranges`，导出时不要重复添加余量。

## 冬季星空线性堆栈

源码版可使用暗房「快速出图」对应的命令。选择含线性天空、线性参考帧和地景蒙版的 Siril 冬季堆栈项目，并在应用内同意已安装的 StarNet2 许可。

```powershell
python winter_one_click.py --stack-project "D:/冬季星空/堆栈/winter-stack.json" --output "D:/冬季星空/成片" --lp-reblend 25 --nebula-strength 65 --star-reduction 45
```

`--lp-reblend` 控制自然光害保留，默认 25，数值越低越压低地平线光晕。`--nebula-strength` 控制银河与星云增强，默认 65。`--star-reduction` 控制缩星强度，默认 45。三项范围均为 0–100，可用 `--settings` 读取出图目录中的 `winter_milky_way.json` 恢复这些数值。

用 `--work` 指定可复用的缓存目录。缺少镜头信息时，可用 `--lcp` 指定 Adobe RAW 镜头配置，或用 `--recipe` 读取镜头参数。天空背景采样与星云信号提取根据画面自动判断。新建线性堆栈时，可指定 `--preset winter-linear` 并传入至少三张同机位 RAW。输出为全尺寸 RGB 16 位 sRGB TIFF。

## 让自动化程序可靠地接收结果

- 标准输出返回一个 UTF-8 JSON 对象。先检查 `format` 是否为 `meteor-studio-cli-v1`，再检查退出码、`ok` 和 `command`。
- 成功时读取 `result`。批量导出还要核对每一项的状态。失败时读取 `error.code` 与 `error.message`。不要把错误消息里的自然语言当成稳定的机器标识。
- 以参数数组调用进程，把 JSON 对象写入标准输入。避免把用户路径或模型输出拼接为可执行的 shell 文本。执行前可先核对输入文件、目标目录和外部程序的来源。
- 只将下一条命令需要的字段传给它。不要把整份上一条响应直接当作输入。候选分数只供筛选，不能代替用户的明确标注。

| 退出码 | 含义 |
| ---: | --- |
| 0 | 调用成功，读取 `result` |
| 2 | 调用格式、输入或参数有误，检查 `describe` 和错误内容 |
| 3 | 执行或内部错误，检查依赖、权限与文件状态 |
| 130 | 调用被中断 |

## 扩展命令

先在无界面环境建立能独立测试的处理函数，明确输入、输出、单位与副作用。桌面工作区与命令行适配层调用同一处理逻辑。命令注册使用固定名称、简短用途、输入模式和执行函数。保留旧名称和已有字段的含义，避免把界面文案或按钮顺序变成外部接口。给新命令增加最小输入、非法输入、中文路径、只读素材、错误退出与结果等价性测试。打包后还要运行真实命令并核对生成文件。
