# 视频扫描性能测量

使用 `tools/profile_video_scan.py` 运行生产扫描步骤并保存完整结果。一次命令处理一个视频，在独立 Python 进程里加载算法。准备有已知流星的短片，可同时检验地景、首尾精修和候选是否受改动影响。

```powershell
$ffmpegDir = (Resolve-Path 'dist/.qt-m3-preflight-20261227/_internal').Path
$env:PATH = "$ffmpegDir;$env:PATH"
$clip = 'build/video-recognition-20261227-c0105/C0105_3094s_8s_lossless.mp4'
python tools/profile_video_scan.py --mode interval --decode cpu --video $clip `
  --source-tree build/p0_video_baseline --output build/video-bench/before.json
python tools/profile_video_scan.py --mode interval --decode cpu --video $clip `
  --output build/video-bench/after.json
python tools/profile_video_scan.py compare build/video-bench/before.json build/video-bench/after.json
```

- `interval` 调用区间扫描、地景风险复核和首尾精修。使用工作流正常自动判断出的候选。可用 `--ground-mask` 指定 JSON 地景蒙版，用 `--ignore-bottom` 和 `--sensitivity` 固定扫描参数。
- `dynamic` 调用视频动态分析。`--ai auto` 使用软件的自动后端选择，`--ai cpu` 固定 CPU。为延时片加 `--require-ai`，该轮没有 MetDetPy 成功推理时，命令保留报告并以错误码退出。`--require-ai-provider directml` 或 `--require-ai-provider cpu` 可要求实际成功推理只使用指定 ONNX 后端。旧源码没有自动后端时按该版行为运行，报告依然记录实际后端。
- `--source-tree` 优先从指定目录加载，用于在工作区有未提交内容时对照同一时刻的 Python 源码快照。默认读取当前检出版本。报告有实际导入路径和 SHA-256。两版共享仓库本地模型资源，也可用 `--model-assets` 指定同一份权重。
- 禁用跨次磁盘缓存并隔离软件设置。单次扫描正常使用内部缓存。报告使用新文件名，视频只读，脚本不加载桌面自动保存项目。

## 时间和结果口径

- `elapsed_seconds` 从进入工作流到返回，包括探测、解码、检测、后处理。视频 SHA-256、Python 导入和 JSON 写盘在计时区间外。
- `inclusive_seconds` 是阶段各次调用的墙钟时间之和。`exclusive_seconds` 扣掉同一调用线程中已插桩的子阶段。例如，地景复核总时间包括 SkySeg 和 OpenCV 读取耗时，独占时间扣除了这两项。跨线程可能同时工作，累计占比可超过 100%。使用端到端墙钟时间比较用户等待时间。
- 流式 FFmpeg 以每次生成下一帧的耗时统计，含启动和最后的退出检查。它度量主进程等待和接收帧的时间，FFmpeg 可与扫描计算并行。OpenCV 的打开、定位、读取、跳帧和取帧单独计时。`successful_backend_hits` 记录实际交付帧数或成功推理次数。
- 地景阶段分别记录样本解码、五帧中值与亮度映射、缩放、SkySeg 和局部线迹的 remap、中值及百分位。首尾精修记录 OpenCV 或 FFmpeg 解码、灰度转换与局部分析。FFmpeg 裁取源像素时实际交付帧标记为 `cpu_bgr_crop`。候选时间窗重叠时裁读可重复，结构报告中的精修帧数仍按唯一窗口帧计。
- 动态 AI 的端到端复核时间包含模型加载、首帧预热与后处理。 `inference.metdetpy` 按实际 ONNX 后端统计成功调用，模型的多尺度或分块会让调用数超过复核图像数。 `diagnostics.ai_target_frames` 与 `ai_reviewed_frames` 分别记录选中和完成的帧号，`ai_backends_used` 记录完成复核时实际使用的后端。旧源码提供实际处理张数和后端调用数。
- SkySeg 模型调用在 `inference.skyseg` 中按 CPU 或 Vulkan 记录，`inference.skyseg_result` 另按实际后端和推理、内存缓存、磁盘缓存记录成功返回的遮罩。 `diagnostics` 中的 `skyseg_*_calls` 统计回退、边界复核或不可用。扫描内插得的共识遮罩覆盖帧与实际送 SkySeg 的帧分别记录在 `sky_consensus_frames`、`sky_inferred_frames`。
- `diagnostics.roi_passes` 统计局部候选区域选择次数，`roi_weak_passes` 是其中弱迹检测次数。两条检测路径可各分析一次同一帧。`roi_analyzed_pixels` 和 `roi_full_frame_pixels` 分别统计累计处理面积与各次输入满幅面积，同时保留整幅回退和空区域次数。
- 连通域计时覆盖 OpenCV 的连通域函数本身，光流覆盖金字塔 LK 计算，LSD 覆盖 `detect`。`review.ground_local` 为达到风险触发条件后的局部线迹复核。调用数为零表示本轮没有命中；短片通常不足以触发跨时间的重复地景条件。
- 完整事件列表、首尾精修前后项目和复核结果保存在 `result`。比较保留候选顺序，对帧范围、轨迹坐标、分数、飞行与余晖、截断、风险信息以及时间线做精确检查。任何差异都会报出第一个不同字段的路径。
- 在同一机器串行交替运行两版。比较速度时各跑几次，取中位数并保留各轮。需要降低插桩开销时，两版均传 `--no-profile`，另留一次开启插桩的报告做阶段分析。不要混用开启与关闭插桩的时间。

## 延时后端测量

同一版分别验证实际 DirectML 和 CPU 后端时使用独立进程，保留各自的完整事件和诊断记录。P1 与新版的 CPU 对照都传 `--ai cpu`。DirectML 与 CPU 运行策略不同，使用 `result` 和覆盖帧列表解释结果差异。

```powershell
$clip = 'build/video-scan-profile-20261229/timelapse-000_3.mp4'
python tools/profile_video_scan.py --mode dynamic --ai auto --require-ai-provider directml `
  --video $clip --output build/video-bench/timelapse-directml.json
python tools/profile_video_scan.py --mode dynamic --ai cpu --require-ai-provider cpu `
  --video $clip --output build/video-bench/timelapse-cpu.json
```
