# 用已选 RAW 流星合成到 PTGui 银拱

专用银拱入口在 **流星合成功能 → 银拱合成…**。输入方式二选一：已有 16 位银拱 TIFF 时选“已有底图 TIFF”；只有可访问原片的 PTGui 工程时选“PTGui 工程 PTS”，软件在独立输出目录从 PTS 原片重新生成原生 16 位底图。原 RAW、PTS、底图和筛选记录只读；项目和导出放在独立目录。

桌面步骤：选择已选轨迹 CSV、上述一种底图输入与独立输出目录；选同一夜晚和左侧轨迹后建立项目。可先点“星点对齐”自动尝试；未定位时选同一原片轨迹，点“同星点引导”，在原 RAW 与 8K 宽底图星点视图各点同一颗星，至少两对。点星只给出初始位置，软件还要从原 RAW16 重投影并通过流星附近真实星点训练及独立留出核验。几何成功但地景可见性未核时仍禁用；先用“显示来源”和 1:1 核对，确认后点“已核对目标可见”。再调蒙版、羽化、去星与曝光，保存项目并导出原尺寸无标记 TIFF、来源标注或 Photoshop 分层工程。外调同主名 sRGB 16 位 TIFF 可用“替换外调素材”，也能“恢复原片”。

## 完全通过命令行操作

在 MeteorStudio 源码目录运行 `python -m meteor_cli`；打包目录用 `MeteorStudioCLI.exe` 替代。`describe panorama.create` 等命令可查询完整字段。

1. 用 `panorama.stars` 查询 Siril 星表亮星名称及 RA/Dec。在原底图缩图上对应四颗以上分散亮星，记录**原 TIFF 像素**坐标。桌面银拱入口可点击底图上的星点并自动保存此坐标。
2. `panorama.create` 从原始已选真流星 CSV 按 `ids` 或 `groups` 导入同夜轨迹。照片入选不等于 AI 训练标签；此步骤不训练模型。跨相机同事件的两份来源同时入选会报错，需只保留可靠的一份。
3. `panorama.edit` 的 `set_anchors` 将亮星 JSON 写入新项目副本。`panorama.align_project` 从项目读取原 RAW、轨迹和锚星，按源帧分组重新解算，不需重复抄写 CSV 端点。再用 `panorama.attach` 接入合并 manifest。
   两张 360° Mercator 原始 PTGui 底图有共同真星、且其中一张已有可靠命名亮星项目时，可先用 `panorama.transfer_anchors` 输入参考原 TIFF/PTS/项目与目标原 TIFF/PTS。命令分条读取两张原 TIFF，保存星点代理与审计清单；训练星点、独立留出星点及至少四颗命名星附近的原底局部星场均须通过。随后把返回的 `manifest_path` 作为目标 `panorama.align` 或 `panorama.align_project` 的 `target_transfer_manifest`。这只提供目标底图初始天球定位；每张原 RAW 的局部真星留出、天空/地景和源像素有效性仍按原流程逐轨审核，不能因转移成功直接启用流星。旧成片 JPG 不可作为转移输入。
   已有项目要逐批扩充时，使用 `panorama.append` 指定同夜已确认轨迹的 `ids` 或 `groups`，得到保留旧轨迹、来源与参数的新项目副本；随后运行 `panorama.align_project` 并设置 `new_only:true`，只对状态为 `awaiting_alignment` 的新轨迹解算，最后 `panorama.attach` 接入新清单。旧轨迹的对齐与人工判断不会重跑或覆盖。
4. `panorama.inspect` 核查每轨 `status`、星点残差和目标端点。目标地景/天空可见性未知时保持 `review_visibility`、禁用；在原底图核对后，对**单条**使用 `panorama.edit` 的 `confirm_visible`。
5. `panorama.edit` 的 `global_exposure` 设置全部流星曝光 EV，默认 0。单颗 `exposure_ev` 与全局 EV 相加；背景不随此值改变。`set` 可单独改 `mask_width_px`、`feather_px`、`star_removal`、`blend_mode`、曝光和启停。
6. `panorama.export` 从原 RAW 按已保存星点解重新生成各轨局部 16 位像素，再流式合成原尺寸 RGBA16 **经典 TIFF**（Adobe Deflate 标签 8）。响应给出 `output_tiff`、无标记 `preview_jpg`、`labeled_jpg`、`composed_ids` 与 `pending`。导出保留原底图 alpha、ICC、未覆盖像素；完整文件读回可用 TIFF 阅读器检查。可选 `export_meteor_layer:true` 同时输出 `meteor_layer_tiff`：与原底同尺寸、同坐标的 **RGB16 真黑底经典 TIFF**，保留底图 ICC，非流星处 RGB 为 0，包括原底 alpha 为 0 的区域。该选项不更改 `output_tiff`。桌面上勾选“同时导出黑底流星层”。经典 TIFF 有 4GB 文件上限，若实际压缩条带接近上限会明确报错并移除不完整文件；此时需分幅处理。

后期时在 Photoshop 打开原底 TIFF，把黑底流星层作为上方同尺寸图层，不移动像素；若报告 `meteor_layer_blend_mode` 是 `screen`，选“滤色”；若是 `add`，选“线性减淡（添加）”。黑底是实际 RGB 0，不靠透明度再次削弱羽化边缘。多个同模式流星按相应公式累积；16 位整数运算和图层混合实现可能造成极小的量化差异，可用正式融合 TIFF 对照。启用轨迹混用两种模式时，单张图层不能准确重现，程序会给出明确错误；可不选此附加层，仍照常导出融合 TIFF。

需要原像素画质核对时，先用 `panorama.preview_roi` 传目标底图绝对像素 `box:[x0,y0,x1,y1]`（最多 1600 万像素）。它从实际原 RAW 或已验证外调 TIFF 重新投影，使用与完整导出相同的 16 位提取、蒙版、全局和单颗曝光及混合公式；返回原底/融合 PNG 和局部 RGBA16 TIFF。可用它比较全局 0、+0.5、+1 EV，再做一次完整导出。

命令示例（把路径改为本机实际位置，将对象另存为 UTF-8 JSON 后用 `--input`）：

```json
{"selection_csv":"G:\\...\\已选真流星.csv","night":"12.14","base":"C:\\...\\银拱地面不平.tif","ids":["14_c2_orion_DSC04027_0"],"output_dir":"G:\\...\\银拱工作"}
```

```powershell
python -m meteor_cli run panorama.create --input create.json
python -m meteor_cli run panorama.edit --input anchors.json
python -m meteor_cli run panorama.align_project --input align.json
python -m meteor_cli run panorama.attach --input attach.json
python -m meteor_cli run panorama.inspect --input inspect.json
python -m meteor_cli run panorama.edit --input visible.json
python -m meteor_cli run panorama.edit --input exposure.json
python -m meteor_cli run panorama.preview_roi --input preview-roi.json
python -m meteor_cli run panorama.export --input export.json
```

`anchors.json` 的输入是 `{ "project_path": "...", "output_dir": "...", "action": "set_anchors", "anchors": [{"name":"星名","ra_deg": 0,"dec_deg":0,"x":0,"y":0}, ...] }`，四颗以上且每颗坐标实际测定。`align.json` 输入是 `project_path`、`reference_pts`、`output_dir`。`attach.json` 使用前一步返回的 `manifest_path` 作为 `alignment_manifest`。每一步应使用上一步返回的新 `project_path`。`exposure.json` 用 `action="global_exposure"` 和 `global_exposure_ev=0.5`；重复设置 0.5 不会再次叠加。

`export.json` 示例：`{"project_path":"G:\\...\\银拱项目.json","output_dir":"G:\\...\\导出","export_meteor_layer":true}`。省略可选字段即只导出融合图及常规预览。

## 外部调曝光素材

用户可从常规 RAW 编辑器另存与原片主文件名相同的 RGB 16 位 TIFF，再用 `panorama.replace_sources` 的 `action="replace"`、`replacement_dir`、`project_path`、`output_dir` 生成项目副本。替换流程逐张核对尺寸、方向、星场内点和留出星误差，不合格时停止。无 ICC 的外调 TIFF 需要明确传 `declared_color_space="srgb"`；不兼容色彩配置须先在编辑器中正确导出。替换只改变流星像素来源，保存原 RAW 路径、投影、蒙版及全局/单颗曝光。`action="restore"` 可恢复原 RAW。`panorama.inspect` 显示每条来源，正式导出再次从实际来源重投影。

如果目标只是把所有流星拉亮，优先调项目的“全部流星曝光 / EV”：它只改变提取后的流星信号，不改变底图。外调 RAW 若把整张照片背景一起抬亮，可能将亮核和周围背景同时剪切到 16 位上限，**减少**可提取的流星净信号。替换后先用 `panorama.preview_roi` 在原像素 1:1 查看亮核、弱尾与背景，再决定是否导出整幅。

外部编辑器对 RAW 的裁切、旋转、镜头校正或颜色空间更改可能使替换不成立；应使用与原片同方向、同画幅、sRGB 的 16 位 TIFF。任何由测试脚本生成的调曝光文件只能作为回归材料，不能替代用户在软件或常规编辑器中的可复现步骤。
