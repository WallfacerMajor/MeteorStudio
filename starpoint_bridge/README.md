# StarPointBridge V2.2 集成

来自 2026-09-19 的用户项目：`C:/Users/meijie/Documents/Codex/2026-09-18/p-s/outputs/StarPointBridge`。
保留其星心匹配、亮星三角形、退化检测、已有工程追加和有序优先＋全局补配逻辑，仅将模块导入改为包内引用。

工具箱 UI 位于 `control_points_workspace.py`，复用共享主题、外部软件设置、纯图标、运行日志和顶层工作区导航。
它独立于 `ptgui_pipeline.py` 的流星参考图对齐链路。

载入 PTS 时可勾选“移除原有控制点”；默认保留。移除仅作用于输出副本，匹配调度不会用旧点跳过照片对；镜头、投影和原 PTS 文件保持不变。

支持 ARW/JPG/PNG/TIFF 与 PTGui 11+ JSON 工程。不支持 HDR 多图分组；非 RAW 图片 EXIF 方向非 1 时拒绝生成坐标。
不分发 Siril/PTGui；使用本机安装版本和用户许可。输入像素、文件名与输入工程保持只读。

验证：`python -m unittest starpoint_bridge.test_bridge starpoint_bridge.test_schedule`；
`python control_points_smoke.py` 用真实 Tk 点击、本机 Siril/PTGui 验证整组三图工程、已有控制点保留和输入哈希不变。
