# Sky5 外置天空模型的选择和接入

目标是得到每个像素属于天空的概率，保留枝间天空，同时把树枝、雪地和灯光留在地景内。所有照片与视频只在本机处理。下面的接口判断与实测结果分开记录，模型大小或公开数据集成绩不能代替夜景实测。

## 候选取舍

| 候选 | 直接接入条件 | 本项目的取舍依据 |
| --- | --- | --- |
| SegFormer ADE20K | 单张 RGB 输入，输出逐类分数，选择天空通道 | 首选对照。可直接比较 [B0 512](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/tree/main/onnx) 和 [B5 640](https://huggingface.co/Xenova/segformer-b5-finetuned-ade-640-640/tree/main/onnx)。[B0 类表](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/blob/main/config.json) 中天空为 2，建筑为 1。 |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | 通用前景分割权重缺少天空语义 | 用于细边候选时需要额外的天空语义约束和前后景方向核验。简单反相会把非主体的雪地或远山划进天空。仅在另行封装成天空概率图后才适合此接口。 |
| [Mask2Former ADE20K](https://huggingface.co/docs/transformers/model_doc/mask2former) | 需先合并类别分数和各查询的掩膜 | 原始查询序号不能当类别序号。导出图内须完成语义后处理，去掉空类别，按天空类别权重汇合掩膜，校验范围再输出。 |
| [SAM 2](https://github.com/facebookresearch/sam2) | 提示驱动的视频分割需先选定对象，并维护跨帧状态 | 适合有用户提示的蒙版传播。现有单图入口没有提示与状态输入，直接使用无法判定画面中哪一侧是天空。 |

## 与现有处理链的约定

1. 仅使用来源可信且获准在本机使用的权重。记录版本、文件 SHA-256、类别表与预处理。外置模型不随本次 Windows 包分发。
2. 启动程序前将环境变量 `METEOR_SKYSEG_ONNX` 指向本地 ONNX 文件。多分类时用 `METEOR_SKYSEG_ONNX_CLASS` 指定从零开始的天空通道索引，默认 1。用 `METEOR_SKYSEG_ONNX_OUTPUT` 指定输出名，留空选第一个输出。更换权重后重启，清除这三个变量并重启可恢复内置模型。
3. [sky_onnx.py](../sky_onnx.py) 使用 ONNX Runtime CPU。要求唯一输入为 NCHW、RGB 三通道、批量 1、float32 或 float16。双线性缩放到模型尺寸，动态高宽各以 640 补足。输入除以 255，再按 [ImageNet 均值和标准差](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/blob/main/preprocessor_config.json) 标准化。权重若已内置归一化，需在导出时消除重复处理。
4. 选定的输出须为空间对齐的有限数值图，支持 1×C×H×W、C×H×W 或 H×W。单通道推荐显式输出 0 到 1 的天空概率，避免所有分数恰好落在此区间时被当成概率。多通道支持类别概率或未归一化分数。不要输出整数类别编号图。
5. 检查实际后端和推理日志，确认走了 ONNXCPU。载入或运行异常时程序尝试内置 SkySeg。可信天空为空时，流星检测与星点匹配使用有效整图，光污染保留全零语义。语义通道选错时可能没有异常，需另外比对开阔天空与地面。

## 8 张夜景 RAW 的本机对照

使用相同的 800 像素宽代理、三视图以及 Sky5 最终雪地和树冠处理。两个 SegFormer 权重均由本机 ONNX Runtime CPU 推理，输出天空通道 2。两个文件的输入高宽均为动态，本次接口实际使用 640×640，B0 的训练标称尺寸为 512×512。这一对照评价当前软件的接入效果。

| 模型与测量文件 | 开阔天空 | 枝间天空 | 普通地景 | 树干细枝 | 边距 ≤8 px | 平均偏差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Sky4 内置](../build/sky4-accept/sky4-release/sky/metrics.json) | 57/57 | 20/34 | 39/39 | 32/40 | 63/66 | 2.203 px |
| [Sky5 内置](../build/sky5-accept/sky5-final-candidate/sky/metrics.json) | 57/57 | 22/34 | 39/39 | 34/40 | 63/66 | 1.884 px |
| [Sky5 + B0](../build/sky4-accept/sky5-b0-final/sky/metrics.json) | 56/57 | 12/34 | 39/39 | 36/40 | 61/66 | 2.205 px |
| [Sky5 + B5](../build/sky4-accept/sky5-b5/sky/metrics.json) | 52/57 | 14/34 | 39/39 | 35/40 | 62/66 | 3.298 px |

两个外置模型多认对 1 至 2 个枝干点，同时少认对 8 至 10 个枝间天空点。两者都漏了开阔天空，未进入默认筛片和视频扫描。BiRefNet、Mask2Former 和 SAM 2 仅做接口评估。此处的 8 张用于迭代回归，不能据此推断所有相机或夜景表现。

另以 1600 像素宽输入按原来的 800 像素坐标复核内置引擎。[Sky4](../build/sky4-accept/sky4-photo1600/sky/metrics.json) 到 [Sky5](../build/sky4-accept/sky5-photo1600/sky/metrics.json) 的开阔天空均为 57/57，枝间天空 23→24/34，普通地景均为 39/39，树干细枝 26→27/40，边界在 8 像素内 61→63/66，平均距离 2.255→1.888 像素。输入尺寸改变会影响细枝和透空之间的取舍，两套口径分开报告。

| 本机文件 | SHA-256 |
| --- | --- |
| [B0](../build/sky5-dev/segformer-b0-ade.onnx) | `3e5c18a4be395f16646438d54c42377ddc202edfa33d5eced0c9506de75c44c2` |
| [B5](../build/sky5-dev/segformer-b5-ade.onnx) | `ea8305f7c32e7d5ccdaa24d97161e4246e027cfef5835c90d0f63454d7fbfb41` |

## 后续复测

固定同一批 8 张 RAW、同一解码与代理图尺寸，在隔离缓存中记录实际输入尺寸、实际后端和耗时。比较原有 170 个分类点和 66 个边界点，同时单列雪地误判。边界距离按 800 像素宽代理图统计，预测边界缺失须单列。若模型以牺牲天空覆盖换取地景命中，须结合 108 张筛片与视频弱迹检查判断，不能仅凭某一个分数替换默认引擎。
