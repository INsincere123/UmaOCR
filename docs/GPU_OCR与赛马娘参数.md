# ONNX Runtime CUDA 与赛马娘 OCR 参数

更新于 2026-10-16。默认实现为 **ONNX Runtime CUDA**；OpenVINO 保留 CPU／GPU 设备选择，实际可用性以本机验证为准。下文 2026-10-15 的记录为历史 CUDA 验收，不能证明当前 OpenVINO GPU 运算；2026-10-16 的精简与模型导入验证见 《精简与本地模型验证》（历史记录，可通过 Git 历史查阅）。

## 使用与恢复

默认后端为 ONNX Runtime、设备 GPU，默认开启“赛马娘 OCR 优化”。设备或后端更改重启生效，优化开关立即生效；两者与翻译模式独立。面板显示实际设备和回退原因。GPU 失败后检测、识别统一切到 ONNX Runtime CPU，并重新完整识别，不在同一运行期间循环尝试 GPU。

程序不自动下载模型。正常使用完全本地处理，人工修正和文本翻译缓存不因设备回退或优化切换而删除。设置变化产生的新扫描会使旧结果失效。

主环境已将 CPU `onnxruntime==1.31.0` 替换为 `onnxruntime-gpu==1.31.0`，不能同时安装这两个覆盖同一模块的包。GPU 包包含 CPU provider。恢复入口仍为 `Prepare-Environment.bat -WithOnnxOCR`；运行前关闭 UmaOCR。直接依赖在 `requirements-ocr.txt`，完整锁定在 `requirements-ocr.lock.txt`。

运行库仅位于 `.venv`，未安装系统级 CUDA Toolkit、修改全局 Python、系统 PATH 或驱动。已验证的组合：NVIDIA 驱动 617.42、RTX 3080 Ti Laptop、CUDA runtime/NVRTC 13.4.92、cuDNN 9.27.0.42、cuBLAS 13.8.0.4；其余 NVIDIA 库见锁文件。安装采用 ORT 官方提供的 CUDA／cuDNN pip extras：[官方说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#preload-dlls)。

## 参数与维护

颜色取样来自四张原始游戏图及一张更密集事件裁剪图，主文字色均为 `#794016`，即 RGB(121,64,22)。浅色底包含灰紫图案，不能简单按纯白扣除。

| 参数 | 当前值／行为 |
| --- | --- |
| 检测边长／识别批量 | 960／6，保持原设置 |
| 检测概率阈值／框得分阈值／扩张 | 0.3／0.5／1.6，保持上游默认 |
| 增强强度 | 0.35，固定样本候选评估后选择 |
| 原图补识别置信度 | 0.65，不降低原来的翻译置信度要求 |
| 颜色锚点／种子距离 | RGB(121,64,22)／RGB 欧氏距离小于 32 |
| 抗锯齿连续权重 | 沿局部背景到文字色投影，残差 45 内渐变，不二值化 |
| 浅色像素 | RGB 最小值至少 170，通道极差不超过 70 |
| 区域资格 | 可靠浅色面板；无边框裁剪须宽高比至少 2、浅色占比至少 65% |
| 其他颜色 | 绿色栏白字、彩色前景、暗色与无法确认区域保留原图 |

增强仅改变模型输入中的像素，不改变尺寸或坐标。检测与增量识别使用同一策略，面板、分组、剧情和画面变化仍基于原图。增强结果为空或低置信度时，进行一次原图补识别；正常高置信度输出不固定双跑。Paddle 无局部接口，保留一次完整原图补识别的兼容路径。

项目自行装配检测／识别会话，复用上游预处理、裁剪与后处理，不修改 site-packages，不先创建多余 CPU 会话。CUDA 使用单工作单元、HEURISTIC 卷积算法选择；CPU 辅助／回退四线程、一个调度线程、关闭空转。OpenVINO CPU 为四线程、单流。未进行模型 FP16 转换、量化或引入 TensorRT。

GPU 设备失效会重建两个 CPU 模型，清空 OCR 图像缓存和基线，重做整帧。缓存范围包含实际设备、设备代次、增强版本及参数；开关变化使旧任务失效。GPU／CPU provider 同时列出本身不证明计算发生在 GPU，因此诊断脚本另行检查实际节点记录。

## 本轮检查与基准

执行环境为现有 Python 3.13.16、OpenVINO 2026.4.1、ONNX Runtime GPU 1.31.0。未重启用户应用、停止 Ollama 或操作游戏。

固定样本共 12 项：四张人工转写的游戏裁剪图、两张缩放变体、六张程序生成的数字与否定句／小字／绿色白字／暗底白字／其他颜色／空白对照。人工标注在 `tests/fixtures/game_text/ocr-reference.json`，不是将旧 OCR 输出当正确答案。包含截图截断的姓名栏及标点，CER 保留这些误差；不能外推为全游戏准确率。

每项先执行一次，再记录十次热识别；下表合并非空样本的热请求。输入为图片文件，未经过 DXcam、Ollama 或字幕；无图像结果缓存命中。CPU 时间为进程累积 CPU 毫秒，不是任务管理器百分比。

| 配置 | 热 P50 | 热 P95 | 总 CER | 每样本平均 CPU 时间 |
| --- | ---: | ---: | ---: | ---: |
| ONNX Runtime CPU 原图 | 111.98 ms | 408.07 ms | 5.59% | 548.44 ms |
| ONNX Runtime CUDA 原图 | 22.96 ms | 49.61 ms | 5.82% | 25.26 ms |
| CUDA＋增强 0.35 | 22.91 ms | 40.86 ms | 4.70% | 22.78 ms |
| CUDA＋增强 0.65 | 22.16 ms | 41.53 ms | 4.70% | 23.05 ms |
| CUDA＋增强 0.35、框阈值 0.6 | 23.50 ms | 45.18 ms | 4.70% | 24.74 ms |

增强候选没有增加单样本字符错误、漏行、数字或否定词缺失，零空白误检，输出重复稳定，本批原图补识别次数为零。缩小框扩张至 1.4 使两组缩放样本变差，未采用。增强 0.35 的 P95 最低，保留原阈值与扩张，并将默认强度由基准时的 0.65 调整为 0.35。不默认放大小字，缩放样本用于检验稳健性。上述数值受当时负载和 GPU 状态影响，小幅差异不能当作确定的性能优势。

模型装载及代表性预热约 0.60 秒（ORT CPU）／1.16 秒（CUDA＋0.35），不包含下载、不等于首次程序冷启动；各尺寸第一次推理另行记录在 JSON。单张对白的早期探测中首次 OCR 约 203 ms、随后约 31–32 ms，开启诊断记录，与上述无诊断计时口径不同。

CUDA 节点记录验证通过：检测包含 310 次 CUDA Conv，识别包含 190 次 CUDA Conv、60 次 CUDA MatMul；识别还有 10 次 CPU 节点事件。少量形状操作留在 CPU 是允许的，不宣称全部节点均在 GPU。启动有“未注册 plugin EP device”警告，但传统 CUDA EP 创建成功，真实计算记录已单独核对，不据此把 CPU 冒充 GPU。

`scripts/check_content.py` 已通过真实 CUDA OCR：四张游戏裁剪图分组合并、受控背景聚焦，以及模拟 60 秒背景变化；新增 OCR 任务、字幕版本更新和模型请求均为零。模拟按时间戳推进，未实际游玩一分钟。

自动化检查覆盖设备初始化失败、运行失败、两个模型统一回退、四线程／单请求、RGB 与坐标、白字和其他颜色保护、弱结果补识别、优化开关与缓存失效、界面即时生效与重启设置，以及 CUDA 计算节点验证。本轮全套 295 项通过，Ruff、pip check、git diff --check 和准备脚本 PowerShell 语法检查通过；没有执行包含 Ollama 启停的完整准备入口。

## 复测与待验收

2026-10-15 补充：默认截图频率从 10 Hz 改为 4 Hz，稳定等待与布局复查时间不变。新增用户原图 `event-slanted.png`，识别倾斜平行四边形浅色事件面板，区分接触边缘的背景服装，并去除重复面板。并排独立面板按各自容器组合段落，模糊双列仍不强行合并；无姓名栏的事件保持普通文本用途。真实 CUDA OCR 验证新图三行合为一项，截图检查扩充至五张，全套 298 项通过，Ruff 与差异检查通过。本次没有重新采集上表 12 项基准，也未验证新版实际游戏帧时间。

```powershell
.\.venv\Scripts\python.exe scripts\check_ocr_gpu.py --repeats 10
.\.venv\Scripts\python.exe scripts\check_content.py
.\.venv\Scripts\python.exe scripts\benchmark_ocr.py --backend onnxruntime --device GPU --profile uma --dataset tests\fixtures\game_text\ocr-reference.json --repeats 10 --output reports\ocr-cuda-game-crops.json
```

新版诊断报告按档位保存为 `reports/ocr-gpu-profile/<model_preset>/summary.json`（旧版路径为 `reports/ocr-gpu-profile/summary.json`），包含各配置、输入来源、模型摘要、首轮／热请求、CPU 时间、实际设备和 CUDA trace 路径。`passed` 表示流程执行成功，候选准确率资格另见 `acceptance`；脚本不会自动改默认参数。报告会覆盖上次同名基准输出。

实际游戏中的长时间流畅度、同实例同页面帧时间、与 TranslateGemma 同时推理、真实 DXcam→GPU OCR→字幕、不同 DPI 和显卡负载下的响应仍待验收。本轮图片和受控流程检查不替代这些游戏验证。退出卸载／服务关闭的现有单元回归通过，本轮没有主动启停共享 Ollama 做端到端退出测试。

## 2026-10-16 菜单分行补充

增加浅色棕字多行候选，修复菜单漏行和两行误框成一块，并调整字高／间距自适应合并。开关仍为“赛马娘 OCR 优化”；原检测、其他颜色和原图补识别保留，缓存处理版本已更新。原五张裁剪图和新增菜单六档缩放通过本轮实际 ONNX Runtime CPU 检查；本次没有重新验证 CUDA 节点或 GPU 性能。实现、复测命令和限制见 《菜单分行与自适应合并》（历史记录，可通过 Git 历史查阅）。

## 2026-10-16 PP-OCRv6 三档接入与本轮验证

默认档为 v6 small，增强档为 v6 medium，兼容档为当前 `onnxocr-ppocrv5==0.0.22` 内的 v5 ONNX 模型；包内模型与 Paddle mobile 权重的等价性未建立。两档 v6 使用官方 ONNX 文件及配套字典，资源固定 revision 和 SHA-256 见 `src/umaocr/ocr_models.json`。依赖版本、系统 PATH 和驱动未变，未启动或停止 Ollama，未操作游戏。

v6 DB 参数来自各自官方配置：thresh 0.2、box_thresh 0.45、unclip_ratio 1.4、max_candidates 3000；检测保留项目 960 边长限制，识别输入基准 3×48×320、动态宽度及批量 6。显式 ONNX 参数和赛马娘优化明确指定的参数仍可覆盖默认值。字典按官方顺序提取，由解码器追加空格和 blank；预热时核对真实输出类别数。运行报告记录档位、revision、自定义覆盖、文件路径和 SHA-256，缓存身份包含模型资源摘要。

以下为相同 12 张图片（四张人工转写游戏裁剪、两张缩放变体、六张合成对照），每张首轮后重复 5 次的实际默认参数 `gpu-default` 结果；赛马娘优化开启、强度 0.35。耗时为本轮诊断观测，会受系统负载影响，不是独占硬件的性能承诺。

| 档位 | 热请求 P50 | 热请求 P95 | 字符错误率 | 模型装载及预热 | 相比 v5 退步样本数 |
| --- | --- | --- | --- | --- | --- |
| v6_small | 19.08 ms | 37.45 ms | 1.12% | 1455.22 ms | 0 |
| v6_medium | 37.09 ms | 65.52 ms | 2.01% | 1594.30 ms | 0 |
| v5 | 21.86 ms | 37.27 ms | 4.70% | 1202.46 ms | 0 |

装载与预热不包含模型下载，也不等于首次启动冷盘耗时；每种图片尺寸的首轮另存 `first_run`。两档 v6 在本组样本的字符错误、漏行代理、数字／否定词计数及稳定性比较中均无相对 v5 退步；这是有限样本检查，漏行以输出行数作为代理，不能证明所有文本均正确。medium 在这组图上比 small 更慢且整体错误率更高，保留为可选对照模式。

三档均执行实际 ONNX Runtime CPU／CUDA OCR，检测与识别的 CUDA Conv／MatMul 计算节点检查通过；OpenVINO CPU 在四张游戏裁剪图上真实推理通过。三档五张截图的分组合并、受控聚焦及模拟背景变化检查通过。medium 更贴近字形的检测框曾导致说明图末行分组失败，现将背景采样扩至框周围少量像素，文字颜色仍取框内；新增回归测试，并保留手动忽略、分隔线和双列边界。

另外对三档实际 CUDA 会话的识别调用注入异常，均成功重建检测／识别 CPU 会话，档位及模型摘要不变，代次递增并完整重扫；记录为 `reports/ocr-injected-fallback.json`。此项是受控故障注入，不等于测试真实驱动故障。全套 535 项测试通过，相关 Ruff、pip check、PowerShell 准备脚本语法检查与 Git 差异检查通过。界面切换通过 offscreen Qt 测试，未启动完整桌面应用验证布局。

复测命令（PowerShell 建议先设置 `$env:PYTHONUTF8='1'`）：

```powershell
.\.venv\Scripts\python.exe scripts\check_ocr_gpu.py --model-preset v6_small --repeats 5
.\.venv\Scripts\python.exe scripts\check_ocr_gpu.py --model-preset v6_medium --repeats 5
.\.venv\Scripts\python.exe scripts\check_ocr_gpu.py --model-preset v5 --repeats 5
.\.venv\Scripts\python.exe scripts\compare_ocr_models.py
.\.venv\Scripts\python.exe scripts\check_content.py --model-preset v6_small
```

`check_content.py` 可指定另外两档；`benchmark_ocr.py` 同样支持 `--model-preset`。汇总在 `reports/ocr-gpu-profile/model-comparison.json`，分组报告为 `reports/content-<backend>-<model_preset>.json`，同名重跑会覆盖。图片、模拟背景和 offscreen UI 检查不验证真实捕获、游戏内覆盖、DPI、连续运行、翻译延迟或帧时间；这些仍待单独验收。
