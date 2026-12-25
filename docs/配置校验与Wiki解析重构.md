# 配置校验与 Wiki 解析重构

记录日期：2026-10-18。

## 配置边界

`src/umaocr/settings_schema.py` 使用 Pydantic 声明 OCR、翻译、应用、字幕、窗口绑定、过滤及 API 高级选项的类型、枚举、数值范围和默认值。`load_settings()` 仍返回普通字典，调用方无需转换为模型对象。

配置优先级仍为程序默认值、`config/development.yaml`、允许保存的用户字段。用户设置的文件格式及保存白名单保持不变；自定义 OCR／翻译参数继续保留。加载失败不重写用户设置。

以下规则继续保留为项目逻辑：

- 旧 Paddle 后端迁移为 ONNX Runtime；未知下载来源恢复为 ModelScope。
- 字号、透明度沿原有整数转换和限幅处理；窗口进程名仍忽略大小写核对。
- 相对 ROI 与忽略区域按现有几何规则检查。
- 稳定时间不得超过最大等待时间。
- API 地址规范化、模型名单行限制和中文错误提示保持由程序管理。

其他声明字段使用严格校验，不将字符串或布尔值自动转换为数值。非有限数值、错误类型的字幕锁定值或坐标会被拒绝。OCR 增强配置缺项时由模型补齐已有运行默认值。API 高级选项继续忽略无关字段，默认并发 1、请求间隔 0、小批量开启。

Pydantic 的错误被转换为程序自有中文 `ValueError`；不将库的输入值、错误上下文或完整诊断输出到界面。采集、模型请求、API 冷却与并发调度没有接入新的调度框架。

## Wiki 解析边界

`src/umaocr/wiki_terms.py` 使用 Beautiful Soup 的 `html.parser` 后端提取表格、单元格、图片 alt、换行和技能名称。HTML 属性顺序及单双引号不再依赖原来的字符串／正则匹配。

保留的业务规则包括表头与列数核对、唯一名称表、技能数量与分页一致性、名称字段白名单、译名冲突取舍和繁简转换。表格中的 `<br>` 保留为姓名分行，技能名称中的 `<br>` 保留为空格，普通行内标签不插入额外空格；嵌套表格不贡献外层名称和图片。

Beautiful Soup 会修复残缺标签，因此另保留一个只核对源码闭合位置的标准库 `HTMLParser` 检查器。目标表格、行、单元格均须有对应的实际结束标签，不能把自动补全的树当作完整快照；注释及脚本中的伪结束标签不能充当闭合证据。此处有意保留严格要求显式结束标签的导入策略。

本次没有执行联网词典更新，也没有改写现有词典或 Wiki 快照。

## 依赖与恢复

- 直接依赖新增 `pydantic==2.14.1`、`beautifulsoup4==4.15.0`。
- `requirements.lock.txt` 与完整 OCR 锁文件同步锁定新增传递依赖；已有依赖版本保持不变。
- 环境检查脚本增加两个模块的导入和版本记录。
- 已通过现有 `scripts/Prepare-Environment.ps1 -MainDependenciesOnly` 入口准备主环境；对应用户入口为 `Prepare-Environment.bat -MainDependenciesOnly`，不准备 OCR／翻译资源或修改 WGC 环境。

## 本轮验证

相关测试去重共 **379 项通过**，没有运行全套回归。

| 范围 | 实际检查 |
| --- | --- |
| 配置与 API、基础流程 | `test_settings_schema.py`、`test_api_limits.py`、`test_api_translation.py`、`test_pipeline.py`，115 项 |
| Wiki 下载与导入 | `test_wiki_terms.py`、`test_wiki_download.py`，最终 53 项；包含补充截断用例发现问题后的修复重跑 |
| 设置上下游 | `test_window_overlay_ui.py`、`test_model_management.py`、`test_ocr_models.py`、`test_ocr_backends.py`、`test_window_tracking.py`、`test_glossary.py`、`test_dictionary_management.py`，211 项 |
| 配置兼容对照 | 在临时目录对默认配置、API／自定义参数、旧配置迁移三组数据，比较改动前后的完整加载结果，均相同 |
| 依赖 | 主环境安装及 `pip check` 通过；另外用临时干净 Python 3.13 环境按基础锁文件约束安装两个新库，`pip check` 和实际导入通过，临时环境随后清理 |
| 静态与差异 | 本次 Python 修改范围的 Ruff 检查及 `git diff --check` 通过 |

测试和静态检查不代表真实游戏捕获、OCR／模型执行、手动 GUI 操作或当前 BWIKI 在线页面导入已经验收。本轮没有启动游戏、OCR 或专用翻译模型；API 请求使用模拟 HTTP。
