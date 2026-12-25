# pywin32 接入与资源清理

记录日期：2026-10-18。

## 替换范围

| 文件 | 本次改动 |
| --- | --- |
| `src/umaocr/api_translation.py` | 使用 `win32crypt` 加解密 DPAPI，移除手写 BLOB、DLL 函数声明及 `LocalFree` |
| `src/umaocr/service.py` | 使用 `win32job` 管理 Job，使用 `win32process`、`win32event`、`win32api` 恢复线程、等待、查询退出码及释放句柄；移除手写 Job 结构体 |
| `src/umaocr/tracking.py` | 使用 `win32gui`、`win32process` 查询窗口、进程、客户区、标题、前台及枚举窗口 |
| `src/umaocr/capture.py` | 使用 `win32api` 读取显示器名称、边界和窗口所在显示器，移除重复的 MonitorInfo 结构及回调声明 |
| `src/umaocr/windows.py` | 使用 `win32gui` 注册及注销全局快捷键；继续通过 Qt 原生事件过滤器分发 |

依赖固定为 `pywin32==312`，同步维护 `requirements.txt`、基础锁文件和完整 OCR 锁文件。环境诊断增加实际使用模块的导入和版本记录。安装沿现有 `scripts/Prepare-Environment.ps1 -MainDependenciesOnly` 入口执行，对应用户入口为 `Prepare-Environment.bat -MainDependenciesOnly`；未运行系统级 pywin32 post-install，未修改全局环境或 `.venv-wgc`。

## 保留边界

本机安装的 pywin32 312 没有暴露这里使用的 `SetThreadDpiAwarenessContext`、`GetDpiForWindow`、`SetWindowDisplayAffinity`、`DwmGetWindowAttribute`。这些接口及 Qt 传入 MSG 指针的映射继续使用原有小段 `ctypes` 适配，物理像素和捕获排除语义不变。窗口诊断脚本使用的 `WindowsProvider.api` 入口继续保留。

pywin32 的 STARTUPINFO 没有现有启动所需的 `lpAttributeList.handle_list`，因此进程创建保留 CPython `_winapi.CreateProcess` 与标准库 STARTUPINFO。仍以隐藏、挂起状态创建，只有日志句柄在显式继承白名单内；创建后恢复日志句柄原有的继承标记。先将进程加入 Job，再恢复主线程，不能直接用普通 Popen 或无白名单的 CreateProcess 代替。

Job 保持独立、匿名、不可继承并启用 kill-on-close。pywin32 312 的 Job 名称参数不接受 `None`，这里传入空字符串；本机独立 Job 配置及双子进程隔离检查通过。

启动中任一步骤失败，已创建的挂起进程也须终止并关闭进程／线程句柄。显式终止 Job 报错时仍关闭 Job，借助 kill-on-close 清理进程，再等待退出、释放句柄并报告失败。重复关闭不重复释放已关闭资源。

DPAPI 继续使用当前 Windows 用户和 `CRYPTPROTECT_UI_FORBIDDEN`，文件路径和原始密文格式不变，不需要重填已有密钥。原生加解密错误只返回程序自有中文提示。测试使用临时密文与假密钥，没有读取或改写用户现有密钥文件。

pywin32 原生错误不继承 OSError。窗口销毁竞争按原有无有效快照／非前台处理；需要传播的系统调用错误转换为保留 WinError 编号的 OSError。快捷键注册失败继续显示原有提示，注销时只处理本实例成功注册的 ID。

## 本轮验证

相关测试去重共 **210 项通过**，没有运行全套回归：

- `tests/test_pywin32_integration.py`：13 项专项检查，包含真实 DPAPI 双向兼容、自建隐藏原生窗口、窗口销毁及前台规则、模拟快捷键冲突，以及真实子进程与故障注入。
- `tests/test_service_shutdown.py`、`test_api_translation.py`、`test_llama_runtime.py`、`test_model_control.py`、`test_engine_threads.py`、`test_window_tracking.py`、`test_window_binding.py`、`test_window_capture_backend.py`、`test_capture_sharing.py`、`test_window_overlay_ui.py`：197 项相关检查。

子进程专项检查验证了加入 Job 后才恢复线程、隐藏和挂起标志、日志句柄白名单、Unicode／含空格参数、工作目录与环境透传、stdout／stderr、正常退出码、Job 限制设置／加入 Job／恢复线程／恢复继承标记失败后的清理、显式终止失败时的 kill-on-close，以及后代进程清理。既有关闭检查验证了独立子进程互不影响和父进程异常退出后的子进程清理。只终止本轮测试创建的进程。

主环境安装与 `pip check` 通过；另外在临时干净 Python 3.13 环境按基础锁文件约束安装 pywin32，依赖检查和实际导入通过，临时环境随后清理。本次修改范围的 Ruff 和 Git 差异检查通过。

这些结果不是实际游戏、真实 DXcam／WGC 捕获、手动全局快捷键操作、多显示器／跨 DPI 或长时间运行验收。本轮没有启动 OCR、专用翻译模型或真实 API 请求，也未操作游戏窗口。

## 库接口参考

- [pywin32 Job 接口](https://timgolden.me.uk/pywin32-docs/win32job.html)
- [DPAPI CryptProtectData](https://timgolden.me.uk/pywin32-docs/win32crypt__CryptProtectData_meth.html)
- [pywin32 STARTUPINFO](https://timgolden.me.uk/pywin32-docs/PySTARTUPINFO.html)
