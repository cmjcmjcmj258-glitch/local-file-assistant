# Local File Assistant

面向 Windows 的离线桌面文件助手。它在本地建立文件索引，支持全文检索、查重、按规则整理和批次回滚。OCR、语义检索和文档摘要使用可选的本地模型。不配置模型也能使用核心功能。

## 离线启动

- **Windows 便携版**：将整个 `FileAssistant` 目录放在当前用户可写的位置，双击 `FileAssistant.exe`。首次使用前请准备 Microsoft Edge WebView2 Runtime。更新时保留 EXE 同级的 `data/`、`logs/`、`models/` 和 `bin/`。
- **源码运行**：在项目根目录使用已有的开发环境执行下列命令。全新断网环境需要提前准备 Python、`uv` 和本地 wheel 目录，并用 `uv pip install --no-index --find-links .\wheelhouse --python .venv\Scripts\python.exe -r requirements-dev.txt` 安装依赖。

```powershell
.\.venv\Scripts\python.exe app.py
```

启动后在 **设置 → 监听目录** 添加本地目录，再点 **立即扫描**。若只运行后端，用 `main.py` 启动，并在浏览器中打开终端输出的本次会话链接。

两个源码入口默认共用 `data/config.json`。旧版根目录的 `config.json` 在新配置不存在或仅旧配置有监听目录时继续生效。两份配置的非空监听列表冲突时，请通过 `LFA_CONFIG_PATH` 指定要用的文件。便携版会自动排除整个安装目录。

## 放置本地模型

便携版以 EXE 所在目录为基准，源码版以项目根目录为基准。

| 目录 | 文件 |
|---|---|
| `models/` | OCR 的检测、识别、方向分类 ONNX，向量模型的 ONNX 和 `tokenizer.json`，以及 LLM 的 GGUF |
| `bin/` | `llama-server.exe` 和它随附的 DLL |
| `data/` | `config.json`、SQLite 索引与事务历史 |

在设置中填写本地模型路径。配置 LLM 时先从托盘退出，再在 `data/config.json` 中填写 `"llama_server_bin": "bin/llama-server.exe"` 和 `"llm_model_path": "models/llama/<实际文件名>.gguf"`，然后重启。源码版启用 OCR 或向量检索时还需安装兼容的 [可选 AI 依赖](requirements-ai.txt)。完整配置见 [模型配置指南](MODELS_SETUP.md)。

## 快捷键

| 按键 | 操作 |
|---|---|
| `Alt+Space` | 呼出或隐藏面板，可在设置中修改 |
| `↑` / `↓` | 在搜索结果间移动 |
| `Space` / `Alt+P` | 打开或关闭预览。`Space` 适用于结果列表有焦点时 |
| `Enter` / `Ctrl+Enter` | 打开文件 / 在资源管理器中定位 |
| `Esc` | 关闭预览，或隐藏面板到托盘 |

## 安全整理与回滚

先运行 **Dry-Run**，核对源路径、目标和冲突状态，再执行选中的项目。归档到监听目录以外时，先在 `data/config.json` 的 `archive_dirs` 中配置授权目标目录并重启。查重清理时每组至少保留一份文件；需要应用内撤销时选择 **隔离**。

打开 **操作历史 → 一键撤销**，按批次逆序恢复移动和隔离。原位置被占用时会保留现有文件，并在历史中报告冲突。系统回收站操作需在 Windows 回收站中处理。

升级后请重新查重并生成整理预览。生成新预览时，程序清理超过 30 天、未关联任何执行批次的草稿。查重确认框会列出实际处理和保留的路径。常规扫描只复查已登记的外部归档文件。更换向量模型或分词器后，受影响的向量会重新排队，完成前可以使用关键词检索。更多说明见[审计修复记录](AUDIT_FIXES_2026-12-12.md)。

## 验证与构建

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
node --test tests/test_rules_ui.cjs
.\.venv-build\Scripts\python.exe scripts/check_offline.py --portable-root dist/FileAssistant --require-models
.\.venv\Scripts\python.exe scripts/check_offline.py
.\.venv\Scripts\python.exe scripts/sandbox_stress_test.py
.\scripts\build_windows.ps1
```

构建环境需安装 [requirements-build.txt](requirements-build.txt)。需要打包 OCR 和 ONNX 运行库时，再安装 `requirements-ai.txt`。构建产物为 `dist/FileAssistant/`。用 `FileAssistant.exe --smoke-test` 验证打包后的后端，日志在 `logs/file_assistant.log`。离线自检支持 `--require-models`；沙盒支持 `--require-llama` 来验证真实本地 LLM。
