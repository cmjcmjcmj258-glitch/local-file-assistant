# 离线模型与推理引擎配置指南 (MODELS_SETUP)

本助手采用**零模型也可完整运行、按需加载与即时释放显存**的设计。所有 AI 模型均在本地离线加载，**不引入 PyTorch，不访问任何远程推理 API**。

> 硬件预算参考：**16GB 内存 + 8GB 显存**。

---

## 一、 推荐本地目录结构

默认模型根目录由 `config.json` 中的 `models_dir` 指定（默认为项目下的 `models/`，扫描器已自动屏蔽该目录，不会自索引模型文件）：

```text
local-file-assistant/
├── bin/                             # 按需本地 LLM 服务端（llama.cpp）
│   └── llama-server.exe             # llama.cpp Windows 预编译服务端（CUDA/Vulkan/CPU 版）
└── models/
    ├── ocr/                         # （可选）自定义 RapidOCR PP-OCRv4 ONNX 模型
    │   ├── ch_PP-OCRv4_det_infer.onnx
    │   ├── ch_PP-OCRv4_rec_infer.onnx
    │   └── ch_ppocr_mobile_v2.0_cls_infer.onnx
    ├── bge-small-zh/                # 中文文本语义 Embedding ONNX 模型（512 维）
    │   ├── model.onnx               # 推荐：BAAI/bge-small-zh-v1.5 量化/FP32 ONNX
    │   └── tokenizer.json
    ├── chinese-clip/                # 图文多模态 Embedding ONNX 模型（512 维）
    │   ├── text.onnx                # 推荐：OFA-Sys/chinese-clip-vit-base-patch16 文本编码器
    │   ├── image.onnx               # 推荐：OFA-Sys/chinese-clip-vit-base-patch16 图像编码器
    │   └── tokenizer.json
    └── llama/                       # 按需本地 LLM 权重（4-bit GGUF）
        └── qwen2.5-3b-instruct-q4_k_m.gguf   # 或 7B Q4_K_M（约 2.2GB~4.6GB 显存）
```

---

## 二、 Python 依赖说明（ONNXRuntime 与 RapidOCR）

核心依赖（`fastapi`、`sqlite-vec`、`psutil`、`numpy`、`pywebview` 等）在 Python 3.15 可直接运行。

若需启用 **离线 OCR** 与 **本地 ONNX 向量检索**：
- 需安装可选依赖文件 `requirements-ai.txt`：
  - `onnxruntime`
  - `rapidocr-onnxruntime`
  - `tokenizers`
- **Python 版本提示**：`onnxruntime` 当前在 PyPI 发布的 Windows 预编译轮子支持到 **Python 3.11 ~ 3.14**（尚未发布 `cp315`）。
  - 若需在本机启用 ONNX 向量与 RapidOCR，可使用 Python 3.12 或 3.14 创建虚拟环境后同时安装 `requirements-dev.txt` 与 `requirements-ai.txt`：
    ```powershell
    uv venv --python 3.12 .venv-ai
    uv pip install --python .venv-ai\Scripts\python.exe -r requirements-dev.txt -r requirements-ai.txt
    ```
  - 若仅使用当前 Python 3.15 环境或未安装 `requirements-ai.txt`，软件仍可正常启动、搜索、去重、规则整理、回滚以及按需拉起 `llama-server.exe`（ONNX/OCR 自动处于优雅降级状态）。

---

## 三、 `data/config.json` 配置项对照表

可在界面“设置 -> 离线 AI 模型路径与显存/CPU 控制”中直接填写，或编辑 `data/config.json`：

OCR 启用前需填写检测、识别、方向分类三个本地模型文件。`llama_server_bin` 只从本地 `config.json` 读取，修改后重启。独立 API 模式请先使用终端输出的会话链接，再在界面查看模块状态。

Windows 便携版将离线权重和 tokenizer 放在 EXE 同级的 `models/`，将 `llama-server.exe` 和其 DLL 放在 `bin/`。在 `data/config.json` 中使用 `bin/llama-server.exe` 和 `models/llama/<实际模型名>.gguf`。运行目录由 EXE 位置决定，可整体迁移。

| 配置项 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `models_dir` | `"./models"` | 本地模型根目录（自动排除在文件扫描之外） |
| `scheduler_enabled` | `true` | 是否开启低优先级后台 AI 调度器 |
| `scheduler_cpu_threshold_percent` | `60.0` | CPU 占用超过该阈值时自动暂停 OCR 与向量计算 |
| `scheduler_batch_size` | `4` | 每轮休眠前处理的小批次任务数 |
| `do_not_disturb` | `false` | 勿扰模式开关（开启后立即暂停后台 AI 队列） |
| `ocr_enabled` | `true` | 是否对截图/图片执行离线 OCR（写入 `files_fts`） |
| `ocr_det_model_path` | `null` | 可选，RapidOCR 自定义检测模型 `.onnx` 路径 |
| `ocr_rec_model_path` | `null` | 可选，RapidOCR 自定义识别模型 `.onnx` 路径 |
| `ocr_cls_model_path` | `null` | 可选，RapidOCR 自定义方向分类 `.onnx` 路径 |
| `text_embedding_model_path` | `null` | 中文文本 Embedding `.onnx` 路径（如 `models/bge-small-zh/model.onnx`） |
| `text_embedding_tokenizer_path` | `null` | 文本分词器 `tokenizer.json` 路径 |
| `text_embedding_dim` | `512` | 文本向量维度（`bge-small-zh-v1.5` 为 `512`） |
| `clip_text_model_path` | `null` | 多模态 CLIP 文本编码器 `.onnx` 路径 |
| `clip_image_model_path` | `null` | 多模态 CLIP 图像编码器 `.onnx` 路径 |
| `clip_tokenizer_path` | `null` | 多模态 CLIP `tokenizer.json` 路径 |
| `clip_embedding_dim` | `512` | 图文向量维度（Chinese-CLIP ViT-B/16 为 `512`） |
| `embedder_idle_unload_seconds` | `180` | ONNX 会话与 OCR 引擎空闲超时自动释放内存秒数 |
| `llama_server_bin` | `null` | 本地 `llama-server.exe` 绝对或相对路径 |
| `llm_model_path` | `null` | 本地 4-bit GGUF 模型路径 |
| `llm_port` | `18766` | 仅绑定 `127.0.0.1` 的按需推理端口 |
| `llm_ctx_size` | `4096` | 上下文窗口大小（建议 `4096` 以控制 8GB 显存占用） |
| `llm_gpu_layers` | `99` | 卸载至 GPU 的层数（纯 CPU 推理可设为 `0`） |
| `llm_idle_timeout_seconds` | `180` | 无新请求超过 3 分钟后强杀 `llama-server` 释放显存 |

> **维度变更提示**：若切换不同维度的 Embedding 模型（例如从 512 维更换为 768 维），请重建数据库中的 `vec_text_embeddings` / `vec_image_embeddings` 表或使用新库文件。

---

## 四、 校验方式

1. **查看模块就绪状态**：
   启动后访问 `GET http://127.0.0.1:8765/api/ai/status` 或查看界面底部状态栏：
   - `未配置`：尚未填入有效本地模型文件路径，基础搜索/整理/回滚完全不受影响。
   - `缺依赖`：当前虚拟环境未安装 `onnxruntime` / `rapidocr-onnxruntime`。
   - `待命` / `已释放`：模型路径校验通过，未占用内存与显存，触发时懒加载。
   - `已加载` / `运行中`：正在工作，空闲达阈值后自动释放（也可点击底部“释放显存”手动立即释放）。
2. **命令行验证 `llama-server.exe`（本地离线）**：
   ```powershell
   .\bin\llama-server.exe --version
   ```
3. **验证 `sqlite-vec` 扩展**：
   ```powershell
   .\.venv\Scripts\python.exe -c "import sqlite3, sqlite_vec; c=sqlite3.connect(':memory:'); c.enable_load_extension(True); sqlite_vec.load(c); print(c.execute('select vec_version()').fetchone())"
   ```
