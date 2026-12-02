# Phase 0–1 基线与集成记录

## 固定版本

| 组件 | 版本 | Git commit |
|---|---|---|
| PDFMathTranslate-next | `v2.10.2` | `07022b4d8585330c6b8413dd2cea9d203d1efb36` |
| BabelDOC | `v0.8.1` | `082cfd5b71eb6372a303dc692102314b7d9f5d43` |
| Python | `3.12.16` | 本机 uv 管理的 Windows x64 解释器 |

两个源码仓库均检出官方指定 tag。集成在本机 Windows 环境验证，没有使用虚拟机。

## 基线变更

- 将 `babeldoc` 约束改为 `==0.8.1`。
- 将 Python 支持范围改为 `>=3.12,<3.13`，与知译 v1 统一使用 Python 3.12 的设计一致；BabelDOC v0.8.1 本身要求 Python 至少 3.11，原 Next 的 3.10 支持范围无法解析。
- 生成并纳入版本控制的 `uv.lock`。移除 `.gitignore` 中对 `uv.lock` 的忽略规则。
- 加入 `huggingface-hub<1.0`，避免现存 Gradio 5.1 在导入时引用已从新版本移除的 `HfFolder`。后续移除旧 GUI 时可重新评估此项。

## BabelDOC API 核对

静态比对了 `high_level.py` 中传入 `TranslationConfig` 的 42 个参数：v0.8.1 均接受，没有使用已删除或改名的构造参数。`async_translate(translation_config=...)`、`cancel_translation()`、`create_progress_handler`、术语对象和进度事件接口均存在。

运行环境实际导入版本为 BabelDOC `0.8.1`、Next `2.10.2`。配置构造、BabelDOC 解析与排版阶段、OpenAI 翻译器、完成事件和 PDF 输出均已通过真实执行验证。

## 本机端到端验证

从工作区根目录的 `.env` 读取 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 和 `OPENAI_MODEL`；未在日志或本文件记录密钥及 Base URL。OpenAI-compatible completion 请求成功，服务返回模型名 `deepseek-flash-2`。

通过 Next `do_translate_async_stream` 和 Windows 本机 multiprocessing `spawn` 执行了三份 PDF：

- 仓库的 `translate.cli.plain.text.pdf`：成功，生成双语和单语 PDF。
- 仓库的 `translate.cli.text.with.figure.pdf`：成功，覆盖论文双栏及图形内容，生成双语和单语 PDF。
- 本机生成的公式密集样本 `formula_dense.pdf`：成功，经过公式识别、翻译、排版和输出，生成双语和单语 PDF。

生成文件位于工作区根目录 `.phase1-output/`；公式密集输入位于 `.phase1-input/`。三个任务都收到 `finish` 事件，输出 PDF 可由 PyMuPDF 重新打开并提取文本。

## 测试状态

- `uv lock --check`：通过，锁文件可复现。
- `pytest tests/config test -q`：`68 passed`。
- 全量上游测试：`79 passed, 20 failed`。失败集中在旧 Gradio GUI 测试：其事件绑定使用 `show_progress_on`，当前 Gradio `5.1.0` 的事件 API 不接受该参数。该问题位于 Phase 1 暂时保留的旧 GUI，不影响 BabelDOC 集成或配置测试；PySide6 替换 GUI 时应以新界面测试取代这些旧 GUI 测试。

## Phase 1 结论与未覆盖项

指定版本已固定；本机 API、Windows 子进程、普通 PDF、双栏论文、公式密集 PDF 到 PDF 输出的端到端流程均已跑通。此结果满足进入 Phase 2 源码裁剪的技术门槛。

目前只验证了英文到中文和一页代表性样本。长篇 PDF、取消清理、API 异常、图表/引用复杂样本，以及干净 Windows 环境尚未验收；这些需要在后续阶段持续补齐。输出 PDF 的视觉质量仍需人工抽查。
