# 知译 v1

知译将带有可复制文本的英文 PDF 翻译成简体中文，生成双语版和中文版 PDF。翻译使用你配置的 OpenAI 兼容服务。

## 使用方法

1. 解压整个 Windows x64 发布目录，双击 `知译.exe`。
2. 打开左侧 **设置**，在 **翻译接口** 填入服务商提供的 Base URL、API Key 和模型名称。点击 **测试连接**，确认可用后点击 **保存设置**。知译会在翻译时根据接口响应和限流情况自动调整发送速度。
3. 回到 **首页**，把 PDF 拖入窗口，或点击拖放区选择文件。在 **翻译** 页确认输出目录后点击 **开始翻译**。完成后可在队列行内或首页 **最近完成** 直接打开双语版与中文版。

点击 **保存设置** 后，API 配置保存在当前 Windows 用户的注册表中，API Key 使用 Windows DPAPI 加密。应用读取旧版配置时会自动迁移现有密钥。首次翻译会校验并恢复随包的 BabelDOC 版面模型、简体中文字体、通用回退字体和其他引擎资源。

知译自动管理并发，并读取服务响应中的配额信息。运行本地部署或兼容网关时，可通过环境变量 `ZHIYI_API_RPM`、`ZHIYI_API_TPM` 设置本进程的保守配额。若已知模型能力，可为新任务设置 `ZHIYI_MODEL_CONTEXT_TOKENS`、`ZHIYI_MODEL_MAX_OUTPUT_TOKENS` 和 `ZHIYI_MODEL_TOKENIZER`。Tokenizer 支持 `conservative`、`o200k_base` 和 `cl100k_base`，已有断点继续使用原批次策略。

输出目录中的 `文件名.translation-stats.json` 记录每轮的请求并发、队列、回包耗时、输出 Token/s、限流与重试次数，以及最终待补译段落数。

## 从源码运行

在源码目录使用 uv 和 Python 3.12.16。要从源码启用新版批次策略，先在 Visual Studio x64 开发者终端用 Rust 1.100.1 构建打过补丁的 BabelDOC wheel。

```powershell
uv sync --locked --python 3.12.16
& .venv/Scripts/python.exe script/build_babeldoc_wheel.py --babeldoc-source ../babeldoc
$wheel = Get-ChildItem build/babeldoc-wheels -Filter '*.whl' | Select-Object -First 1
uv pip install --python .venv/Scripts/python.exe --no-deps --reinstall $wheel.FullName
uv run --no-sync python -m app.main
uv run --no-sync pytest -q
```

## 构建 Windows x64 发布目录

准备 BabelDOC `v0.8.1` 的 Git checkout。使用发布包附带的源码重建时，在 `source/Zhiyi` 下将 `--babeldoc-source ../babeldoc` 改为 `--babeldoc-source ../BabelDOC-v0.8.1.zip`。

```powershell
$env:UV_PROJECT_ENVIRONMENT = 'build/packaging-venv'
uv sync --locked --exact --no-dev --group package --python 3.12.16
$wheel = Get-ChildItem build/babeldoc-wheels -Filter '*.whl' | Select-Object -First 1
uv pip install --python build/packaging-venv/Scripts/python.exe --no-deps --reinstall $wheel.FullName
& build/packaging-venv/Scripts/python.exe script/build_desktop.py --babeldoc-source ../babeldoc
```

构建输出为 `dist/知译`，包括 EXE、运行环境、BabelDOC 离线资源、源码和第三方许可信息。构建脚本从 BabelDOC 的离线资源包生成 `assets/offline_assets_zh.zip`，保留简体中文所需字体和完整的非字体资源。初次构建由 BabelDOC 从上游下载并校验原始资源。

## 上游项目

- 应用层来自 [PDFMathTranslate-next v2.10.2](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next/releases/tag/v2.10.2)。
- PDF 引擎使用 [BabelDOC v0.8.1](https://github.com/funstory-ai/BabelDOC/releases/tag/v0.8.1)。

项目依据 [GNU AGPL v3](LICENSE) 提供。
