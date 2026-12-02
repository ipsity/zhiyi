# 知译 v1

知译将带有可复制文本的英文 PDF 翻译成简体中文，生成双语版和中文版 PDF。翻译使用你配置的 OpenAI 兼容服务。

## 使用方法

1. 解压整个 Windows x64 发布目录，双击 `知译.exe`。
2. 在 **API 设置** 填入服务商提供的 Base URL、API Key 和模型名称。点击 **测试连接**，服务可用后点击 **保存配置**。
3. 添加 PDF，选择输出目录，然后点击 **开始翻译**。完成后可直接打开结果或输出目录。

点击 **保存配置** 会在当前 Windows 用户的注册表中存储 API 配置，API Key 以明文保存。首次翻译会将随包提供的 BabelDOC 模型和字体写入当前用户的缓存目录。

## 从源码运行

在源码目录使用 uv 和 Python 3.12.16。

```powershell
uv run --locked --python 3.12.16 python -m app.main
uv run --locked pytest -q
```

## 构建 Windows x64 发布目录

准备 BabelDOC `v0.8.1` 的 Git checkout。使用发布包附带的源码重建时，在 `source/Zhiyi` 下将 `--babeldoc-source ../babeldoc` 改为 `--babeldoc-source ../BabelDOC-v0.8.1.zip`。

```powershell
$env:UV_PROJECT_ENVIRONMENT = 'build/packaging-venv'
uv run --locked --exact --no-dev --group package --python 3.12.16 python script/build_desktop.py --babeldoc-source ../babeldoc
```

构建输出为 `dist/知译`，包括 EXE、运行环境、BabelDOC 离线资源、源码和第三方许可信息。构建时如需生成离线资源包，BabelDOC 会从上游下载并校验资源。

## 上游项目

- 应用层来自 [PDFMathTranslate-next v2.10.2](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next/releases/tag/v2.10.2)。
- PDF 引擎使用 [BabelDOC v0.8.1](https://github.com/funstory-ai/BabelDOC/releases/tag/v0.8.1)。

项目依据 [GNU AGPL v3](LICENSE) 提供。
