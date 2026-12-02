# 知译桌面版验证记录

## 应用层裁剪

- 保留 OpenAI 和 OpenAI-compatible 配置，共用 OpenAI 翻译器。自动术语提取默认关闭。
- 移除 Gradio、Web 入口及专属依赖。BabelDOC 0.8.1 的核心引擎仍作为独立锁定依赖使用。
- BabelDOC 0.8.1 已弃用 `table_model` 参数，应用层移除了这个参数和对应选项。
- `uv lock --check` 通过。`uv run --locked pytest -q` 为 59 项通过。

## Windows 桌面端

- PySide6 窗口验证了真实 API 连接、PDF 队列、配置保存、中文输入和输出路径，以及双语版和中文版的结果入口。
- 在翻译子进程启动后取消任务，确认子进程退出。随后在同一个窗口重试成功。
- Win x64 GUI 子系统的 PyInstaller 构建产出了 `知译.exe`。运行目录包含 Hyperscan 的原生 DLL、BabelDOC Rust 扩展、Qt 插件和离线资源包。
- 在本机使用仅包含 Windows 系统目录的 PATH 打开 EXE，经原生文件选择器导入 PDF，调用真实 API 并生成双语版和中文版。两份结果均可由 PyMuPDF 打开并提取中文文本。
- 使用独立的空缓存目录重试一页短文。EXE 从随包资源恢复版面模型，连接真实 API 并生成两个 PDF。

## 验收范围

当前验证在本机 Windows x64 完成。较复杂的一页样本在空缓存下超过了 100 秒测试窗口，同一样本在已有缓存时完成。独立的干净 Windows 环境、首次翻译和长文档性能、复杂版面的逐页视觉比对仍待验收。
