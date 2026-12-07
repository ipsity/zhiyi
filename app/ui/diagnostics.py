ERROR_LABELS = {
    "connect_timeout": "连接超时",
    "read_timeout": "读取响应超时",
    "write_timeout": "发送请求超时",
    "pool_timeout": "等待连接超时",
    "connection_error": "连接失败",
    "network_read_error": "读取网络响应失败",
    "network_write_error": "发送网络请求失败",
    "connection_close_error": "网络连接关闭异常",
    "proxy_error": "代理连接失败",
    "protocol_error": "网络协议错误",
    "unsupported_protocol": "不支持的接口协议",
    "too_many_redirects": "接口重定向过多",
    "response_decoding_error": "响应解码失败",
    "transport_error": "其他网络错误",
    "quota_exhausted": "API 额度耗尽",
    "request_rate_limit": "每分钟请求数超限（RPM）",
    "token_rate_limit": "每分钟 Token 超限（TPM）",
    "concurrency_limit": "并发请求超限",
    "rate_limit_unspecified": "服务限流，原因未明确",
    "context_length_exceeded": "模型上下文超限",
    "content_filtered": "服务内容过滤",
    "bad_request": "请求参数错误",
    "authentication_failed": "API 身份验证失败",
    "payment_required": "接口要求付费",
    "permission_denied": "API 权限不足",
    "endpoint_or_model_not_found": "找不到接口或模型",
    "http_request_timeout": "服务端请求超时",
    "request_conflict": "请求冲突",
    "request_too_large": "请求体过大",
    "unsupported_media_type": "接口不支持请求格式",
    "unprocessable_request": "接口无法处理请求",
    "request_too_early": "服务尚未接受请求",
    "server_error": "服务端错误",
    "other_http_error": "其他 HTTP 错误",
    "unsupported_request_option": "模型不支持请求选项",
    "unsupported_parameter": "接口不支持请求参数",
    "unsupported_output_limit": "模型不支持当前输出上限参数",
    "unsupported_json_mode": "模型不支持 JSON 模式",
    "unsupported_stream_usage": "接口不支持流式用量统计",
    "unsupported_streaming": "接口不支持流式响应",
    "stream_context_limit": "流式请求超过上下文上限",
    "stream_generation_timeout": "服务端流式生成超时",
    "stream_server_error": "流式响应中的服务端错误",
    "missing_choices": "响应缺少翻译选项",
    "model_refusal": "模型拒绝或过滤输出",
    "empty_response": "响应为空",
    "invalid_api_response": "API 响应格式无效",
    "invalid_protected_repair": "占位符补译缺少片段或额外生成了标记",
    "truncated_response": "输出截断",
    "invalid_batch_json": "批次 JSON 格式错误",
    "missing_batch_item": "批次缺少段落 ID",
    "duplicate_batch_item": "批次段落 ID 重复",
    "empty_batch_item": "批次译文为空",
    "unexpected_batch_item": "批次含多余段落 ID",
    "same_as_source": "译文与原文相同",
    "abnormal_length": "译文长度异常",
    "too_similar_to_source": "译文与原文过于相似",
    "placeholder_mismatch": "公式或格式占位符不匹配",
    "missing_batch_translation": "批次缺少可用译文",
    "missing_single_translation": "单段缺少可用译文",
    "translation_budget_exceeded": "上下文或输出预算不足",
    "unsupported_option": "模型参数不兼容",
    "rate_limited": "段落请求受限流影响",
    "transient_request_failure": "段落请求遇到网络或服务故障",
    "engine_failure": "引擎未完成段落请求",
    "other_paragraph_failure": "其他段落错误",
    "document_engine_error": "BabelDOC 引擎错误",
    "subprocess_transport_error": "翻译进程通信错误",
    "subprocess_crash": "翻译进程退出",
    "subprocess_error": "翻译进程异常",
    "input_or_checkpoint_error": "无法读取源文件或断点",
    "paragraph_report_error": "段落核对失败",
    "pdf_output_error": "PDF 输出失败",
    "translation_error": "翻译任务失败",
}


def latest_error_text(error: dict) -> str:
    kind = error["type"]
    label = ERROR_LABELS.get(kind, kind)
    status = error.get("http_status")
    wait = error.get("retry_after_seconds")
    if status is not None:
        label += f"（HTTP {status}）"
    if wait is not None:
        label += f"，服务端要求等 {wait:g} 秒"
    return label


def format_error_counts(stats: dict) -> str:
    latest = (stats.get("passes") or [{}])[-1]
    sections = []
    for label, counts in (
        ("请求和响应异常", latest.get("request_errors", {})),
        ("批次和输出异常", latest.get("response_errors", {})),
        ("段落校验与补译（按段落）", latest.get("paragraph_errors", {})),
        ("任务错误", stats.get("task_errors", {})),
    ):
        if counts:
            lines = [
                f"{ERROR_LABELS.get(kind, kind)}  {count}"
                for kind, count in sorted(counts.items())
            ]
            sections.append("\n".join([label, *lines]))
    statuses = latest.get("http_error_statuses", {})
    if statuses:
        sections.append(
            "HTTP 状态码\n"
            + "\n".join(
                f"HTTP {code}  {count}" for code, count in sorted(statuses.items())
            )
        )
    if stats.get("failed_paragraphs"):
        sections.append(f"待补译  {stats['failed_paragraphs']} 段")
    return "\n\n".join(sections) or "本轮暂无错误记录。"
