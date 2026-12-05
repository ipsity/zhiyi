import json

from app.services.translation_service import _paragraph_diagnostics


def test_paragraph_diagnostics_distinguish_quality_and_placeholder_failures(tmp_path):
    report = {
        "page": [
            {
                "paragraph": [
                    {
                        "paragraph_id": "p1",
                        "output": "译文",
                        "llm_translate_trackers": [
                            {
                                "fallback_to_translate": True,
                                "placeholder_full_match": False,
                                "error_message": "Translation result is too long or too short.",
                            }
                        ],
                    },
                    {
                        "paragraph_id": "p2",
                        "output": "公式译文",
                        "llm_translate_trackers": [
                            {
                                "fallback_to_translate": True,
                                "placeholder_full_match": False,
                                "error_message": "placeholder mismatch",
                            }
                        ],
                    },
                    {
                        "paragraph_id": "p3",
                        "output": "正常译文",
                        "llm_translate_trackers": [
                            {
                                "fallback_to_translate": False,
                                "placeholder_full_match": True,
                                "error_message": "",
                            }
                        ],
                    },
                ]
            }
        ],
        "cross_page": [],
        "cross_column": [],
    }
    path = tmp_path / "tracking.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert _paragraph_diagnostics(path) == {
        "fallback_paragraphs": 2,
        "quality_rejections": 1,
        "placeholder_failures": 2,
        "paragraph_translation_errors": 2,
    }
