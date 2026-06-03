"""schema_format 自动解析单元测试（openai, claude, gemini, sharegpt, alpaca, llamafactory, preference, llava）"""
import pytest

from app.services.dataset.schema_format_detector import infer_schema_format


def test_infer_schema_format_empty_config():
    assert infer_schema_format(None) is None
    assert infer_schema_format({}) is None
    assert infer_schema_format({"name": "default"}) is None


def test_infer_schema_format_preference():
    """chosen + rejected -> preference"""
    config = {
        "name": "default",
        "features": {"prompt": "string", "chosen": "string", "rejected": "string"},
        "splits": [],
    }
    assert infer_schema_format(config) == "preference"


def test_infer_schema_format_llava():
    """image/images + conversations 或 messages -> llava"""
    config = {
        "name": "default",
        "features": {
            "image": "string",
            "conversations": {"_type": "Sequence", "feature": {"from": "string", "value": "string"}},
        },
        "splits": [],
    }
    assert infer_schema_format(config) == "llava"

    config2 = {
        "name": "x",
        "features": {"images": "string", "messages": {"_type": "Sequence", "feature": {"role": "string", "content": "string"}}},
        "splits": [],
    }
    assert infer_schema_format(config2) == "llava"


def test_infer_schema_format_llamafactory():
    """conversations + system -> llamafactory"""
    config = {
        "name": "default",
        "features": {
            "system": "string",
            "conversations": {"_type": "Sequence", "feature": {"from": "string", "value": "string"}},
        },
        "splits": [],
    }
    assert infer_schema_format(config) == "llamafactory"


def test_infer_schema_format_sharegpt():
    """conversations/conversation 无 system -> sharegpt"""
    config = {
        "name": "default",
        "features": {
            "conversations": {"_type": "Sequence", "feature": {"from": "string", "value": "string"}},
        },
        "splits": [],
    }
    assert infer_schema_format(config) == "sharegpt"

    config2 = {"name": "x", "features": {"conversation": {}}, "splits": []}
    assert infer_schema_format(config2) == "sharegpt"


def test_infer_schema_format_gemini():
    """contents 或 messages 项含 parts -> gemini"""
    config = {
        "name": "default",
        "features": {
            "contents": {
                "_type": "Sequence",
                "feature": {"role": "string", "parts": {"_type": "Sequence", "feature": {"text": "string"}}},
            },
        },
        "splits": [],
    }
    assert infer_schema_format(config) == "gemini"

    config2 = {
        "name": "default",
        "features": {"messages": {"_type": "Sequence", "feature": {"role": "string", "parts": "string"}}},
        "splits": [],
    }
    assert infer_schema_format(config2) == "gemini"


def test_infer_schema_format_claude():
    """messages + system -> claude"""
    config = {
        "name": "default",
        "features": {
            "system": {"_type": "Value", "dtype": "string"},
            "messages": {"_type": "Sequence", "feature": {"role": "string", "content": "string"}},
        },
        "splits": [],
    }
    assert infer_schema_format(config) == "claude"


def test_infer_schema_format_openai():
    """messages 含 role/content，无 system、无 parts -> openai"""
    config = {
        "name": "default",
        "features": {
            "messages": {"_type": "Sequence", "feature": {"role": "string", "content": "string"}},
        },
        "splits": [],
    }
    assert infer_schema_format(config) == "openai"


def test_infer_schema_format_alpaca():
    """instruction + output -> alpaca"""
    config = {
        "name": "default",
        "features": {
            "instruction": {"_type": "Value", "dtype": "string"},
            "input": {"_type": "Value", "dtype": "string"},
            "output": {"_type": "Value", "dtype": "string"},
        },
        "splits": [],
    }
    assert infer_schema_format(config) == "alpaca"


def test_infer_schema_format_priority():
    """优先级：preference > llava > llamafactory > sharegpt > gemini > claude > openai > alpaca"""
    # preference 优先
    config = {"features": {"chosen": "s", "rejected": "s", "messages": {}}}
    assert infer_schema_format(config) == "preference"
    # llava 优先于 sharegpt
    config = {"features": {"image": "s", "conversations": {}}}
    assert infer_schema_format(config) == "llava"
    # llamafactory（conversations+system）优先于 sharegpt
    config = {"features": {"system": "s", "conversations": {}}}
    assert infer_schema_format(config) == "llamafactory"
    # sharegpt 仅 conversations
    config = {"features": {"conversations": {}}}
    assert infer_schema_format(config) == "sharegpt"


def test_infer_schema_format_unknown():
    config = {"name": "default", "features": {"text": "string", "label": "int64"}, "splits": []}
    assert infer_schema_format(config) is None
