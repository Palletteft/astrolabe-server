from __future__ import annotations

from typing import Any, Dict, List

from transformers import AutoTokenizer


def _normalize_input_ids(value: Any) -> List[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    if isinstance(value, list):
        return [int(v) for v in value]
    return [int(v) for v in list(value)]


class HuggingFaceChatTokenizer:
    """Minimal tokenizer wrapper needed by vendored L1 tokenize."""

    def __init__(self, model_name: str, *, trust_remote_code: bool = True) -> None:
        self.model_name = model_name
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )
        eos_id = self._tokenizer.eos_token_id
        if eos_id is None:
            eos_id = self._tokenizer.pad_token_id
        self.eos_id = 0 if eos_id is None else int(eos_id)

    def tokenize(self, text: str) -> List[int]:
        return _normalize_input_ids(self._tokenizer.encode(text, add_special_tokens=False))

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        return_dict: bool = False,
        tools: Any = None,
    ) -> Any:
        kwargs: Dict[str, Any] = {
            "conversation": messages,
            "tokenize": tokenize,
            "add_generation_prompt": add_generation_prompt,
        }
        if tools is not None:
            kwargs["tools"] = tools

        result = self._tokenizer.apply_chat_template(**kwargs)
        if not return_dict:
            return result

        if isinstance(result, dict):
            input_ids = result.get("input_ids", result)
        elif hasattr(result, "data") and isinstance(result.data, dict):
            input_ids = result.data.get("input_ids", result)
        else:
            input_ids = result
        return {"input_ids": _normalize_input_ids(input_ids)}


def build_tokenizer(model_name: str) -> HuggingFaceChatTokenizer:
    return HuggingFaceChatTokenizer(model_name, trust_remote_code=True)

