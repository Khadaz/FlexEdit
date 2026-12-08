# -*- coding: utf-8 -*-
"""Qwen prompt template helpers for molecular editing.

Qwen tokenizers normally have ``bos_token=None``. These helpers deliberately do
not prepend LLaMA-style ``<s>``.
"""

from __future__ import annotations

DEFAULT_QWEN_CHEM_SYSTEM_PROMPT = (
    "You are a molecular editing assistant. Follow the user's molecular editing "
    "constraints exactly and return only the requested molecule format."
)


def build_qwen_chat_prompt(
    user_content: str,
    system_prompt: str | None = None,
    add_assistant_prefix: bool = True,
) -> str:
    """Build a Qwen chat-style prompt without adding a BOS token.

    Args:
        user_content: User/instruction content.
        system_prompt: Optional system message. If ``None``, a concise molecular
            editing system prompt is used.
        add_assistant_prefix: If true, append ``<|im_start|>assistant\n`` so the
            model continues as assistant.
    """

    sys = system_prompt if system_prompt is not None else DEFAULT_QWEN_CHEM_SYSTEM_PROMPT
    parts = [
        "<|im_start|>system\n",
        sys.rstrip(),
        "\n<|im_end|>\n",
        "<|im_start|>user\n",
        user_content.rstrip(),
        "\n<|im_end|>\n",
    ]
    if add_assistant_prefix:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def build_plain_prompt(user_content: str) -> str:
    """Return the raw instruction content for non-chat training."""

    return user_content


def apply_qwen_prompt_template(
    user_content: str,
    prompt_template: str = "qwen_chat",
    system_prompt: str | None = None,
    add_assistant_prefix: bool = True,
) -> str:
    """Apply a molecular editing prompt template.

    ``prompt_template`` can be ``qwen_chat`` or ``plain``. Neither mode adds
    LLaMA-style BOS.
    """

    if prompt_template == "qwen_chat":
        return build_qwen_chat_prompt(
            user_content=user_content,
            system_prompt=system_prompt,
            add_assistant_prefix=add_assistant_prefix,
        )
    if prompt_template == "plain":
        return build_plain_prompt(user_content)
    raise ValueError(f"unknown prompt_template={prompt_template!r}; use qwen_chat or plain")
