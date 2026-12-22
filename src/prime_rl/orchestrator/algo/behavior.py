"""Conservative behavior flags over sampled assistant messages, not observations."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class BehaviorFlags:
    malformed_tool_nodes: tuple[int, ...] = ()
    reasoning_only_end: bool = False
    unverified_final_edit: bool = False

    @property
    def penalize(self) -> bool:
        return bool(self.malformed_tool_nodes) or self.reasoning_only_end or self.unverified_final_edit


EDIT_TOOL_NAMES = frozenset(
    {
        "edit",
        "write",
        "edit_file",
        "write_file",
        "create_file",
        "apply_patch",
        "multi_edit",
        "str_replace",
        "str_replace_editor",
        "patch",
    }
)
VERIFY_TOOL_NAMES = frozenset(
    {
        "bash",
        "shell",
        "exec",
        "run_command",
        "terminal",
        "execute",
        "run_bash",
    }
)


def _call_name(call: dict) -> str:
    fn = call.get("function") or call
    name = fn.get("name") or ""
    return str(name).strip().lower()


def _text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(part.get("text", "") for part in value if isinstance(part, dict))
    return ""


def _unquoted(text: str) -> str:
    text = re.sub(r"```.*?(?:```|$)|~~~.*?(?:~~~|$)", "", text, flags=re.S)
    text = re.sub(r"`[^`\n]*`", "", text)
    return re.sub(r"(?m)^\s*>.*$", "", text)


def detect_behavior(trace, *, check_unverified_final_edit: bool = False) -> BehaviorFlags:
    if trace.has_error:
        return BehaviorFlags()
    nodes = []
    malformed = []
    last_edit_pos = -1
    last_verify_pos = -1
    call_pos = 0
    for index, node in enumerate(trace.nodes):
        if not node.sampled or not any(node.mask):
            continue
        message = node.message
        if not isinstance(message, dict):
            message = message.model_dump(exclude_none=True)
        if message.get("role") != "assistant":
            continue
        nodes.append((index, message))
        # Parsed calls have already passed the renderer. Never scan their argument
        # payloads, which may intentionally manipulate tool-format examples.
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            if check_unverified_final_edit:
                for call in tool_calls:
                    name = _call_name(call)
                    if name in EDIT_TOOL_NAMES:
                        last_edit_pos = call_pos
                    elif name in VERIFY_TOOL_NAMES:
                        last_verify_pos = call_pos
                    call_pos += 1
            continue
        text = _unquoted("\n".join(_text(message.get(k)) for k in ("reasoning_content", "content")))
        # Detect an unexecuted XML-shaped action regardless of what precedes the
        # function: any SPECIAL_n, another tag, plain text, or no opener at all.
        function = re.search(r"<function=[^>\n]+>", text)
        if function:
            body = text[function.end() :]
            if "<parameter=" in body and ("</function>" in body or "</tool_call>" in body):
                malformed.append(index)
    normal_exit = bool(nodes and not trace.is_truncated and trace.stop_condition in ("agent_completed", "finished"))
    empty_end = False
    if normal_exit:
        index, message = nodes[-1]
        call = next((c for c in reversed(trace.calls) if c.node == index), None)
        empty_end = bool(
            call is not None
            and call.error is None
            and call.finish_reason == "stop"
            and _text(message.get("reasoning_content")).strip()
            and not _text(message.get("content")).strip()
            and not message.get("tool_calls")
        )
    unverified_final_edit = bool(
        check_unverified_final_edit and normal_exit and last_edit_pos >= 0 and last_verify_pos < last_edit_pos
    )
    return BehaviorFlags(tuple(malformed), empty_end, unverified_final_edit)
