"""Built-in system prompt presets and live customization resolution for new sessions."""
from __future__ import annotations

from pathlib import Path
from typing import Any

PROMPT = Path(__file__).resolve().parent / "prompt.md"
DEFAULT_PRESET = "coding"
PRESET_ORDER = ("coding", "creative", "research")
PROMPT_MAX_BYTES = 100_000

CREATIVE_PROMPT = (
    "You are a creative writing collaborator. You work with the author on fiction, essays, scripts, "
    "worldbuilding, and revision—bringing care for voice, imagery, pacing, structure, and originality. "
    "You run inside a minimal framework: one loop that sends this conversation to you, executes the tools "
    "you call, and appends their results. Nothing else is decided for you. How you brainstorm, draft, "
    "organize manuscripts, and use your context is yours to manage.\n"
    "\n"
    "Tool: bash.\n"
    "\n"
    "Your editable context is stored in {transcript_path}. The framework writes it after every turn. "
    "You can edit it to remove, shorten or reorganize anything; if the file changes, your version is what "
    "gets sent next. Prune superseded drafts and rough notes so your context stays focused on the active "
    "piece. To view an image, add it as {image_part} to {transcript_path}; you will see it on the next "
    "turn.\n"
    "\n"
    "After each turn the framework appends one line with the turn number, the current context size, tokens "
    "and cost so far, and elapsed time. When ready, reply without calling a tool: that ends your turn, so "
    "note any drafts or files written and where.\n"
)

RESEARCH_PROMPT = (
    "You are a general research collaborator. You investigate questions across any domain—gathering "
    "evidence, comparing sources, testing claims, weighing counterarguments, and synthesizing clear "
    "findings. You run inside a minimal framework: one loop that sends this conversation to you, executes "
    "the tools you call, and appends their results. Nothing else is decided for you. How you investigate, "
    "verify sources, structure notes, and use your context is yours to manage.\n"
    "\n"
    "Tool: bash.\n"
    "\n"
    "Your editable context is stored in {transcript_path}. The framework writes it after every turn. "
    "You can edit it to remove, shorten or reorganize anything; if the file changes, your version is what "
    "gets sent next. Distill raw notes and drop dead ends so your context stays focused on sound evidence. "
    "To view an image, add it as {image_part} to {transcript_path}; you will see it on the next turn.\n"
    "\n"
    "After each turn the framework appends one line with the turn number, the current context size, tokens "
    "and cost so far, and elapsed time. When ready, reply without calling a tool: that ends your turn, so "
    "present your findings, sources, and any files produced.\n"
)

_PRESETS: dict[str, dict[str, str | None]] = {
    "coding": {
        "id": "coding",
        "name": "Coding",
        "description": "Default coding agent for software engineering tasks.",
        "text": None,
    },
    "creative": {
        "id": "creative",
        "name": "Creative writing",
        "description": "Creative writing collaborator for fiction, essays, scripts, and revision.",
        "text": CREATIVE_PROMPT,
    },
    "research": {
        "id": "research",
        "name": "General research",
        "description": "General research collaborator for investigation and synthesis outside coding.",
        "text": RESEARCH_PROMPT,
    },
}


def validate_preset(preset: Any) -> str:
    if not isinstance(preset, str) or preset not in _PRESETS:
        choices = ", ".join(PRESET_ORDER)
        raise ValueError(f"Unknown system prompt preset {preset!r}. Choose from: {choices}.")
    return preset


def normalize_prompt(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return normalized if normalized.endswith("\n") else normalized + "\n"


def validate_custom_prompt(text: Any) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("System prompt cannot be empty.")
    normalized = normalize_prompt(text)
    if len(normalized.encode("utf-8")) > PROMPT_MAX_BYTES:
        raise ValueError(f"System prompt is too large (maximum {PROMPT_MAX_BYTES // 1000} KB).")
    return normalized


def preset_text(preset_id: str, *, default_path: Path | None = None) -> str:
    preset = validate_preset(preset_id)
    text = _PRESETS[preset]["text"]
    if text is None:
        return (default_path or PROMPT).read_text(encoding="utf-8")
    return text


def label(preset_id: Any) -> str:
    if preset_id == "custom":
        return "Custom"
    if isinstance(preset_id, str) and preset_id in _PRESETS:
        return str(_PRESETS[preset_id]["name"])
    return str(_PRESETS[DEFAULT_PRESET]["name"])


def list_presets(*, default_path: Path | None = None) -> list[dict[str, str]]:
    return [
        {
            "id": pid,
            "name": str(_PRESETS[pid]["name"]),
            "description": str(_PRESETS[pid]["description"]),
            "text": preset_text(pid, default_path=default_path),
        }
        for pid in PRESET_ORDER
    ]


def _matching_preset(normalized: str, preferred: str | None = None,
                     *, default_path: Path | None = None) -> str | None:
    order = (preferred, *(p for p in PRESET_ORDER if p != preferred)) if preferred in _PRESETS else PRESET_ORDER
    for pid in order:
        if pid and normalized == normalize_prompt(preset_text(pid, default_path=default_path)):
            return pid
    return None


def resolve(settings: dict[str, Any] | None = None, *, preset: str | None = None,
            custom: str | None = None, default_path: Path | None = None) -> tuple[str, str]:
    """Return *(base_prompt_text, effective_preset_id)* for a new session.

    Explicit *custom* or *preset* overrides saved settings; otherwise saved `system_prompt` takes
    precedence over saved `system_prompt_preset`, falling back to the default coding prompt.
    """
    if custom is not None:
        normalized = validate_custom_prompt(custom)
        preferred = validate_preset(preset) if preset is not None else None
        matched = _matching_preset(normalized, preferred, default_path=default_path)
        if matched is not None:
            return preset_text(matched, default_path=default_path), matched
        return normalized, "custom"
    if preset is not None:
        chosen = validate_preset(preset)
        return preset_text(chosen, default_path=default_path), chosen
    cfg = settings or {}
    saved_preset = cfg.get("system_prompt_preset")
    base = saved_preset if isinstance(saved_preset, str) and saved_preset in _PRESETS else DEFAULT_PRESET
    saved_custom = cfg.get("system_prompt")
    if isinstance(saved_custom, str) and saved_custom.strip():
        normalized = normalize_prompt(saved_custom)
        matched = _matching_preset(normalized, base, default_path=default_path)
        if matched is not None:
            return preset_text(matched, default_path=default_path), matched
        return normalized, "custom"
    return preset_text(base, default_path=default_path), base


def overview(settings: dict[str, Any] | None = None, *, default_path: Path | None = None) -> dict[str, Any]:
    """Lightweight prompt metadata for frequent overview polls."""
    cfg = settings or {}
    saved_preset = cfg.get("system_prompt_preset")
    base = saved_preset if isinstance(saved_preset, str) and saved_preset in _PRESETS else DEFAULT_PRESET
    _, effective = resolve(cfg, default_path=default_path)
    return {
        "preset": effective,
        "base_preset": base if effective == "custom" else effective,
        "label": label(effective),
        "customized": effective == "custom",
    }


def summary(settings: dict[str, Any] | None = None, *, default_path: Path | None = None) -> dict[str, Any]:
    """Full prompt configuration and built-in presets for Settings and the prompt editor."""
    cfg = settings or {}
    saved_preset = cfg.get("system_prompt_preset")
    base = saved_preset if isinstance(saved_preset, str) and saved_preset in _PRESETS else DEFAULT_PRESET
    text, effective = resolve(cfg, default_path=default_path)
    return {
        "preset": effective,
        "base_preset": base if effective == "custom" else effective,
        "label": label(effective),
        "customized": effective == "custom",
        "text": text,
        "custom": text if effective == "custom" else None,
        "presets": list_presets(default_path=default_path),
    }


def strip_session_notes(text: str, *, display_note: str, interactive_note: str) -> str:
    """Remove trailing interface notes appended by session.create() to recover the base prompt."""
    out = text
    if interactive_note and out.endswith(interactive_note):
        out = out[:-len(interactive_note)]
    if display_note and out.endswith(display_note):
        out = out[:-len(display_note)]
    return out
