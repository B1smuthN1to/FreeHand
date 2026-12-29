"""Live system prompt customization and compact built-in presets across session, server, CLI, TUI, and web UI."""
from __future__ import annotations

import json
import sys

import pytest

from fakes import FakeResponses, call, say
from freehand import cli, control, prompts, server, session, ui
from repl_driver import wait_until
import test_server as api
import test_web_e2e as e2e
import test_workbench as wb

client = api.client
wb_client = wb.client
chrome_page = e2e.chrome_page


# ---- 1. Built-in presets compactness & structural invariants ------------------------------------------------------ #
def test_builtin_presets_are_compact_and_preserve_runtime_placeholders(tmp_path):
    base = session.PROMPT.read_text(encoding="utf-8")
    listed = {p["id"]: p for p in prompts.list_presets()}
    assert tuple(listed) == ("coding", "creative", "research")
    assert listed["coding"]["text"] == base

    for pid in ("creative", "research"):
        text = listed[pid]["text"]
        assert len(text.encode("utf-8")) <= len(base.encode("utf-8"))
        assert len(text.split()) <= len(base.split())
        assert text.endswith("\n") and "\r" not in text
        assert "Tool: bash." in text
        assert "{transcript_path}" in text
        assert "{image_part}" in text
        assert "coding" not in text.lower()

        d = session.create(tmp_path, interactive=True, prompt_preset=pid)
        ctl = control.Controller(d, tmp_path, user_input=True)
        assert str(d / "transcript.json") in ctl.agent.prompt
        assert "{transcript_path}" not in ctl.agent.prompt
        assert "{image_part}" not in ctl.agent.prompt
        assert "Tools: bash, request_user_input." in ctl.agent.prompt

    assert "creative writing collaborator" in listed["creative"]["text"].lower()
    assert "general research collaborator" in listed["research"]["text"].lower()


# ---- 2. Resolution, validation, persistence, fork, branch & subagent inheritance ---------------------------------- #
def test_prompt_settings_resolution_validation_and_persistence(tmp_path):
    assert prompts.resolve({}) == (session.PROMPT.read_text(encoding="utf-8"), "coding")

    saved = session.save_prompt_settings(preset="creative")
    assert saved["preset"] == "creative" and saved["custom"] is None
    assert session.read_settings() == {"system_prompt_preset": "creative"}
    d = session.create(tmp_path, interactive=True)
    assert (d / "prompt.md").read_text(encoding="utf-8") == prompts.CREATIVE_PROMPT + session.INTERACTIVE_NOTE
    assert session.info(d)["prompt_preset"] == "creative"

    # Custom text normalizes CRLF, strips \r, and records base_preset.
    saved = session.save_prompt_settings(preset="research", custom="Custom research guide.\r\n\r\nTool: bash.")
    assert saved["preset"] == "custom" and saved["base_preset"] == "research"
    assert saved["text"] == "Custom research guide.\n\nTool: bash.\n"
    d2 = session.create(tmp_path, interactive=False, web=False)
    assert b"\r" not in (d2 / "prompt.md").read_bytes()
    assert (d2 / "prompt.md").read_text(encoding="utf-8") == "Custom research guide.\n\nTool: bash.\n"
    assert session.info(d2)["prompt_preset"] == "custom"

    # Saving custom text identical to a built-in preset collapses back to the preset cleanly.
    collapsed = session.save_prompt_settings(preset="research", custom=prompts.RESEARCH_PROMPT.rstrip("\n"))
    assert collapsed["preset"] == "research" and collapsed["custom"] is None
    assert "system_prompt" not in session.read_settings()
    assert session.read_settings()["system_prompt_preset"] == "research"

    # Reset restores default coding and cleans config.json.
    reset = session.save_prompt_settings(reset=True)
    assert reset["preset"] == "coding" and reset["custom"] is None
    assert session.read_settings() == {}

    # Validation rejects invalid presets, empty text, and oversized text without leaving artifacts.
    before_sessions = set(session.sessions_dir().iterdir()) if session.sessions_dir().exists() else set()
    for bad in ("", "   \n\t ", 123, "x" * (prompts.PROMPT_MAX_BYTES + 1)):
        with pytest.raises(ValueError):
            session.save_prompt_settings(custom=bad)
    with pytest.raises(ValueError):
        session.save_prompt_settings(preset="unknown")
    with pytest.raises(ValueError):
        session.create(tmp_path, interactive=True, prompt_preset="unknown")
    with pytest.raises(ValueError):
        session.create(tmp_path, interactive=True, system_prompt="   ")
    after_sessions = set(session.sessions_dir().iterdir()) if session.sessions_dir().exists() else set()
    assert after_sessions == before_sessions


def test_fork_branch_subagent_and_auto_title_prompt_boundaries(client, tmp_path):
    def respond(body):
        instr = body.get("instructions") or ""
        if instr == session.TITLE_PROMPT:
            return [say("Novel outline")]
        text = ""
        for item in reversed(body.get("input") or []):
            if item.get("role") == "user":
                content = item.get("content") or ""
                if isinstance(content, list):
                    text = "".join(p.get("text", "") for p in content if isinstance(p, dict))
                else:
                    text = str(content)
                break
        if "SUB_TASK" in text:
            return [say("Subagent drafted chapter one.")]
        if not any(i.get("type") == "function_call_output" for i in body.get("input") or []):
            return [call("spawn_subagent", 1, task="SUB_TASK", title="Draft helper", wait=True)]
        return [say("Done with outline.")]

    srv = FakeResponses([respond] * 6)
    try:
        session.save_setting("api_base", srv.url)
        session.save_setting("auth", "none")
        session.save_setting("model", "gpt-5")
        session.save_setting("session_titles", "off")
        session.set_trust(tmp_path, True)

        # Create a creative-writing session while default remains coding.
        status, made = client.request("/api/sessions", {"prompt_preset": "creative"})
        assert status == 200
        sid = made["id"]
        c = client.hub.controller(sid)
        seen = []
        client.events(sid, seen)
        status, sent = client.request(f"/api/sessions/{sid}/message", {"text": "Outline chapter 1"})
        assert (status, sent) == (200, {"result": "started"})
        wait_until(lambda: any(e["type"] == "idle" for e in seen), what="creative session turn")

        # Parent and spawned subagent both received the creative writing prompt, not coding.
        parent_req = srv.requests[0]
        child_req = srv.requests[1]
        assert "creative writing collaborator" in parent_req["instructions"].lower()
        assert "creative writing collaborator" in child_req["instructions"].lower()
        assert "coding agent" not in child_req["instructions"].lower()

        # Auto-title stays isolated on TITLE_PROMPT even when default prompt is customized.
        session.save_prompt_settings(custom="My custom prompt.\n\nTool: bash.")
        assert session.auto_title(c.dir) == "Novel outline"
        assert srv.requests[-1]["instructions"] == session.TITLE_PROMPT

        # Fork and web branch preserve prompt.md and prompt_preset even after global default changed.
        forked = session.fork(c.dir)
        assert (forked / "prompt.md").read_text(encoding="utf-8") == (c.dir / "prompt.md").read_text(encoding="utf-8")
        assert session.info(forked)["prompt_preset"] == "creative"

        branched = c.branch(0)
        assert (branched / "prompt.md").read_text(encoding="utf-8") == (c.dir / "prompt.md").read_text(encoding="utf-8")
        assert session.info(branched)["prompt_preset"] == "creative"
    finally:
        srv.close()


# ---- 3. Server API tests ------------------------------------------------------------------------------------------ #
def test_server_prompt_api_live_customization_and_session_creation(client, tmp_path):
    session.set_trust(tmp_path, True)
    status, data = client.request("/api/prompt")
    assert status == 200 and data["preset"] == "coding"
    assert [p["id"] for p in data["presets"]] == ["coding", "creative", "research"]

    status, state = client.request("/api/state")
    assert status == 200 and state["prompt"] == {
        "preset": "coding", "base_preset": "coding", "label": "Coding", "customized": False,
    }

    # Existing session keeps coding prompt even after default changes live.
    _, first = client.request("/api/sessions", {})
    first_id = first["id"]
    first_prompt = (session.sessions_dir() / first_id / "prompt.md").read_text(encoding="utf-8")

    # Switch default to research via API.
    status, updated = client.request("/api/prompt", {"preset": "research"})
    assert status == 200 and updated["preset"] == "research" and updated["label"] == "General research"
    assert client.request("/api/state")[1]["prompt"]["preset"] == "research"
    assert client.request("/api/settings")[1]["prompt"]["preset"] == "research"

    _, second = client.request("/api/sessions", {})
    second_id = second["id"]
    assert (session.sessions_dir() / second_id / "prompt.md").read_text(encoding="utf-8") == (
        prompts.RESEARCH_PROMPT + session.DISPLAY_NOTE + session.INTERACTIVE_NOTE
    )
    assert client.request(f"/api/sessions/{second_id}")[1]["state"]["prompt_preset"] == "research"
    ctx = client.request(f"/api/sessions/{second_id}/context")[1]
    assert ctx["prompt_preset"] == "research" and ctx["prompt_label"] == "General research"
    assert ctx["prompt"] == prompts.RESEARCH_PROMPT

    # One-off per-session custom prompt does not overwrite saved default ("research").
    custom_text = "You are a Socratic philosophy tutor.\n\nTool: bash."
    status, third = client.request("/api/sessions", {"system_prompt": custom_text})
    assert status == 200
    third_id = third["id"]
    assert (session.sessions_dir() / third_id / "prompt.md").read_text(encoding="utf-8") == (
        custom_text + "\n" + session.DISPLAY_NOTE + session.INTERACTIVE_NOTE
    )
    assert client.request(f"/api/sessions/{third_id}")[1]["state"]["prompt_label"] == "Custom"
    assert client.request("/api/prompt")[1]["preset"] == "research"

    # First session is still unchanged.
    assert (session.sessions_dir() / first_id / "prompt.md").read_text(encoding="utf-8") == first_prompt

    # Save custom default, then reset.
    status, saved_custom = client.request("/api/prompt", {"preset": "creative", "text": custom_text})
    assert status == 200 and saved_custom["preset"] == "custom" and saved_custom["base_preset"] == "creative"
    status, reset = client.request("/api/prompt", {"reset": True})
    assert status == 200 and reset["preset"] == "coding"

    # Error handling on invalid inputs.
    assert client.request("/api/prompt", {})[0] == 400
    assert client.request("/api/prompt", {"preset": "nope"})[0] == 400
    assert client.request("/api/prompt", {"text": "   "})[0] == 400
    assert client.request("/api/sessions", {"prompt_preset": "nope"})[0] == 400
    assert client.request("/api/sessions", {"system_prompt": ""})[0] == 400


# ---- 4. CLI flags & Terminal /prompt command tests ---------------------------------------------------------------- #
def test_cli_prompt_flags_and_validation(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    srv = FakeResponses([[say("ok 1")], [say("ok 2")], [say("ok 3")], [say("ok 4")]])
    try:
        session.save_setting("api_base", srv.url)
        session.save_setting("auth", "none")
        session.save_setting("model", "gpt-5")
        session.set_trust(tmp_path, True)

        # first_message respects new value options.
        rest, first = cli.first_message(["--prompt-preset", "creative", "Write a poem"], {"web", "login"})
        assert rest == ["--prompt-preset", "creative"] and first == "Write a poem"

        # --prompt-preset research
        assert cli.main(["--prompt-preset", "research", "-p", "Compare sources"]) == 0
        assert "general research collaborator" in srv.requests[0]["instructions"].lower()

        # --system-prompt inline
        assert cli.main(["--system-prompt", "You are a haiku poet.", "-p", "Autumn"]) == 0
        assert srv.requests[1]["instructions"].startswith("You are a haiku poet.")

        # --system-prompt-file
        pfile = tmp_path / "my-prompt.md"
        pfile.write_text("You are an archivist.\n\nTool: bash.\n", encoding="utf-8")
        assert cli.main(["--system-prompt-file", str(pfile), "-p", "Catalog notes"]) == 0
        assert srv.requests[2]["instructions"].startswith("You are an archivist.")

        # Resuming warns and keeps original session prompt.
        capsys.readouterr()
        assert cli.main(["-c", "--prompt-preset", "creative", "-p", "Continue"]) == 0
        err = capsys.readouterr().err
        assert "Ignored for a resumed session: --prompt-preset" in err
        assert srv.requests[3]["instructions"].startswith("You are an archivist.")

        # Error cases.
        assert cli.main(["--system-prompt", "A", "--system-prompt-file", str(pfile), "-p", "hi"]) == 2
        assert cli.main(["--system-prompt", "   ", "-p", "hi"]) == 2
        assert cli.main(["--system-prompt-file", str(tmp_path / "missing.md"), "-p", "hi"]) == 2
    finally:
        srv.close()


def test_terminal_prompt_command_updates_fresh_session_and_preserves_active_session(tmp_path, monkeypatch):
    session.set_trust(tmp_path, True)
    d = session.create(tmp_path, interactive=True)
    app = ui.Interactive(d, tmp_path)
    said: list[str] = []
    app.say = lambda text, *a, **kw: said.append(text)

    # Fresh session (0 items): /prompt creative updates both defaults and current unused session live.
    app.command("/prompt creative")
    assert session.read_settings()["system_prompt_preset"] == "creative"
    assert "creative writing collaborator" in app.agent.prompt.lower()
    assert session.info(app.dir)["prompt_preset"] == "creative"
    assert any("for this session and new ones" in s for s in said)

    # /prompt edit via $EDITOR script saves custom prompt live.
    editor_script = tmp_path / "fake_editor.py"
    editor_script.write_text(
        "import sys; from pathlib import Path\n"
        "Path(sys.argv[1]).write_text('Custom editor prompt.\\n\\nTool: bash.\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("EDITOR", f"{sys.executable} {editor_script}")
    monkeypatch.delenv("VISUAL", raising=False)
    app.command("/prompt edit")
    assert session.read_settings()["system_prompt"] == "Custom editor prompt.\n\nTool: bash.\n"
    assert app.agent.prompt.startswith("Custom editor prompt.")

    # Once session has items, /prompt changes defaults for /new without mutating current session.
    app.agent.items.append({"role": "user", "content": "hello"})
    before_prompt = (app.dir / "prompt.md").read_text(encoding="utf-8")
    said.clear()
    app.command("/prompt research")
    assert (app.dir / "prompt.md").read_text(encoding="utf-8") == before_prompt
    assert session.read_settings()["system_prompt_preset"] == "research"
    assert any("This session keeps its current prompt" in s for s in said)

    # /new picks up the new research prompt.
    new_dir = session.create(tmp_path, interactive=True)
    assert "general research collaborator" in (new_dir / "prompt.md").read_text(encoding="utf-8").lower()

    # /prompt reset restores coding without touching unrelated settings like project trust.
    app.command("/prompt reset")
    saved = session.read_settings()
    assert "system_prompt" not in saved and "system_prompt_preset" not in saved
    assert saved.get("projects")


# ---- 5. Real-browser Chromium E2E tests --------------------------------------------------------------------------- #
@pytest.mark.browser
def test_browser_live_prompt_popover_settings_and_context_drawer(wb_client, chrome_page, tmp_path):
    srv = FakeResponses([[say("Chapter one begins.")], [say("Research summary ready.")]])
    try:
        session.save_setting("provider", "openai-responses")
        session.save_setting("api_base", srv.url)
        session.save_setting("auth", "none")
        session.save_setting("model", "gpt-5")
        session.save_setting("session_titles", "off")
        session.set_trust(wb_client.hub.cwd, True)

        page = chrome_page
        page.navigate(server.address(wb_client.httpd, wb_client.hub))
        page.wait_for("Boolean(view.overview?.ready) && !$('prompt').hidden", timeout=15)
        assert page.eval("$('prompt').textContent").strip() == "Coding"

        # 1. Open live composer prompt popover, switch to Creative writing, and live-edit for this session only.
        page.eval("$('prompt').click()")
        page.wait_for("Boolean(document.querySelector('.pop.prompt-pop [data-preset=\"creative\"]'))", timeout=10)
        page.eval("document.querySelector('.prompt-pop [data-preset=\"creative\"]').click()")
        page.wait_for("document.querySelector('.prompt-pop-editor').value.includes('creative writing collaborator')")
        assert "Creative writing" in page.eval("$('prompt').textContent")
        assert "this chat" in page.eval("$('prompt').textContent")

        custom_one_off = "You are a gothic novelist collaborating on dark fiction.\n\nTool: bash.\n"
        page.eval(f"""(() => {{
            const ta = document.querySelector('.prompt-pop-editor');
            ta.value = {json.dumps(custom_one_off)};
            ta.dispatchEvent(new Event('input', {{ bubbles: true }}));
        }})()""")
        assert "Custom" in page.eval("$('prompt').textContent")
        assert "this chat" in page.eval("$('prompt').textContent")
        page.eval("document.querySelector('.prompt-pop .prompt-done').click()")
        assert page.eval("!document.querySelector('.pop.prompt-pop')")

        # Saved default is still Coding because we did not click Save as default.
        assert wb_client.request("/api/prompt")[1]["preset"] == "coding"

        # Send a message -> new session uses the one-off custom prompt!
        page.eval("$('input').value = 'Begin chapter one'; send()")
        page.wait_for("Boolean(view.session) && !view.state?.busy && log.textContent.includes('Chapter one begins.')",
                      timeout=20)
        sid1 = page.eval("view.session")
        assert "gothic novelist" in srv.requests[0]["instructions"].lower()
        assert page.eval("$('prompt').hidden") is True

        # Context drawer displays the session's custom system prompt.
        page.eval("void showContext()")
        page.wait_for("view.drawer === 'context' && Boolean(document.querySelector('#drawer-body .ctx-prompt'))",
                      timeout=15)
        assert page.eval("document.querySelector('#drawer-body .ctx-prompt-badge').textContent") == "Custom"
        assert "gothic novelist" in page.eval("document.querySelector('#drawer-body .ctx-prompt-text').textContent")

        # 2. Customize default live in Settings -> System prompt (General research, then custom edit, then preset).
        page.eval("void openSettings('prompt')")
        page.wait_for("Boolean(dialog.querySelector('.prompt-editor'))", timeout=15)
        assert page.eval("[...dialog.querySelectorAll('.prompt-preset')].map(b => b.dataset.preset)") == [
            "coding", "creative", "research",
        ]
        page.eval("dialog.querySelector('.prompt-preset[data-preset=\"research\"]').click()")
        page.wait_for("dialog.querySelector('.prompt-preset[data-preset=\"research\"]').classList.contains('on')",
                      timeout=10)
        assert wb_client.request("/api/prompt")[1]["preset"] == "research"

        # Live edit in Settings textarea and save.
        saved_custom = "You are a policy analyst comparing primary sources.\n\nTool: bash.\n"
        page.eval(f"""(() => {{
            const ta = dialog.querySelector('.prompt-editor');
            ta.value = {json.dumps(saved_custom)};
            ta.dispatchEvent(new Event('input', {{ bubbles: true }}));
        }})()""")
        page.wait_for("dialog.querySelector('.prompt-state').textContent === 'Unsaved changes'")
        page.eval("dialog.querySelector('.prompt-save').click()")
        page.wait_for("dialog.querySelector('.prompt-state').textContent === 'Custom'", timeout=10)
        assert wb_client.request("/api/prompt")[1]["text"] == saved_custom

        # Reset to preset restores General research cleanly.
        page.eval("dialog.querySelector('.prompt-reset-preset').click()")
        page.wait_for("dialog.querySelector('.prompt-state').textContent === 'Preset: General research'", timeout=10)
        assert wb_client.request("/api/prompt")[1]["preset"] == "research"
        page.eval("dialog.querySelector('.settings-close').click()")

        # 3. Start a new conversation -> chip shows General research live, and sending uses it!
        page.eval("clearSession()")
        page.wait_for("!view.session && !$('prompt').hidden && $('prompt').textContent.includes('General research')",
                      timeout=10)
        page.eval("$('input').value = 'Compare findings'; send()")
        page.wait_for(
            "Boolean(view.session) && !view.state?.busy && log.textContent.includes('Research summary ready.')",
            timeout=20,
        )
        assert page.eval("view.session") != sid1
        assert "general research collaborator" in srv.requests[1]["instructions"].lower()
        assert not page.exceptions
    finally:
        srv.close()
