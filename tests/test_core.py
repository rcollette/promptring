#!/usr/bin/env python3
"""Cross-platform unit tests for promptring's OS-agnostic core.

These run on any OS with python3 (no banner is shown — only the shared
logic that composes banners, parses categories, summarises transcripts,
and merges hooks is exercised). Run:  python3 tests/test_core.py
"""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(REPO, "bin")


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(BIN, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pr = _load("promptring", "promptring.py")
enrich = _load("enrich_context", "enrich_context.py")
mh = _load("merge_hooks", "merge-hooks.py")


def _read(path):
    with open(path) as fh:
        return json.load(fh)


class ComposeLayout(unittest.TestCase):
    """The macOS reference banner layout must hold on every OS."""

    def test_title_includes_label(self):
        spec = pr.compose("done", "all green", "my-session", "")
        self.assertEqual(spec["title"], "promptring — my-session")

    def test_title_without_label(self):
        spec = pr.compose("done", "all green", "", "")
        self.assertEqual(spec["title"], "promptring")

    def test_subtitle_is_emoji_plus_status(self):
        spec = pr.compose("done", "x", "s", "")
        self.assertEqual(spec["subtitle"], "✅ Task complete")

    def test_body_prefers_explicit_message_over_summary(self):
        spec = pr.compose("done", "explicit", "s", "from-transcript")
        self.assertEqual(spec["body"], "explicit")

    def test_body_falls_back_to_summary(self):
        spec = pr.compose("done", "", "s", "from-transcript")
        self.assertEqual(spec["body"], "from-transcript")

    def test_spec_carries_icon_and_sound(self):
        spec = pr.compose("done", "x", "s", "")
        self.assertTrue(spec["icon"].endswith("icon.png"))
        self.assertEqual(spec["sound_name"], "tring")


class Categories(unittest.TestCase):
    def test_known_categories(self):
        for key, status in [
            ("done", "Task complete"),
            ("input", "Needs your input"),
            ("ready", "Ready to continue"),
            ("blocked", "Blocked — needs you"),
            ("info", "Update"),
        ]:
            emoji, st, sound = pr.parse_category(key)
            self.assertEqual(st, status, key)
            self.assertTrue(emoji, key)
            self.assertEqual(sound, "tring", key)

    def test_unknown_category_degrades_gracefully(self):
        emoji, status, sound = pr.parse_category("totally-unknown")
        self.assertEqual(status, "totally-unknown")
        self.assertEqual(sound, "tring")
        self.assertTrue(emoji)


class Sound(unittest.TestCase):
    def test_bundled_tring_resolves(self):
        self.assertTrue(os.path.isfile(pr.resolve_sound("tring")))

    def test_dash_is_silent(self):
        self.assertEqual(pr.resolve_sound("-"), "")
        self.assertEqual(pr.resolve_sound(""), "")

    def test_sound_toggle_env(self):
        os.environ["COPILOT_NOTIFY_SOUND"] = "0"
        self.assertFalse(pr.sound_enabled())
        os.environ["COPILOT_NOTIFY_SOUND"] = "1"
        self.assertTrue(pr.sound_enabled())
        del os.environ["COPILOT_NOTIFY_SOUND"]


class DetachedSpawn(unittest.TestCase):
    def test_posix_child_starts_in_a_new_session(self):
        with mock.patch.object(pr.subprocess, "Popen") as popen:
            with mock.patch.object(pr, "IS_WINDOWS", False):
                self.assertTrue(pr._spawn(["notifier"]))
        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        self.assertIs(popen.call_args.kwargs["stdin"], pr.subprocess.DEVNULL)

    def test_windows_child_uses_detached_creation_flags(self):
        with mock.patch.object(pr.subprocess, "Popen") as popen:
            with mock.patch.object(pr, "IS_WINDOWS", True):
                self.assertTrue(pr._spawn(["notifier"]))
        self.assertIn("creationflags", popen.call_args.kwargs)
        self.assertNotIn("start_new_session", popen.call_args.kwargs)

    def test_macos_delivery_reports_spawn_failure(self):
        saved = pr.HOME_DIR, pr._spawn
        try:
            with tempfile.TemporaryDirectory() as home:
                app_bin = os.path.join(
                    home, "platform", "macos", "Promptring.app",
                    "Contents", "MacOS", "promptring")
                os.makedirs(os.path.dirname(app_bin))
                open(app_bin, "w").close()
                pr.HOME_DIR = home
                pr._spawn = lambda cmd: False
                spec = pr.compose("done", "complete", "session", "")
                spec["sound_file"] = ""
                self.assertFalse(pr.deliver_macos(spec))
        finally:
            pr.HOME_DIR, pr._spawn = saved


class Enrich(unittest.TestCase):
    def test_summarize_strips_markdown(self):
        out = enrich.summarize("## Done\n- **fixed** the `bug`")
        self.assertNotIn("**", out)
        self.assertNotIn("`", out)
        self.assertNotIn("#", out)
        self.assertTrue(out)

    def test_summarize_handles_empty(self):
        self.assertEqual(enrich.summarize(""), "")
        self.assertEqual(enrich.summarize(None) if False else enrich.summarize(""), "")

    def test_summarize_is_one_line(self):
        out = enrich.summarize("line one\nline two\nline three")
        self.assertNotIn("\n", out)

    def _transcript(self, events):
        fd, path = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with open(path, "w") as fh:
            for event in events:
                fh.write(json.dumps(event) + "\n")
        self.addCleanup(os.remove, path)
        return path

    def test_latest_empty_tool_request_replaces_older_text(self):
        path = self._transcript([
            {"type": "assistant.message",
             "data": {"content": "Everything is complete.", "toolRequests": []}},
            {"type": "assistant.message",
             "data": {"content": "", "toolRequests": [
                 {"name": "task", "arguments": {"prompt": "Continue work"}}
             ]}},
        ])
        self.assertEqual(enrich.last_assistant_state(path, ""),
                         ("", True))
        self.assertEqual(enrich.last_assistant_message(path, ""), "")

    def test_final_text_has_no_pending_tools(self):
        path = self._transcript([
            {"type": "assistant.message",
             "data": {"content": "Inspecting.", "toolRequests": [{"name": "bash"}]}},
            {"type": "assistant.message",
             "data": {"content": "All tests pass.", "toolRequests": []}},
        ])
        self.assertEqual(enrich.last_assistant_state(path, ""),
                         ("All tests pass.", False))

    def test_active_background_agent_keeps_main_session_pending(self):
        path = self._transcript([
            {"type": "assistant.message",
             "data": {"content": "",
                      "toolRequests": [{"name": "task"}]}},
            {"type": "assistant.message",
             "data": {"agentId": "call_t074",
                      "content": "Continuing T074.",
                      "toolRequests": [{"name": "edit"}]}},
            {"type": "assistant.message",
             "data": {"content": "T073 is complete. T074 remains in progress.",
                      "toolRequests": []}},
        ])
        self.assertEqual(
            enrich.last_assistant_state(path, ""),
            ("T073 is complete. T074 remains in progress.", True))

    def test_stopped_background_agents_do_not_block_main_completion(self):
        path = self._transcript([
            {"type": "assistant.message",
             "data": {"agentId": "call_t073",
                      "content": "T073 complete.", "toolRequests": []}},
            {"type": "hook.start",
             "data": {"hookType": "agentStop",
                      "input": {"sessionId": "call_t073"}}},
            {"type": "assistant.message",
             "data": {"content": "All work is complete.", "toolRequests": []}},
        ])
        self.assertEqual(
            enrich.last_assistant_state(path, ""),
            ("All work is complete.", False))

    def test_subagent_messages_do_not_replace_main_message(self):
        path = self._transcript([
            {"type": "assistant.message",
             "data": {"content": "Main task complete.", "toolRequests": []}},
            {"type": "assistant.message",
             "data": {"agentId": "call_worker",
                      "content": "Worker detail.", "toolRequests": []}},
            {"type": "hook.start",
             "data": {"hookType": "agentStop",
                      "input": {"sessionId": "call_worker"}}},
        ])
        self.assertEqual(
            enrich.last_assistant_state(path, ""),
            ("Main task complete.", False))

    def test_task_complete_is_a_terminal_tool_request(self):
        path = self._transcript([
            {"type": "assistant.message",
             "data": {"content": "", "toolRequests": [
                 {"name": "task_complete",
                  "arguments": {"summary": "All work is complete."}}
             ]}},
        ])
        self.assertEqual(enrich.last_assistant_state(path, ""),
                         ("", False))

    def test_snake_case_tool_requests_are_supported(self):
        path = self._transcript([
            {"type": "assistant.message",
             "data": {"content": None, "tool_requests": [{"name": "bash"}]}},
        ])
        self.assertEqual(enrich.last_assistant_state(path, ""),
                         ("", True))

    def test_malformed_tool_request_is_treated_as_continuing(self):
        path = self._transcript([
            {"type": "assistant.message",
             "data": {"content": "", "toolRequests": ["unknown"]}},
        ])
        self.assertEqual(enrich.last_assistant_state(path, ""),
                         ("", True))

    def test_missing_transcript_returns_empty_final_state(self):
        self.assertEqual(
            enrich.last_assistant_state("/nonexistent/promptring.jsonl", ""),
            ("", False))

    def test_unreadable_transcript_falls_back_safely(self):
        path = self._transcript([])
        with mock.patch("builtins.open", side_effect=OSError("unreadable")):
            self.assertEqual(enrich.last_assistant_state(path, ""),
                             ("", False))


class OrchestratorEnrichment(unittest.TestCase):
    def test_enrich_returns_summary_and_pending_state(self):
        saved = pr.enrich_context.last_assistant_state
        try:
            pr.enrich_context.last_assistant_state = (
                lambda transcript, session: ("Running a tool.", True))
            self.assertEqual(
                pr.enrich({
                    "cwd": "/tmp/example",
                    "sessionId": "session",
                    "transcriptPath": "/tmp/events.jsonl",
                }),
                ("example", "Running a tool.", "Running a tool.", True))
        finally:
            pr.enrich_context.last_assistant_state = saved

    def test_enrich_degrades_safely_when_transcript_read_fails(self):
        saved = pr.enrich_context.last_assistant_state
        try:
            def fail(transcript, session):
                raise OSError("unreadable")

            pr.enrich_context.last_assistant_state = fail
            self.assertEqual(
                pr.enrich({"cwd": "/tmp/example"}),
                ("example", "", "", False))
        finally:
            pr.enrich_context.last_assistant_state = saved


class IntermediateTurnSuppression(unittest.TestCase):
    def test_subagent_stop_is_suppressed(self):
        saved = pr.read_payload, pr.enrich, pr.deliver
        seen = []
        try:
            pr.read_payload = lambda: {
                "sessionId": "call_x5XYDOyGj4050XLWoPcp1Sp1",
                "transcriptPath": "",
            }
            pr.enrich = lambda payload: self.fail(
                "subagent payload should be rejected before enrichment")
            pr.deliver = lambda spec: seen.append(spec) or True
            self.assertEqual(pr.main(["promptring.py", "done"]), 0)
            self.assertEqual(seen, [])
        finally:
            pr.read_payload, pr.enrich, pr.deliver = saved

    def test_snake_case_subagent_payload_is_detected(self):
        self.assertTrue(pr.is_subagent_stop({
            "session_id": "call_subtask",
            "transcript_path": "",
        }))

    def test_main_agent_payload_is_not_a_subagent(self):
        self.assertFalse(pr.is_subagent_stop({
            "sessionId": "c2a4fd0c-e856-42ee-a0e8-0e2968bea42a",
            "transcriptPath": "/tmp/session/events.jsonl",
        }))

    def test_call_id_with_transcript_is_not_suppressed(self):
        self.assertFalse(pr.is_subagent_stop({
            "sessionId": "call_unusual_main",
            "transcriptPath": "/tmp/session/events.jsonl",
        }))

    def test_done_is_suppressed_while_tools_are_pending(self):
        saved = pr.enrich, pr.deliver, pr.session_label
        seen = []
        try:
            pr.enrich = lambda payload: ("repo", "", "", True)
            pr.deliver = lambda spec: seen.append(spec) or True
            pr.session_label = lambda folder: folder
            self.assertEqual(pr.main(["promptring.py", "done"]), 0)
            self.assertEqual(seen, [])
        finally:
            pr.enrich, pr.deliver, pr.session_label = saved

    def test_done_is_delivered_after_final_response(self):
        saved = pr.enrich, pr.deliver, pr.session_label
        seen = []
        try:
            pr.enrich = lambda payload: ("repo", "All done.", "All done.", False)
            pr.deliver = lambda spec: seen.append(spec) or True
            pr.session_label = lambda folder: folder
            self.assertEqual(pr.main(["promptring.py", "done"]), 0)
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0]["category"], "done")
        finally:
            pr.enrich, pr.deliver, pr.session_label = saved

    def test_explicit_done_message_is_not_suppressed(self):
        saved = pr.enrich, pr.deliver, pr.session_label
        seen = []
        try:
            pr.enrich = lambda payload: ("repo", "", "", True)
            pr.deliver = lambda spec: seen.append(spec) or True
            pr.session_label = lambda folder: folder
            self.assertEqual(
                pr.main(["promptring.py", "done", "Explicit completion"]), 0)
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0]["body"], "Explicit completion")
        finally:
            pr.enrich, pr.deliver, pr.session_label = saved


class MergeHooks(unittest.TestCase):
    def _src(self):
        return os.path.join(REPO, "hooks.json")

    def _write(self, data):
        fd, path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        with open(path, "w") as fh:
            json.dump(data, fh)
        return path

    def test_add_into_empty(self):
        target = self._write({"version": 1, "hooks": {}})
        try:
            mh.do_add(target, self._src())
            d = _read(target)
            self.assertIn("agentStop", d["hooks"])
            entry = d["hooks"]["agentStop"][0]
            self.assertTrue(mh._is_ours(entry))
        finally:
            os.remove(target)

    def test_add_is_idempotent(self):
        target = self._write({"version": 1, "hooks": {}})
        try:
            mh.do_add(target, self._src())
            n1 = len(_read(target)["hooks"]["agentStop"])
            mh.do_add(target, self._src())
            n2 = len(_read(target)["hooks"]["agentStop"])
            self.assertEqual(n1, n2)
        finally:
            os.remove(target)

    def test_foreign_hooks_preserved(self):
        target = self._write({
            "version": 1,
            "hooks": {"sessionStart": [{"type": "command", "bash": "user-init.sh"}]},
        })
        try:
            mh.do_add(target, self._src())
            d = _read(target)
            self.assertEqual(d["hooks"]["sessionStart"][0]["bash"], "user-init.sh")
            self.assertIn("agentStop", d["hooks"])
        finally:
            os.remove(target)

    def test_remove_strips_only_ours(self):
        target = self._write({
            "version": 1,
            "hooks": {"agentStop": [{"type": "command", "bash": "user-init.sh"}]},
        })
        try:
            mh.do_add(target, self._src())
            mh.do_remove(target)
            d = _read(target)
            stops = d.get("hooks", {}).get("agentStop", [])
            self.assertEqual(len(stops), 1)
            self.assertEqual(stops[0]["bash"], "user-init.sh")
            self.assertFalse(mh._is_ours(stops[0]))
        finally:
            if os.path.exists(target):
                os.remove(target)

    def test_entry_matches_powershell_key(self):
        entry = {"type": "command",
                 "powershell": 'python "$env:USERPROFILE\\.copilot\\promptring\\bin\\promptring.py" done'}
        self.assertTrue(mh._is_ours(entry))


class InputRequestDetection(unittest.TestCase):
    """agentStop 'done' must re-fire as 'input' when the agent is asking."""

    def test_question_mark_tail_is_input(self):
        self.assertTrue(pr.is_input_request("I built the module.\nWhich database should I use?"))

    def test_offer_to_continue_is_input(self):
        self.assertTrue(pr.is_input_request("Done with phase 1. Want me to start phase 2?"))

    def test_soft_closing_without_qmark_is_not_input(self):
        # polite offers that aren't questions must stay 'done'
        self.assertFalse(pr.is_input_request("Finished the refactor. Let me know how you'd like to proceed."))
        self.assertFalse(pr.is_input_request("Two options here. Your call."))
        self.assertFalse(pr.is_input_request("All tests pass. Let me know if you want any tweaks."))

    def test_plain_completion_is_not_input(self):
        self.assertFalse(pr.is_input_request("All 19 tests passed and the build is green."))
        self.assertFalse(pr.is_input_request("Fixed the bug and pushed the branch."))

    def test_empty_is_not_input(self):
        self.assertFalse(pr.is_input_request(""))
        self.assertFalse(pr.is_input_request(None))

    def test_early_question_does_not_trigger_on_completion(self):
        # a question buried far above a completion tail should not flip it
        msg = ("Should I have used Postgres? I went with SQLite.\n"
               + "\n".join(f"Step {i} done." for i in range(1, 12))
               + "\nEverything is committed and the suite is green.")
        self.assertFalse(pr.is_input_request(msg))

    def test_question_followed_by_statement_is_not_input(self):
        # the closing sentence, not an earlier question, decides intent
        self.assertFalse(pr.is_input_request("Should I deploy? Let me know."))

    def test_toggle_env_disables(self):
        os.environ["PROMPTRING_AUTO_INPUT"] = "0"
        self.assertFalse(pr.autoinput_enabled())
        os.environ["PROMPTRING_AUTO_INPUT"] = "1"
        self.assertTrue(pr.autoinput_enabled())
        del os.environ["PROMPTRING_AUTO_INPUT"]


class DeliveryFallback(unittest.TestCase):
    """_spawn reports failure; WSL falls back to Linux when the bridge is down."""

    def test_spawn_returns_false_on_bad_exec(self):
        # mimics ENOEXEC (broken WSL interop) / a missing binary
        self.assertFalse(pr._spawn(["/nonexistent/promptring-xyz", "a"]))

    def test_spawn_returns_true_when_launched(self):
        self.assertTrue(pr._spawn(["echo", "ok"]))

    def test_wsl_falls_back_to_linux_when_inline_fails(self):
        saved = (pr.IS_MACOS, pr.IS_WINDOWS, pr.IS_LINUX, pr.IS_WSL,
                 pr.deliver_wsl_inline, pr.deliver_linux)
        try:
            pr.IS_MACOS = pr.IS_WINDOWS = pr.IS_LINUX = False
            pr.IS_WSL = True
            pr.deliver_wsl_inline = lambda spec: False  # interop down
            seen = {}
            pr.deliver_linux = lambda spec: seen.setdefault("linux", True)
            self.assertTrue(pr.deliver(pr.compose("done", "x", "lbl", "")))
            self.assertTrue(seen.get("linux", False))
        finally:
            (pr.IS_MACOS, pr.IS_WINDOWS, pr.IS_LINUX, pr.IS_WSL,
             pr.deliver_wsl_inline, pr.deliver_linux) = saved

    def test_wsl_no_fallback_when_inline_succeeds(self):
        saved = (pr.IS_MACOS, pr.IS_WINDOWS, pr.IS_LINUX, pr.IS_WSL,
                 pr.deliver_wsl_inline, pr.deliver_linux)
        try:
            pr.IS_MACOS = pr.IS_WINDOWS = pr.IS_LINUX = False
            pr.IS_WSL = True
            pr.deliver_wsl_inline = lambda spec: True   # inline toast works
            seen = {}
            pr.deliver_linux = lambda spec: seen.setdefault("linux", True)
            self.assertTrue(pr.deliver(pr.compose("done", "x", "lbl", "")))
            self.assertNotIn("linux", seen)
        finally:
            (pr.IS_MACOS, pr.IS_WINDOWS, pr.IS_LINUX, pr.IS_WSL,
             pr.deliver_wsl_inline, pr.deliver_linux) = saved

    def test_linux_uses_linux_backend(self):
        saved = (pr.IS_MACOS, pr.IS_WINDOWS, pr.IS_LINUX, pr.IS_WSL,
                 pr.deliver_linux)
        try:
            pr.IS_MACOS = pr.IS_WINDOWS = pr.IS_WSL = False
            pr.IS_LINUX = True
            pr.deliver_linux = lambda spec: spec["category"] == "done"
            self.assertTrue(pr.deliver(pr.compose("done", "x", "lbl", "")))
        finally:
            (pr.IS_MACOS, pr.IS_WINDOWS, pr.IS_LINUX, pr.IS_WSL,
             pr.deliver_linux) = saved

    def test_unknown_platform_has_no_backend(self):
        saved = pr.IS_MACOS, pr.IS_WINDOWS, pr.IS_LINUX, pr.IS_WSL
        try:
            pr.IS_MACOS = pr.IS_WINDOWS = pr.IS_LINUX = pr.IS_WSL = False
            self.assertFalse(pr.deliver(pr.compose("done", "x", "lbl", "")))
        finally:
            pr.IS_MACOS, pr.IS_WINDOWS, pr.IS_LINUX, pr.IS_WSL = saved


    def test_stage_avoids_basename_collisions(self):
        # two different sources sharing a basename + size must stage distinctly
        d = tempfile.mkdtemp()
        a_dir = os.path.join(d, "a"); b_dir = os.path.join(d, "b")
        os.makedirs(a_dir); os.makedirs(b_dir)
        wsl_dir = os.path.join(d, "stage"); os.makedirs(wsl_dir)
        src_a = os.path.join(a_dir, "icon.png"); open(src_a, "wb").write(b"AAAA")
        src_b = os.path.join(b_dir, "icon.png"); open(src_b, "wb").write(b"BBBB")
        win_a = pr._stage(src_a, r"C:\Temp\promptring", wsl_dir)
        win_b = pr._stage(src_b, r"C:\Temp\promptring", wsl_dir)
        self.assertTrue(win_a and win_b)
        self.assertNotEqual(win_a, win_b)
        self.assertEqual(open(os.path.join(wsl_dir, os.path.basename(win_a.replace("\\", "/"))), "rb").read(), b"AAAA")
        self.assertEqual(open(os.path.join(wsl_dir, os.path.basename(win_b.replace("\\", "/"))), "rb").read(), b"BBBB")

    def test_stage_is_stable_across_runs(self):
        # the hash prefix must be deterministic so re-staging dedupes
        d = tempfile.mkdtemp()
        src = os.path.join(d, "icon.png"); open(src, "wb").write(b"XYZ")
        wsl_dir = os.path.join(d, "stage"); os.makedirs(wsl_dir)
        self.assertEqual(pr._stage(src, r"C:\T", wsl_dir),
                         pr._stage(src, r"C:\T", wsl_dir))


if __name__ == "__main__":
    unittest.main(verbosity=2)
