#!/usr/bin/env python3
"""
promptring — hook context enricher.

The Copilot CLI pipes a JSON payload to a command hook's STDIN, e.g. for
`agentStop`:  {"cwd","sessionId","transcriptPath","stopReason",...}

This reads that payload and prints two lines to STDOUT:

    <folder>     # the working-folder name  (basename of cwd)
    <summary>    # the agent's last message, one line, truncated

`copilot-notify` uses <folder> only as a fallback label when the real
terminal tab title can't be resolved. Either line may be empty. Always
exits 0 and never raises — notifications must never fail the calling turn.
"""
import sys, os, json, glob, re

MAX = 140  # max summary length
MIN_MEANINGFUL = 12  # shorter cleaned lines are treated as lead-ins/labels
TERMINAL_TOOLS = {"task_complete"}


def _clean_md(line):
    """Strip common markdown so a line reads as plain prose."""
    s = line.strip()
    s = re.sub(r"^>\s?", "", s)                   # blockquote
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)  # [text](url) -> text
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = re.sub(r"(?<![\w*_])[*_](?=\S)", "", s)   # stray emphasis markers
    s = re.sub(r"^#{1,6}\s+", "", s)              # ATX headings
    s = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", s)  # list markers / "1." "1)"
    s = re.sub(r"\s+", " ", s).strip()
    return s


def summarize(text):
    """Pick the first substantive sentence, skipping headings/lead-ins.

    A leading line such as "Two things:" or a markdown heading is a poor
    summary, so we skip lines that end with ':' or are very short when a
    more substantial line follows.
    """
    text = (text or "").strip()
    if not text:
        return ""
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)  # drop code fences
    lines = [c for c in (_clean_md(l) for l in text.splitlines()) if c]
    if not lines:
        return ""
    chosen = ""
    for i, line in enumerate(lines):
        is_leadin = line.endswith(":") or len(line) < MIN_MEANINGFUL
        if is_leadin and i + 1 < len(lines):
            continue
        chosen = line
        break
    if not chosen:
        chosen = lines[0]
    if len(chosen) > MAX:
        chosen = chosen[: MAX - 1].rstrip() + "…"
    return chosen


def last_assistant_state(transcript_path, session_id):
    """Return ``(content, has_pending_work)`` for the main assistant.

    An assistant message that requests tools commonly has empty content.  It
    must still replace the previous message: otherwise callers can mistake an
    older completion-looking response for the end of the current turn.

    Background agents are interleaved into the main transcript and carry an
    ``agentId``. Copilot may emit a main-agent ``agentStop`` after reporting
    one agent's result while another agent is still running. Track those agent
    lifecycles separately and treat any agent without its own ``agentStop`` as
    pending work.
    """
    paths = []
    if transcript_path:
        paths.append(transcript_path)
    if session_id:
        home = os.path.expanduser("~")
        paths.append(os.path.join(
            home, ".copilot", "session-state", session_id, "events.jsonl"))
    for p in paths:
        try:
            if not p or not os.path.isfile(p):
                continue
            last = None
            active_agents = set()
            with open(p, encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    event_type = obj.get("type")
                    data = obj.get("data") or {}
                    agent_id = data.get("agentId")
                    if isinstance(agent_id, str) and agent_id.startswith("call_"):
                        active_agents.add(agent_id)
                    if (event_type == "hook.start"
                            and data.get("hookType") == "agentStop"):
                        hook_input = data.get("input") or {}
                        stopped_id = (
                            hook_input.get("session_id")
                            or hook_input.get("sessionId") or "")
                        if stopped_id.startswith("call_"):
                            active_agents.discard(stopped_id)
                    if event_type == "assistant.message" and not agent_id:
                        content = data.get("content")
                        requests = data.get("toolRequests")
                        if requests is None:
                            requests = data.get("tool_requests")
                        has_continuing_tools = bool(
                            requests and not all(
                                isinstance(request, dict)
                                and request.get("name") in TERMINAL_TOOLS
                                for request in requests))
                        last = (content if isinstance(content, str) else "",
                                has_continuing_tools)
            if last is not None:
                return last[0], last[1] or bool(active_agents)
        except Exception:
            continue
    return "", False


def last_assistant_message(transcript_path, session_id):
    """Return the content of the final assistant.message in the transcript."""
    return last_assistant_state(transcript_path, session_id)[0]


def main():
    raw = sys.stdin.read() if not sys.stdin.isatty() else ""
    payload = {}
    if raw.strip():
        try:
            payload = json.loads(raw)
        except Exception:
            payload = {}

    cwd = payload.get("cwd") or ""
    session_id = payload.get("session_id") or payload.get("sessionId") or ""
    transcript = payload.get("transcript_path") or payload.get("transcriptPath") or ""

    tab = os.path.basename(cwd.rstrip("/")) if cwd else ""
    summary = summarize(last_assistant_message(transcript, session_id))

    print(tab)
    print(summary)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # never fail the hook
        print("")
        print("")
