"""Ask one of the two judges, or Claude, for JSON."""
import json
import re
import subprocess
import tempfile


def last_json(text, opening):
    """The last JSON value in the text that starts with `opening`."""
    best = None
    decoder = json.JSONDecoder()
    end = -1
    for m in re.finditer(re.escape(opening), text):
        if m.start() < end:
            continue
        try:
            best, size = decoder.raw_decode(text[m.start():])
            end = m.start() + size
        except ValueError:
            pass
    return best


def judge(who, text, good):
    """The answer of `who` for which good(answer) is true, or None after three tries."""
    command = {"astra": ["codex", "exec", "--model", "gpt-6.3-astra", "-c", "model_reasoning_effort=medium",
                         "--sandbox", "read-only", "--skip-git-repo-check", "-"],
               "glm": ["opencode", "run", "--model", "zai-coding-plan/glm-5.4", text]}[who]
    for _ in range(3):
        with tempfile.TemporaryDirectory() as empty:
            try:
                p = subprocess.run(command, input=text if who == "astra" else "", capture_output=True, text=True,
                                   cwd=empty, timeout=2400)
            except subprocess.TimeoutExpired:
                continue
        said = last_json(p.stdout, "{")
        try:
            if said and good(said):
                return said
        except (KeyError, TypeError, AttributeError):
            pass
    return None
