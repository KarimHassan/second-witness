"""Ask a model for tests under each condition and save what comes back.

doc-only is asked once per function: the prompt does not depend on which fault
is present, because the body is never shown.
The other conditions are asked once per fault: the prompt shows that
fault's body, which is the situation the experiment is about -- a model writing tests for code that
is already wrong.
"""

import argparse
import os
import re
import subprocess
import tempfile
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor

from .extract import pieces
from .faults import FAULTS, USAGE
from .prompts import PROMPTS
from .shadow import apply_fault

FENCE = re.compile(r"^\s*```(?:python)?\s*\n(.*?)\n\s*```\s*$", re.S)


def strip_fence(text):
    m = FENCE.match(text.strip())
    body = m.group(1) if m else text
    # drop any leading prose before the first import/def
    lines = body.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^(import |from |def |#|\"\"\"|import)", line):
            return "\n".join(lines[i:]).strip() + "\n"
    return body.strip() + "\n"


def call_codex(prompt, model, effort, cwd, timeout):
    cmd = ["codex", "exec", "--model", model, "-c",
           f"model_reasoning_effort={effort}", "--sandbox", "read-only",
           "--skip-git-repo-check", "-"]
    p = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                       timeout=timeout, cwd=cwd)
    return p.stdout, p.stderr


def call_opencode(prompt, model, effort, cwd, timeout):
    cmd = ["opencode", "run", "--model", model, "--format", "default", prompt]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       cwd=cwd)
    return p.stdout, p.stderr


def call_claude(prompt, model, effort, cwd, timeout):
    # no tools, no user settings, no session history: the prompt is all it gets
    cmd = ["claude", "-p", "--model", model, "--tools", "",
           "--setting-sources", "", "--strict-mcp-config",
           "--no-session-persistence"]
    p = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                       timeout=timeout, cwd=cwd)
    return p.stdout, p.stderr


BACKENDS = {"codex": call_codex, "opencode": call_opencode,
            "claude": call_claude}


def generate(job, a):
    cond, f = job
    scope = f.fid if cond != "doc-only" else f"{f.module or f.package}.{f.target}"
    name = f"{a.label}__{cond}__{scope}"
    path = os.path.join(a.out, f"test_{name.replace('.', '_').replace('-', '_')}.py")
    if os.path.exists(path):
        return f"skip (exists) {os.path.basename(path)}"
    src = None
    if cond != "doc-only":
        with open(os.path.join(a.site_packages, f.relpath)) as fh:
            src = apply_fault(fh.read(), f)
    sig, doc, body, _ = pieces(f.import_path, f.target, src)
    usage = USAGE.get(f.package, "")
    prompt = PROMPTS[cond].format(
        package=f.package, module=f.import_path, signature=sig, doc=doc,
        body=textwrap.indent(body, "    "), usage=usage + "\n" if usage else "")

    t0 = time.time()
    try:
        # an empty directory: neither the fault list nor the package's own
        # source may be within the model's reach by accident
        with tempfile.TemporaryDirectory(prefix="sw-empty-") as empty:
            out, err = BACKENDS[a.backend](prompt, a.model, a.effort, empty, a.timeout)
    except subprocess.TimeoutExpired:
        return f"TIMEOUT {name}"
    with open(os.path.join(a.out, "logs", name + ".log"), "w") as fh:
        fh.write(prompt + "\n=====STDOUT=====\n" + out + "\n=====STDERR=====\n" + err)
    code = strip_fence(out)
    if "def test" not in code:
        return f"NO TESTS {name} {(err or out)[-200:]!r}"
    with open(path, "w") as fh:
        fh.write(f"# generated: {a.label} / {cond} / {scope}\n" + code)
    return f"{time.time()-t0:5.0f}s {os.path.basename(path)} ({code.count('def test')} tests)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=BACKENDS, default="codex")
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--label", required=True, help="short name for this model")
    ap.add_argument("--out", default="gen")
    ap.add_argument("--site-packages", required=True)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--conditions",
                    default="doc-only,code-visible,informed,undocumented")
    ap.add_argument("--only", default="", help="limit to these fault ids")
    a = ap.parse_args()

    faults = [f for f in FAULTS if not a.only or f.fid in a.only.split(",")]
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    jobs, seen = [], set()
    for f in faults:
        if (f.import_path, f.target) not in seen:
            seen.add((f.import_path, f.target))
            jobs.append(("doc-only", f))
        jobs += [(c, f) for c in ("code-visible", "informed", "undocumented")]
    jobs = [j for j in jobs if j[0] in a.conditions.split(",")]
    with ThreadPoolExecutor(a.jobs) as pool:
        for line in pool.map(lambda j: generate(j, a), jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
