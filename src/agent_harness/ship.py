"""Ship a finished run: push the branch, open a PR, wait for CI (fixing failures),
review the PR, and merge only when the project's policy allows it."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import gitops, integrity, redact
from .config import Settings
from .engines import WorkerBlocked, run_role
from .pipeline import (
    VERDICT_SCHEMA,
    Run,
    approved,
    blocking,
    format_tests,
    prompt,
    review_with_retry,
    shown_command,
    stage_and_commit,
    tests_command,
)
from .workershell import WorkerShell


class ShipError(RuntimeError):
    pass


def gh(*args: str, cwd: Path, check: bool = True, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    if not shutil.which("gh"):
        raise ShipError("GitHub CLI `gh` is not installed (brew install gh; gh auth login)")
    # ``gh`` starts git in ``cwd`` to read remotes and the branch: in a worktree it gets the pinned environment, never
    # the worktree's own ``.git`` pointer (gitops.git_environment; a tampered worktree raises GitTamperError).
    completed = subprocess.run(["gh", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout,
                               env=gitops.git_environment(cwd))
    if check and completed.returncode != 0:
        raise ShipError(f"gh {' '.join(args)}: {completed.stderr.strip() or completed.stdout.strip()}")
    return completed


def gh_ready(cwd: Path) -> tuple[bool, str]:
    if not shutil.which("gh"):
        return False, "gh not installed (brew install gh; gh auth login)"
    completed = subprocess.run(["gh", "auth", "status"], cwd=cwd, capture_output=True, text=True,
                               env=gitops.git_environment(cwd))
    lines = [line.strip() for line in (completed.stdout + completed.stderr).splitlines() if line.strip()]
    return completed.returncode == 0, " ".join(lines[1:3]) if len(lines) > 1 else "".join(lines)


def guard(settings: Settings, worktree: Path, base: str) -> None:
    problems = gitops.unsafe_changes(settings, worktree, base)
    if problems:
        raise ShipError("refusing to push:\n  " + "\n  ".join(problems))


def push(settings: Settings, worktree: Path, branch: str) -> None:
    gitops.check_quarantine(worktree)
    gitops.check_branch_worktree(gitops._root(settings), branch)
    remote = gitops.configured_remote(settings)
    gitops.git("push", "-q", "-u", remote, gitops.check_ref(branch, "branch"), cwd=worktree)


def _spellings(path: Path) -> str:
    """A pattern for ``path`` as it is and resolved, with or without the ``/private`` macOS has before /tmp and /var."""
    found = {str(each).removeprefix("/private") for each in (path, path.resolve())}
    # "/app" is also the end of "src/app"; a longer path may follow a letter (a newline written as "\\n").
    start = r"(?<![\w.-])" if any(each.count("/") == 1 for each in found) else ""
    return f"{start}(?:/private)?(?:{'|'.join(re.escape(each) for each in sorted(found, key=len, reverse=True))})"


def public_text(settings: Settings, text: str) -> str:
    """``text`` as it may leave this machine: secrets masked, and no path that tells where the work was done."""
    text = redact.Redactor().text(text)
    home = Path.home()
    places = [(_spellings(settings.state_dir / "wt") + r"/[\w.-]+", ""), (_spellings(gitops._root(settings)), "")]
    if home != Path(home.anchor):
        places.append((_spellings(home), "~/"))
    for place, inside in places:
        text = re.sub(rf"{place}(/|(?![\w-]|\.\w))", lambda found, inside=inside: (
            inside if found[1] else inside[:-1] or "."), text, flags=re.IGNORECASE)
    if str(home).count("/") > 1:  # Claude Code names directories after a path: -Users-me-project
        dashed = re.escape(re.sub(r"[^A-Za-z0-9]", "-", str(home)))
        text = re.sub(rf"{dashed}(?![A-Za-z0-9])", "~", text, flags=re.IGNORECASE)
    return text


def pr_body(meta: dict[str, Any]) -> str:
    """The text of the pull request of a run or a goal, from its metadata: ``report.md`` names accounts and logs."""
    def review(reviewed: dict[str, Any] | None, indent: str = "") -> list[str]:
        if not reviewed:
            return []
        return [f"{indent}- review: {reviewed['verdict']}"] + [
            f"{indent}  - {issue.get('file') or 'general'}: {issue.get('problem')}" for issue in reviewed["notes"]]

    lines = [(meta.get("task") or meta["branch"]).strip(), "",
             f"- {format_tests(meta.get('tests_status') or 'unknown', meta.get('tests_summary') or '')}"]
    lines += review(meta.get("reviewed"))
    for node in meta.get("nodes") or []:
        result = (f"{node['claims']['accepted']} facts found" if node.get("claims")
                  else format_tests(node["tests"] or "unknown"))
        lines += [f"- {node['id']} ({node['kind']}): {node['status']}, {result}"]
        lines += review(node.get("reviewed"), "  ")
    if changed := meta.get("changed_tests"):
        lines += ["", "Changed tests:", ""] + [
            f"- {integrity.describe(item)}. Reviewer: {item['reason'] or '**not accepted**'}" for item in changed[:30]]
        lines += [f"- and {len(changed) - 30} more, in the record of the run"] * (len(changed) > 30)
    if (status := meta.get("status")) not in (None, "ready"):
        # Not a run's own reason: that is the text of an error, which names accounts, models and costs.
        why = meta["reason"] if meta.get("kind") == "goal" else f"the run ended with status {status}"
        lines += ["", f"**Not finished:** {why}"]
        lines += [f"- open: {issue.get('file') or 'general'}: {issue.get('problem')}"
                  for issue in (meta.get("outcome") or {}).get("open_issues") or []]
    return "\n".join([*lines, "", f"Prepared with agent-harness, run {meta['id']}"]) + "\n"


def open_pr(settings: Settings, worktree: Path, branch: str, title: str, body: str, body_file: Path) -> str:
    """The URL of the open PR of ``branch``, created if there is none. ``body_file``: where its text is kept."""
    gitops.check_quarantine(worktree)
    base_branch = gitops.configured_base(settings)

    def usable_url(value: Any) -> bool:
        if not isinstance(value, str) or any(char.isspace() for char in value):
            return False
        try:
            url = urlsplit(value)
        except ValueError:
            return False
        return url.scheme in ("https", "http") and bool(url.netloc) and bool(re.search(r"/pull/\d+/?$", url.path))

    def lookup() -> str | None:
        existing = gh("pr", "list", "--state", "open", "--head", branch, "--base", base_branch,
                      "--json", "url", cwd=worktree)
        if existing.returncode:
            raise ShipError(f"PR lookup failed: {existing.stderr.strip()}")
        try:
            rows = json.loads(existing.stdout)
            if not isinstance(rows, list) or any(not isinstance(row, dict) or not usable_url(row.get("url"))
                                                 for row in rows):
                raise ValueError("invalid PR list")
        except ValueError as error:
            raise ShipError(f"PR lookup returned invalid JSON: {error}") from error
        return rows[0]["url"] if rows else None

    if existing := lookup():
        return existing
    body_file.write_text(public_text(settings, body), encoding="utf-8")
    try:
        created = gh("pr", "create", "--base", base_branch, "--head", branch, "--title",
                     public_text(settings, title),
                     "--body-file", str(body_file), cwd=worktree)
        lines = created.stdout.strip().splitlines()
        if created.returncode or not lines or not usable_url(lines[-1]):
            raise ShipError(f"PR creation failed or returned no usable URL: {created.stderr.strip()}")
        return lines[-1]
    except (ShipError, subprocess.SubprocessError, OSError):
        if existing := lookup():
            return existing
        raise


def wait_for_checks(worktree: Path, pr: str, timeout: int = 3600) -> tuple[str, str]:
    """('pass' | 'fail' | 'none', output) once the PR's checks finish."""
    has_workflows = any((worktree / ".github" / "workflows").glob("*.y*ml"))
    output = ""
    # Right after a push the checks may not be registered yet.
    for _attempt in range(8 if has_workflows else 1):
        completed = gh("pr", "checks", pr, "--watch", "--interval", "20", cwd=worktree, check=False,
                       timeout=timeout)
        output = (completed.stdout + completed.stderr).strip()
        if "no checks reported" not in output.lower():
            return ("pass" if completed.returncode == 0 else "fail"), output
        time.sleep(15)
    return "none", output


def failed_log(worktree: Path, branch: str, limit_chars: int = 12000) -> str:
    runs = gh("run", "list", "--branch", branch, "--limit", "5", "--json", "databaseId,conclusion",
              cwd=worktree, check=False)
    try:
        failed = [r["databaseId"] for r in json.loads(runs.stdout or "[]") if r.get("conclusion") == "failure"]
    except ValueError:
        failed = []
    if not failed:
        return "(no failed workflow log found)"
    log = gh("run", "view", str(failed[0]), "--log-failed", cwd=worktree, check=False, timeout=300).stdout
    return log[-limit_chars:]


DIFF_LIMIT = 150_000  # characters of diff a reviewer's prompt carries
CI_DIFF_LIMIT = 60_000  # characters of the branch's own diff a CI fixer's prompt carries


def clip_diff(diff: str, limit: int = DIFF_LIMIT) -> str:
    """``diff`` cut to ``limit`` characters, with a note that says so. A Claude worker has no shell, so the note does
    not send it to run git: what is not shown is not available to it."""
    if len(diff) <= limit:
        return diff
    return diff[:limit] + f"\n… (diff truncated after {limit} characters; the rest is not shown to you)"


def ci_diff(worktree: Path, bases: list[str]) -> str:
    """The branch's changes against the first of ``bases`` that resolves, computed by the harness (the CI fixer
    cannot run git)."""
    for base in bases:
        try:
            diff = gitops.diff_text(worktree, base, "HEAD")
        except gitops.GitTamperError:
            raise  # not "this base does not resolve": the worktree itself cannot be trusted
        except gitops.GitError:
            continue
        return clip_diff(diff, CI_DIFF_LIMIT) if diff.strip() else "(no changes against the base)"
    return "(the branch's diff could not be computed)"


def fix_ci_prompt(settings: Settings, worktree: Path, *, branch: str, checks: str, log: str,
                  bases: list[str]) -> str:
    """The CI fixer's task: the failing log excerpt and the branch's diff, which the harness gathered. The harness
    commits the fix. The service runs local tests and ah ship waits for CI."""
    return prompt("fix_ci", settings, branch=branch, checks=checks, log=log, diff=ci_diff(worktree, bases),
                  tests=shown_command(tests_command(settings)) or "no test command configured")


def review_pr(settings: Settings, pr: str, *, cwd: Path, log_dir: Path, post: bool = False) -> dict[str, Any]:
    info = json.loads(gh("pr", "view", pr, "--json", "title,body", cwd=cwd).stdout)
    diff = clip_diff(gh("pr", "diff", pr, cwd=cwd).stdout)
    call, verdict = review_with_retry(
        lambda text: run_role(settings, "reviewer", text, cwd=cwd, schema=VERDICT_SCHEMA, log_dir=log_dir,
                              wait_for_quota=False),
        prompt("pr_review", settings, title=info.get("title", ""), body=info.get("body") or "", diff=diff),
        on_invalid=lambda text: (log_dir / "pr_review.invalid.txt").write_text(text, encoding="utf-8"))
    (log_dir / "pr_review.raw.txt").write_text(call.text, encoding="utf-8")
    if post:
        body_file = log_dir / "pr_review.md"
        body_file.write_text(public_text(settings, format_review(verdict)), encoding="utf-8")
        gh("pr", "review", pr, "--comment", "--body-file", str(body_file), cwd=cwd)
    return verdict


def format_review(verdict: dict[str, Any]) -> str:
    lines = [f"**Agent review: {verdict.get('verdict')}**", ""]
    for issue in verdict.get("issues") or []:
        where = f"`{issue.get('file')}:{issue.get('line')}`" if issue.get("file") else "general"
        lines.append(f"- **{issue.get('severity')}** {where}: {issue.get('problem')}  \n  Fix: {issue.get('fix')}")
    if not verdict.get("issues"):
        lines.append("No issues found.")
    return "\n".join(lines) + "\n"


def ship(settings: Settings, run_meta: dict[str, Any], *, executor: str = "executor",
         merge: str | None = None) -> str:
    """Push, PR, CI (with fix rounds), review, and merge per policy. Returns the PR URL.

    A worktree whose ``.git`` was changed (``gitops.GitTamperError``) ends the run ``blocked``: nothing more is
    staged, committed, pushed or merged, and the run's status is no longer ``ready``."""
    try:
        return _ship(settings, run_meta, executor=executor, merge=merge)
    except gitops.GitTamperError as exc:
        reason = (f"the worktree's git directory was changed: {exc}" if exc.blocked_by == "worktree_git_dir"
                  else str(exc))
        run = Run(settings, run_meta["id"], settings.state_dir / "runs" / run_meta["id"], [])
        run.meta(status="blocked", reason=reason, blocked_by=exc.blocked_by)
        run.log(f"BLOCKED — {reason}; nothing further is committed, pushed or merged")
        raise ShipError(reason) from exc
    except WorkerBlocked as exc:
        raise ShipError(f"{exc}; nothing further is committed, pushed or merged; work kept") from exc


def check_agent_config(worktree: Path, before: dict[str, str], consequence: str) -> None:
    if changed := gitops.agent_config_changes(worktree, before):
        raise ShipError("agent/shell configuration appeared or changed in the worktree since the run started ("
                        + ", ".join(changed[:10]) + f"); {consequence}")


def _ship(settings: Settings, run_meta: dict[str, Any], *, executor: str, merge: str | None) -> str:
    worktree, base, branch = Path(run_meta["worktree"]), run_meta["base"], run_meta["branch"]
    gitops.check_quarantine(worktree)
    run = Run(settings, run_meta["id"], settings.state_dir / "runs" / run_meta["id"], [])
    # What a partial goal lacks is for a person to judge, whatever the policy says.
    policy = ("manual" if run_meta.get("status") == "partial"
              else merge or settings.section("git").get("merge", "manual"))
    # .claude/, .codex/, .mcp.json, .envrc as the run found them when it started (for a run of an older version: as its
    # first `ah ship` found them). What an agent changed must not become the state that the next `ah ship` starts from.
    config_before = run_meta.get("agent_config")
    if config_before is None:
        config_before = gitops.agent_config_fingerprint(worktree)
        run.meta(agent_config=config_before)
    check_agent_config(worktree, config_before, "nothing pushed; work kept")
    if not gitops.has_remote(settings):
        raise ShipError("no git remote configured; use `ah merge <run>` for a guarded local merge")
    if not gitops.git("log", "--oneline", f"{base}..HEAD", cwd=worktree):
        raise ShipError("the run's branch has no commits")
    guard(settings, worktree, base)
    push(settings, worktree, branch)
    pushed = gitops.git("rev-parse", "HEAD", cwd=worktree)
    title = public_text(settings, (run_meta.get("task") or branch).strip().splitlines()[0])[:72]
    pr = open_pr(settings, worktree, branch, title, pr_body(run_meta), run.dir / "pr-body.md")
    run.meta(pr=pr)
    run.log(f"PR: {pr}")
    rounds = int(settings.section("git").get("fix_ci_rounds", 2))
    for round_number in range(rounds + 1):
        state, output = wait_for_checks(worktree, pr)
        run.log(f"CI: {state}")
        if state != "fail" or round_number == rounds:
            break
        check_agent_config(worktree, config_before, "not running the CI fixer; work kept")
        round_start = gitops.git("rev-parse", "HEAD", cwd=worktree)
        if round_start != pushed:  # pushed with the fix, it would pass for the harness's own work
            raise ShipError(f"{branch} moved while the checks ran; look at it before you ship again")
        result = run_role(settings, executor, fix_ci_prompt(
            settings, worktree, branch=branch, checks=output[-3000:], log=failed_log(worktree, branch),
            bases=[base]),
            cwd=worktree, log_dir=run.dir, add_dirs=[], timeout=5400, wait_for_quota=False,
            shell=WorkerShell(settings, worktree, run))
        gitops.check_quarantine(worktree)
        run.save(f"fix_ci.r{round_number + 1}.md", result.text)
        # After every fixer, the last one included, and before anything is committed or pushed: config the fixer
        # left (in any letter case) would run on the host the next time anything starts in this worktree.
        check_agent_config(worktree, config_before, "not committing or pushing this CI fix and not running "
                           "the CI fixer again; work kept")
        stage_and_commit(settings, worktree, f"harness {run.id}: fix CI round {round_number + 1}", run)
        pushed = gitops.git("rev-parse", "HEAD", cwd=worktree)
        run.meta(shipped_head=pushed)
        if not result.ok:
            raise ShipError(f"CI executor failed in round {round_number + 1}; inspect {result.log_path}; work kept")
        if not gitops.branch_diff(worktree, round_start):
            raise ShipError(f"CI round {round_number + 1} has no committed changes; implement a fix before retrying")
        if not gitops.branch_diff(worktree, base):
            raise ShipError("CI fix left no changes against the base; work kept")
        guard(settings, worktree, base)
        push(settings, worktree, branch)
    accepted = {item["id"] for item in run_meta.get("changed_tests") or [] if item["accepted"]}
    # The nodes of a goal were compared one by one, so only what came after its verified head can be new.
    since = run_meta.get("verified_head") or base
    if "changed_tests" not in run_meta:  # it ended in a version that did not compare
        since = base
    if unread := [item for item in integrity.changed_tests(settings, worktree, since) if item["id"] not in accepted]:
        policy = "manual"  # a CI fix changed a test: nobody was asked for the reason
        for item in unread:
            run.log(f"changed test without an accepted reason: {integrity.describe(item)}")
    verdict = review_pr(settings, pr, cwd=worktree, log_dir=run.dir, post=True)
    issues = blocking(verdict)
    run.log(f"PR review: {verdict.get('verdict')}, {len(issues)} blocking")
    if policy == "auto" and state in ("pass", "none") and approved(verdict):
        gh("pr", "merge", pr, "--squash", "--delete-branch", "--match-head-commit", pushed, cwd=worktree)
        run.log("merged (policy: auto)")
    else:
        run.log(f"waiting for a human to merge (policy: {policy}, CI: {state}, blocking: {len(issues)})")
    run.meta(pr=pr, ci=state, review=verdict.get("verdict"))
    with open(run.dir / "report.md", "a", encoding="utf-8") as handle:
        handle.write("\n## Ship\n\n" + "\n".join(run.report) + "\n")
    return pr
