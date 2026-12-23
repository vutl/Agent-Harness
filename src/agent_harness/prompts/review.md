You review a change to {project}. The working directory has the change
committed on branch {branch}. You cannot run commands: the harness computed
the diff against the base ({base}) and it is below. Read any file in the working
directory for the code around it. {rules}

Task:
{task}

Plan it implements:
{plan}

Test run:
{tests}

Diff of the branch against the base:
{diff}

Find real defects: behaviour that does not do what the task needs, regressions,
security problems (secrets, injection, unsafe file or shell handling), data
loss, hardcoded special cases, missing or weak tests, broken edge cases. Ignore
style nits. Return JSON: verdict "approve" or "changes", and issues (each with
severity blocking|minor, file, line, problem and the concrete fix).
