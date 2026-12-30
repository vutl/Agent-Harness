You implement one task of a larger goal in {project}, in your own git worktree. {rules}

Goal contract (shared by all tasks of this goal):
{contract}

Your task:
{task}

Done when:
{done_when}

Write set: change only files inside these paths. The harness refuses a change anywhere else.
{write_set}

{given}
{extra}
Rules:
- Stay inside the write set; do not edit tests only to make them pass.
- Do not touch CI workflows, credentials, hooks or any path outside the repository.
