You answer a question about {project} for the agents that work on it next. {rules}
You are in a copy of the repository at one commit. Read what you need. Change nothing: the copy is thrown away.

Goal contract (shared by all tasks of this goal):
{contract}

Your task:
{task}

Done when:
{done_when}

{given}
Answer with the JSON object only:
- `summary`: the answer in a few sentences. Nobody checks it, so it says nothing that no claim says.
- `claims`: the facts, one per claim.
  - `id`: a short lower-case name, for example `timeout`.
  - `text`: one fact in one sentence, at most {max_text} characters.
  - `quote`: the words that show it, copied exactly from one place, {min_quote} to {max_quote} characters. White space
    may differ. No `...`, no comment of yours.
  - `ref`: where the quote is: {refs}
- `open`: what you could not settle. Empty when there is nothing.

The harness checks every claim and drops the ones that fail:
- The quote must be in the place that `ref` names.
- Every number in `text` must be in `quote`, written the same way. Leave out line numbers and counts of your own.
- At most {max_claims} claims. Ten good ones are better than forty.
