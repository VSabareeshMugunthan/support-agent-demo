# Threat model

What could go wrong, what stops it, and what is still open. It covers the code in this repository, run on one computer with made-up data.

## What needs protecting

1. Documents that belong to one company or team
2. Tickets, which hold customer email addresses
3. The Gemini and Supabase keys

## What is not trusted

- The question a user types
- The text inside documents and tickets
- Everything the AI model returns

Rules are enforced in the database or in code. The prompt also asks the model to behave, but nothing relies on that.

## Threats

| Threat | What stops it | Still possible |
|---|---|---|
| **A user reads another company's or team's documents** | Postgres row-level security checks company and group on every read a user makes. The search runs with the user's rights and takes no company or group as input. | An administrator gives a document or a user the wrong label. |
| **A user claims to be someone else in the question** | Identity is set before the question is read, and is never taken from text. | Whoever runs the command picks the user, because there is no sign-in. |
| **A document contains instructions for the AI** | The model gets only documents the user may read, and has no tools. | The text can still make an answer wrong or misleading. |
| **The AI invents a source** | An answer is shown only if every source it names was found for that user. | A real source can be summarised wrongly. |
| **The AI misuses a tool** | AgentGuard hides and blocks anything not in the policy, checks the arguments and limits the number of calls. | A call can be well formed but wrong, such as a ticket under another person's email address. |
| **A retry creates a second ticket** | The agent never retries by itself once a write was attempted. | A person can retry by hand. There is no duplicate check in the database. |
| **Keys or private text show up in errors** | VaultRAG errors show only the kind of error. AgentGuard records the tool and the reason, never the arguments. | Other programs on the same computer can read `.env`. |
| **A stray setting sends the key elsewhere** | VaultRAG uses a fixed Gemini address and a fixed local database address. | The support agent does not fix its Gemini address yet. |
| **A bad file widens access when loaded** | The loader refuses unknown, repeated or unclear labels, and replaces all documents or none. | A valid file with the wrong labels loads normally. |

## Not covered

- Sign-in, sessions and per-user access to tickets
- Limits per user or per day, and heavy traffic
- A stored history of decisions. AgentGuard only prints blocked calls.
- What Google does with the text it receives. Questions, documents and tickets are sent to Gemini.
- Hosting, backups and monitoring

## Where the proof is

| Area | Tests |
|---|---|
| Access rules in the database | `supabase/tests/vault_access_test.sql` |
| Access rules in Python | `tests/test_vault_access.py`, `tests/test_vault_isolation.py` |
| Document files and loading | `tests/test_vault_corpus.py`, `tests/test_vault_ingest.py` |
| Search and answers | `tests/test_vault_ask.py` |
| Tool policy | `tests/test_guard.py` |
| Retries | `tests/test_cli.py` |

Before using any of this with real data, add sign-in, per-user ticket access and an independent security review.
