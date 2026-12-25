# The service: the contract for the first version

The library in `feedback_clustering/` clusters texts, and its viewer shows saved runs. This folder turns them into a
service: projects that people share, runs that survive a restart, a web app, a REST API and an MCP server, all over
the same functions. It runs as one container and one Postgres.

## Parts

`service/` is its own package, `clustering_service`, with a `pyproject.toml` that takes the library from `..`.
Python 3.12, FastAPI, asyncpg, FastMCP, Pydantic. Plain SQL, no ORM.

| Module | What it holds |
|---|---|
| `db.py` | the pool, and `migrate()`: runs `migrations/*.sql` in order, once each, under an advisory lock |
| `access.py` | `Caller`, `allow()`, `Refused`; people, sessions, invites, members, API keys |
| `core/` | one async function for each action, with no HTTP in it. REST, MCP and the web app only translate |
| `api.py` | `/api/v1` (REST) and `/p/{project}/api` (what the viewer reads) |
| `mcp.py` | the MCP server at `/mcp` |
| `web.py`, `pages/` | sign-in, and the pages of the web app |
| `llm.py` | models and prices, saved replies, spending limits |
| `worker.py` | takes runs from the queue and runs them |
| `legacy.py` | brings in runs and notes of the old single viewer |
| `__main__.py` | `serve` (migrate, then web + worker in one process; `--no-worker`), `worker`, `migrate`, `import-runs` |

`0001_start.sql` is the schema. Change it freely until the first deploy, and only with a reason.

## Shapes that the parts share

```python
Role = Literal["viewer", "editor", "owner"]

@dataclass(frozen=True)
class Caller:                 # a person (user_id) or a project key (key_id, key_project, key_role)
    user_id: UUID | None = None
    is_admin: bool = False
    key_id: UUID | None = None
    key_project: UUID | None = None
    key_role: Role | None = None

class Refused(Exception):     # code: "not_found" 404 | "forbidden" 403 | "invalid" 422 | "conflict" 409 | "limit" 409
    code: str; message: str; data: object | None

async def allow(db, who: Caller, project_id: UUID, need: Role) -> Role   # raises Refused
```

Every core function is `async def name(db, who: Caller, ..., *, ...) -> dict | list`, where `db` is the asyncpg pool,
and returns plain JSON types (ids as strings, times as ISO text).

## Rules

1. **Roles:** viewer < editor < owner. A viewer reads. An editor adds and deletes data, starts and cancels runs, edits
   themes and writes notes. An owner also handles members, invites, keys and the project itself. A caller from outside a
   project gets `not_found`, never `forbidden`. The last owner of a project cannot leave or lose the role.
2. **The admin** is the user from `APP_USER` and `APP_PASSWORD`. Only the admin creates projects and changes
   `monthly_limit_usd`, because each run spends the admin's money. The admin has no other special right: a project where
   the admin is no member is `not_found`.
3. **People** join with an invite link: one person, 7 days, made and revoked by an owner. The link opens a page where a new
   person picks a name and a password (12 characters or more), and a person with an account signs in or joins at once.
   An invite never lowers a role. When an owner leaves or loses the role, the keys and the open invites that they made
   end too. Passwords use `hashlib.scrypt` with a salt. Sessions are in Postgres, 30 days, as the
   SHA-256 of the token. `password_mark` ties a session to the password, so a new password ends the old sessions.
   After 10 wrong passwords for one name in 15 minutes, that name waits.
4. **Project keys** are `fck_` and 43 random characters, shown once, stored as SHA-256. A key is a viewer or an editor of
   one project. REST and MCP take it as the bearer token.
5. **The cookie** is `__Host-session`, HttpOnly, Secure, SameSite=Lax. A request that changes something with the cookie
   must come from the same origin (`Sec-Fetch-Site`, else `Origin`). Keep the security headers of the library's `web.py`.
6. **No reply is paid twice.** Each LLM reply is saved in `llm_replies` by the SHA-256 of model, schema and prompt, in one
   transaction with its row in `spend` and the new `runs.cost_usd`. A run that starts again reads them.
7. **Limits:** a run stops, as failed with a clear error, before a call that starts when `cost_usd >= limit_usd`, or when the
   project has spent its `monthly_limit_usd` in this calendar month (UTC). The replies that it paid for stay.
8. **Cancel** stops a run at the next call. A cancelled or failed run never turns into `done`, and only the worker that
   holds the lease writes a run.
9. **Texts are untrusted.** They never reach a log, an error message, an event or a tool description. In a page they go in
   as text, never as HTML. An MCP answer holds them as JSON data and stays under 60,000 characters, with a cursor for more.
10. **Edits keep the model's answer:** `model_theme_id` and `model_label` never change after the run.
11. `Idempotency-Key` on `POST .../runs`: the same key in a project gives the same run.
12. Deleting a dataset deletes its texts, its notes, each run that used one of its texts, and all the saved replies and
    embeddings of the project. The answer says how many runs go, and the page asks first.
13. Sizes: a file up to 20 MB, 50,000 texts in a dataset, 20,000 characters in a text, 20,000 texts in a run,
    10,000 characters in a note. Too much is `invalid` with the limit in the message.

## The run

`config`: `model`, `assign_model` (names from `MODELS`), `domain`, `k` (2 to 40), `steer`, `strategy` (`induce_assign` or
`kmeans_name`), `split` (bool), `kind` (`praise`, `complaint`, `request` or null, only with `split`), `rollup_key`, `seed`.
The texts of a run are fixed when it starts: `item_ids`, from the chosen datasets and an optional metadata filter.

The worker takes the oldest queued run, or a running one whose lease ended (`FOR UPDATE SKIP LOCKED`), one run at a time.
A lease is 60 s and is renewed each 15 s. It then does the whole run again with the library (`run_clustering`,
`PointSplitter`); saved replies and embeddings make a second try quick and free. After 5 tries the run is failed. At the
end one transaction writes `themes`, `run_items` and `done`.

Changes in the library, each with tests:

- `record_run(...)`: the recorder that is now inside `RunStore.run`, with an async `write(record)`, so that the service and
  the files use the same code. `RunStore` keeps its behaviour.
- `AnthropicLlm`, an `LlmProvider` over the Messages API with the official SDK, extra `anthropic`: structured output from the
  schema, effort `low`, no forced tools, retries only through the base class, cost from the usage. A refusal is its own
  error, `LlmRefused`. In the service a refused text becomes OTHER, or a text with no points, and the step counts it.
- `shape_result` is public, and `strategy`, `seed` and `kind` count in `inputs_hash`.

`MODELS` is JSON: `{"large": {"id": "...", "input": 4, "output": 20}, ...}`, dollars for a million tokens. It has no default
in the code, and the code and the docs name no model id. Without `MODELS` or `ANTHROPIC_API_KEY`, everything works but
starting a run, which is refused with a message that says which variable is missing. `LLM=fake` gives a fake model with
the same port, for tests and for work on a laptop; it is refused when `RAILWAY_ENVIRONMENT` is set.

## REST, under `/api/v1`, with the cookie or a key

| Path | Methods |
|---|---|
| `/me` | GET: the person or the key, `can_create_projects`, `models`, and why runs are off, if they are |
| `/projects` | GET, POST |
| `/projects/{id}` | GET (role, counts, spent this month), PATCH, DELETE |
| `/projects/{id}/members`, `/members/{user}` | GET; PATCH, DELETE (a person can remove themself) |
| `/projects/{id}/invites`, `/invites/{invite}` | GET, POST (gives the link once); DELETE |
| `/projects/{id}/keys`, `/keys/{key}` | GET, POST (gives the key once); DELETE |
| `/projects/{id}/datasets` | GET, POST: a CSV, JSON or JSONL file, `text_column`, optional `id_column` |
| `/projects/{id}/datasets/preview` | POST: the columns and the first 5 rows, saves nothing |
| `/datasets/{id}`, `/datasets/{id}/texts` | GET, DELETE; POST up to 500 texts (the same external id is skipped) |
| `/projects/{id}/items` | GET: `q`, `dataset`, `has_note`, `meta.<key>=<value>`, `cursor`, `limit` |
| `/items/{id}/note` | PUT `{text, seen}`: empty removes it, 409 with the other note when `seen` is old |
| `/projects/{id}/runs`, `/projects/{id}/runs/estimate` | GET, POST; POST: texts, LLM calls, dollars |
| `/runs/{id}`, `/runs/{id}/cancel` | GET, PATCH (name), DELETE; POST |
| `/runs/{id}/themes`, `/runs/{id}/points` | GET; `theme`, `cursor` |
| `/themes/{id}`, `/themes/{id}/merge` | PATCH (label, description); POST `{into}` |
| `/runs/{id}/points/{position}` | PATCH `{theme_id}` (null is OTHER) |
| `/runs/{id}/export?format=csv\|json\|html` | GET; html is the page of the library with this run in it |
| `/projects/{id}/events` | GET, `after` |

`/health` answers without sign-in and checks Postgres. Errors are `{"error": {"code", "message"}}`.

## The web app

It looks like the viewer: same colours, sidebar, 13 px type, dense rows, light and dark, and it works on a phone and with a
keyboard. No framework and no build step.

- `/login`, `/invite/{token}`
- `/`: the projects of the person. The admin can add one.
- `/p/{project}/`: the library's `viewer.html` as it is, with a slot in its sidebar (`<!-- project -->`) for the project
  name and the links Runs, Data, New run, Settings. It reads `/p/{project}/api/runs` and `/p/{project}/api/runs/{run}`
  in the format of `RunStore`, and writes notes at `/p/{project}/api/runs/{run}/notes/{entry}`, as `web.py` does now.
  The run also has `edit: true` for an editor. Then the panel can move a point to another theme, and a theme can be
  renamed or merged. A viewer sees notes but cannot write them.
- `/p/{project}/data`: datasets, upload with a preview and the choice of the columns, delete.
- `/p/{project}/new`: datasets, filter, the options of a run, the estimate, and the limit in dollars.
- `/p/{project}/settings`: name, members, invites, keys (with the line to add the MCP server to Claude Code), limit, delete.

## MCP, at `/mcp`

FastMCP, stateless HTTP, a project key. Tools: `get_project`, `list_datasets`, `add_texts`, `search_texts`, `write_note`,
`estimate_run`, `start_run` (needs `limit_usd`, answers at once with the id), `get_run`, `list_runs`, `cancel_run`,
`get_themes`, `get_theme_points`, `rename_theme`, `merge_themes`, `move_point`, `list_events`. Read-only tools say so.

## From the old viewer

`import-runs FOLDER --notes FILE --project NAME` makes one project, owned by the admin, from the files of `RunStore` and
the notes of `feedback_clustering/notes.py`: one dataset with the raw texts, each run with its points and themes, and the
notes on their texts. It runs once: `projects.import_key` holds the name, and a second call changes nothing. It never
changes the old files. The run that the API gives back equals the old file in its items, originals and results.

## Done when

- The tests run against a real Postgres (`TEST_DATABASE_URL`) with the fake model. No test needs a key or a network.
- One table-driven test calls every route and every tool as a viewer, an editor, an owner, an outsider, a viewer key, an
  editor key, a key of another project, and with nothing. A route or a tool that is missing in the table fails the test.
- One test starts a run in a real worker process, kills it with SIGKILL in the middle, starts another worker, and checks
  that the run is `done` and that no prompt was paid twice.
- A browser test (Playwright, Chromium) does the whole way: sign in, new project, upload, run, notes, rename, an invite that
  a second person accepts, and what a viewer cannot do; on a desktop and on a phone.
- `service/Dockerfile` builds from the root of the repo. The MiniLM model is in the image. `service/README.md` says how to
  run it on a laptop with one command block, how to set it up on a host, and how to add the MCP server.
- `ruff` passes with `--line-length 120`, lint and format. The tests of the library still pass.

Not in this version: a sign-in service, email, webhooks, copies of a project, file storage outside Postgres.
