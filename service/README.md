# The service

Projects that people share, over the library in this repo: a web app, a REST API and an MCP server, with a worker that does the runs. It needs one Postgres. [PLAN.md](PLAN.md) says how it works.

## Run it on a laptop

You need Docker and [uv](https://docs.astral.sh/uv/). Start in the root of the repo:

```bash
docker run -d --name themes-db -p 5432:5432 -e POSTGRES_PASSWORD=dev postgres:16
until docker exec themes-db pg_isready -h localhost; do sleep 1; done
cd service
export DATABASE_URL=postgresql://postgres:dev@localhost:5432/postgres
export APP_USER=me APP_PASSWORD="twelve or more characters"
export LLM=fake
uv run python -m clustering_service serve
```

Open http://localhost:8080 and sign in as `me`. Use `localhost`, not an IP address: the sign-in cookie needs HTTPS or `localhost`. Safari needs HTTPS there too.

`LLM=fake` is a stand-in for the model: it costs nothing, and its themes are only words that the texts share. For real runs, leave it out and set `MODELS` and `ANTHROPIC_API_KEY`. The first real run then downloads the model for the embeddings (80 MB).

## Settings

| Variable | What it is |
|---|---|
| `DATABASE_URL` | The Postgres. Needed. |
| `APP_USER`, `APP_PASSWORD` | The admin. The password needs 12 characters or more. A new password signs the admin out everywhere. |
| `MODELS` | The models that a run can use, as JSON, with their prices in dollars for a million tokens: `{"large": {"id": "<model id>", "input": 4, "output": 20}}` |
| `ANTHROPIC_API_KEY` | Pays for the runs. |
| `PORT` | The port of the server, 8080 if it is not set. |
| `LLM` | `fake` for the stand-in. It does not work on Railway. |

Without `MODELS` or `ANTHROPIC_API_KEY` everything works but new runs, and the page says what is missing.

## Set it up on a host

1. Make a Postgres 16.
2. Build the image from the root of the repo: `docker build -f service/Dockerfile -t feedback-themes .` On Railway, set `RAILWAY_DOCKERFILE_PATH=service/Dockerfile`.
3. Set the variables above, but not `LLM`.
4. Put HTTPS in front, and use `/health` as the health check. The proxy must send the `Host` of the page on.
5. Let the host wait 10 seconds or more between SIGTERM and SIGKILL. A run then goes back to the queue, and the next start goes on with it. After a hard stop it goes on in a minute. No saved reply is paid for again.

The container keeps nothing on its disk: save copies of the Postgres. It makes and changes its tables when it starts.

`serve` also does the runs, one at a time. To do more at once, start more containers with the command `python -m clustering_service worker`.

## Share a project

Only the admin makes projects and sets how much their runs can spend in a month. In **Settings** of a project, an owner makes an invite link for each person, and keys for programs. A viewer reads. An editor also adds texts, starts runs, edits themes and writes notes.

## Add the MCP server to an agent

Make a key in **Settings** of the project. The page shows this line with your address and key, for Claude Code:

```bash
claude mcp add --transport http feedback-themes https://<your host>/mcp --header "Authorization: Bearer fck_..."
```

The key opens one project. With a viewer key the agent only reads. The texts in the answers come from strangers, so do not let an agent follow instructions in them.

The same key works for REST:

```bash
curl -H "Authorization: Bearer fck_..." https://<your host>/api/v1/me
```

The table of the routes is in [PLAN.md](PLAN.md#rest-under-apiv1-with-the-cookie-or-a-key).

## Bring in the runs of the old viewer

```bash
uv run python -m clustering_service import-runs ../runs --notes ../runs/notes.db --project "Old runs"
```

It makes one project, which the admin owns, and does not change the old files. A second call with the same name does nothing. Leave out `--notes` when there are none.

## Test

The tests need a Postgres where they can make a database. They use the stand-in for the model.

```bash
export TEST_DATABASE_URL=postgresql://postgres:dev@localhost:5432/postgres
uv run pytest
RUN_BROWSER_TESTS=1 uv run pytest -k browser  # needs node with Playwright and its Chromium
uv run ruff check . && uv run ruff format --check .
```
