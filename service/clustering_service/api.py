"""REST under /api/v1, and what the viewer reads under /p/{project}/api."""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, File, Form, Header, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from clustering_service import access
from clustering_service.access import Refused, Role
from clustering_service.core import datasets, events, items, projects, runs, themes
from clustering_service.http import Database, Who

router = APIRouter()
v1 = APIRouter(prefix="/api/v1")
Upload = Annotated[UploadFile, File()]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NewProject(Body):
    name: str
    domain: str = ""


class ProjectChange(Body):
    name: str | None = None
    domain: str | None = None
    monthly_limit_usd: float | None = None


class RoleChange(Body):
    role: Role


class NewInvite(Body):
    role: Role
    note: str = ""


class NewKey(Body):
    name: str
    role: Literal["viewer", "editor"]


class NewText(Body):
    text: str
    id: str | None = None
    metadata: dict[str, str] = {}


class NewTexts(Body):
    texts: list[NewText]


class Note(Body):
    text: str
    seen: str | None = None


class Plan(Body):
    """The texts and the options of a run. `config` is core.runs.RunConfig."""

    datasets: list[UUID]
    config: dict
    filter: dict[str, str] | None = None


class NewRun(Plan):
    limit_usd: float
    name: str = ""


class RunName(Body):
    name: str


class ThemeChange(Body):
    label: str | None = None
    description: str | None = None


class Merge(Body):
    into: int


class PointChange(Body):
    theme_id: int | None


@v1.get("/me")
async def me(db: Database, who: Who) -> dict:
    return await access.me(db, who)


# Projects, and who can use them.


@v1.get("/projects")
async def list_projects(db: Database, who: Who) -> list[dict]:
    return await projects.list_projects(db, who)


@v1.post("/projects")
async def create_project(db: Database, who: Who, body: NewProject) -> dict:
    return await projects.create_project(db, who, name=body.name, domain=body.domain)


@v1.get("/projects/{project_id}")
async def get_project(db: Database, who: Who, project_id: UUID) -> dict:
    return await projects.get_project(db, who, project_id)


@v1.patch("/projects/{project_id}")
async def update_project(db: Database, who: Who, project_id: UUID, body: ProjectChange) -> dict:
    return await projects.update_project(db, who, project_id, **body.model_dump())


@v1.delete("/projects/{project_id}")
async def delete_project(db: Database, who: Who, project_id: UUID) -> dict:
    return await projects.delete_project(db, who, project_id)


@v1.get("/projects/{project_id}/members")
async def list_members(db: Database, who: Who, project_id: UUID) -> list[dict]:
    return await access.list_members(db, who, project_id)


@v1.patch("/projects/{project_id}/members/{user_id}")
async def set_role(db: Database, who: Who, project_id: UUID, user_id: UUID, body: RoleChange) -> dict:
    return await access.set_role(db, who, project_id, user_id, role=body.role)


@v1.delete("/projects/{project_id}/members/{user_id}")
async def remove_member(db: Database, who: Who, project_id: UUID, user_id: UUID) -> dict:
    return await access.remove_member(db, who, project_id, user_id)


@v1.get("/projects/{project_id}/invites")
async def list_invites(db: Database, who: Who, project_id: UUID) -> list[dict]:
    return await access.list_invites(db, who, project_id)


@v1.post("/projects/{project_id}/invites")
async def create_invite(request: Request, db: Database, who: Who, project_id: UUID, body: NewInvite) -> dict:
    invite = await access.create_invite(db, who, project_id, role=body.role, note=body.note)
    return invite | {"link": f"{request.base_url}invite/{invite.pop('token')}"}


@v1.delete("/projects/{project_id}/invites/{invite_id}")
async def delete_invite(db: Database, who: Who, project_id: UUID, invite_id: UUID) -> dict:
    return await access.delete_invite(db, who, project_id, invite_id)


@v1.get("/projects/{project_id}/keys")
async def list_keys(db: Database, who: Who, project_id: UUID) -> list[dict]:
    return await access.list_keys(db, who, project_id)


@v1.post("/projects/{project_id}/keys")
async def create_key(db: Database, who: Who, project_id: UUID, body: NewKey) -> dict:
    return await access.create_key(db, who, project_id, name=body.name, role=body.role)


@v1.delete("/projects/{project_id}/keys/{key_id}")
async def revoke_key(db: Database, who: Who, project_id: UUID, key_id: UUID) -> dict:
    return await access.revoke_key(db, who, project_id, key_id)


@v1.get("/projects/{project_id}/events")
async def list_events(db: Database, who: Who, project_id: UUID, after: int = 0, limit: int = 100) -> dict:
    return await events.list_events(db, who, project_id, after=after, limit=limit)


# Texts and notes.


async def _read(file: UploadFile) -> bytes:
    return await file.read(datasets.MAX_FILE + 1)  # one byte too many is enough to refuse it


@v1.get("/projects/{project_id}/datasets")
async def list_datasets(db: Database, who: Who, project_id: UUID) -> list[dict]:
    return await datasets.list_datasets(db, who, project_id)


@v1.post("/projects/{project_id}/datasets")
async def create_dataset(
    db: Database,
    who: Who,
    project_id: UUID,
    file: Upload,
    text_column: Annotated[str, Form()],
    id_column: Annotated[str | None, Form()] = None,
    name: Annotated[str, Form()] = "",
) -> dict:
    filename = file.filename or ""
    return await datasets.create_dataset(
        db,
        who,
        project_id,
        name=name or filename,
        filename=filename,
        data=await _read(file),
        text_column=text_column,
        id_column=id_column or None,
    )


@v1.post("/projects/{project_id}/datasets/preview")
async def preview_file(db: Database, who: Who, project_id: UUID, file: Upload) -> dict:
    return await datasets.preview_file(db, who, project_id, filename=file.filename or "", data=await _read(file))


@v1.get("/datasets/{dataset_id}")
async def get_dataset(db: Database, who: Who, dataset_id: UUID) -> dict:
    return await datasets.get_dataset(db, who, dataset_id)


@v1.delete("/datasets/{dataset_id}")
async def delete_dataset(db: Database, who: Who, dataset_id: UUID) -> dict:
    return await datasets.delete_dataset(db, who, dataset_id)


@v1.post("/datasets/{dataset_id}/texts")
async def add_texts(db: Database, who: Who, dataset_id: UUID, body: NewTexts) -> dict:
    return await datasets.add_texts(db, who, dataset_id, [t.model_dump(exclude_none=True) for t in body.texts])


@v1.get("/projects/{project_id}/items")
async def search_items(
    request: Request,
    db: Database,
    who: Who,
    project_id: UUID,
    q: str = "",
    dataset: UUID | None = None,
    has_note: bool | None = None,
    cursor: int | None = None,
    limit: int = 50,
) -> dict:
    """Also `meta.<key>=<value>`, once for each key."""
    meta = {k.removeprefix("meta."): v for k, v in request.query_params.items() if k.startswith("meta.")}
    return await items.search_items(
        db, who, project_id, q=q, dataset=dataset, has_note=has_note, meta=meta, cursor=cursor, limit=limit
    )


@v1.put("/items/{item_id}/note")
async def write_note(db: Database, who: Who, item_id: int, body: Note) -> dict | None:
    return await items.write_note(db, who, item_id, text=body.text, seen=body.seen)


# Runs and themes.


@v1.get("/projects/{project_id}/runs")
async def list_runs(db: Database, who: Who, project_id: UUID) -> list[dict]:
    return await runs.list_runs(db, who, project_id)


@v1.post("/projects/{project_id}/runs")
async def start_run(
    db: Database, who: Who, project_id: UUID, body: NewRun, idempotency_key: Annotated[str | None, Header()] = None
) -> dict:
    return await runs.start_run(db, who, project_id, **dict(body), idempotency_key=idempotency_key)


@v1.post("/projects/{project_id}/runs/estimate")
async def estimate_run(db: Database, who: Who, project_id: UUID, body: Plan) -> dict:
    return await runs.estimate_run(db, who, project_id, **dict(body))


@v1.get("/runs/{run_id}")
async def get_run(db: Database, who: Who, run_id: UUID) -> dict:
    return await runs.get_run(db, who, run_id)


@v1.patch("/runs/{run_id}")
async def rename_run(db: Database, who: Who, run_id: UUID, body: RunName) -> dict:
    return await runs.rename_run(db, who, run_id, name=body.name)


@v1.delete("/runs/{run_id}")
async def delete_run(db: Database, who: Who, run_id: UUID) -> dict:
    return await runs.delete_run(db, who, run_id)


@v1.post("/runs/{run_id}/cancel")
async def cancel_run(db: Database, who: Who, run_id: UUID) -> dict:
    return await runs.cancel_run(db, who, run_id)


@v1.get("/runs/{run_id}/export")
async def export_run(db: Database, who: Who, run_id: UUID, format: Literal["csv", "json", "html"]) -> Response:
    name, kind, body = await runs.export_run(db, who, run_id, format=format)
    return Response(body, media_type=kind, headers={"Content-Disposition": f'attachment; filename="{name}"'})


@v1.get("/runs/{run_id}/themes")
async def get_themes(db: Database, who: Who, run_id: UUID) -> list[dict]:
    return await themes.get_themes(db, who, run_id)


@v1.get("/runs/{run_id}/points")
async def get_points(
    db: Database, who: Who, run_id: UUID, theme: str | None = None, cursor: int | None = None, limit: int = 100
) -> dict:
    return await themes.get_points(db, who, run_id, theme=theme, cursor=cursor, limit=limit)


@v1.patch("/runs/{run_id}/points/{position}")
async def move_point(db: Database, who: Who, run_id: UUID, position: int, body: PointChange) -> dict:
    return await themes.move_point(db, who, run_id, position, theme_id=body.theme_id)


@v1.patch("/themes/{theme_id}")
async def edit_theme(db: Database, who: Who, theme_id: int, body: ThemeChange) -> dict:
    return await themes.edit_theme(db, who, theme_id, label=body.label, description=body.description)


@v1.post("/themes/{theme_id}/merge")
async def merge_themes(db: Database, who: Who, theme_id: int, body: Merge) -> dict:
    return await themes.merge_themes(db, who, theme_id, into=body.into)


# What the viewer of the library reads and writes, in the format of feedback_clustering/web.py.

viewer = APIRouter(prefix="/p/{project_id}/api")


@viewer.get("/runs")
async def viewer_runs(db: Database, who: Who, project_id: UUID) -> list[dict]:
    return await runs.run_records(db, who, project_id)


@viewer.get("/runs/{run_id}")
async def viewer_run(db: Database, who: Who, project_id: UUID, run_id: UUID) -> dict:
    return await runs.run_record(db, who, project_id, run_id)


@viewer.put("/runs/{run_id}/notes/{entry_id}")
async def viewer_note(db: Database, who: Who, project_id: UUID, run_id: UUID, entry_id: str, body: Note) -> Response:
    try:
        note = await runs.write_entry_note(db, who, project_id, run_id, entry_id, text=body.text, seen=body.seen)
    except Refused as e:
        if e.code != "conflict":
            raise
        return JSONResponse(e.data, 409)
    return JSONResponse(note)


router.include_router(v1)
router.include_router(viewer)
