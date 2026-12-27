import re
import uuid
from urllib.parse import quote

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Response,
    UploadFile,
)
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.uploads import LimitedUploadRoute
from app.core.config import get_settings
from app.core.db import get_db
from app.dependencies import STUDIO_ROLES, current_user, organization_access, studio_access
from app.knowledge import MAX_FILE_BYTES, build_file_source, index_source
from app.models import (
    KnowledgeChunk,
    KnowledgeFile,
    KnowledgeSource,
    Membership,
    Organization,
    User,
)
from app.schemas import (
    AiAskRequest,
    AiAskResponse,
    AiCitation,
    KnowledgeChunkRead,
    KnowledgeContextUpdate,
    KnowledgeSourceCreate,
    KnowledgeSourceDetail,
    KnowledgeSourceRead,
)

router = APIRouter()
path = "/knowledge/sources"
StudioAccess = tuple[Organization, Membership]


class KnowledgeUploadRoute(LimitedUploadRoute):
    max_body_bytes = MAX_FILE_BYTES + 128 * 1024


uploads = APIRouter(route_class=KnowledgeUploadRoute)


async def find_source(
    db: AsyncSession, organization_id: uuid.UUID, source_id: uuid.UUID, *, lock: bool = False,
) -> KnowledgeSource:
    query = select(KnowledgeSource).where(
        KnowledgeSource.id == source_id, KnowledgeSource.organization_id == organization_id,
    )
    source = await db.scalar(query.with_for_update() if lock else query)
    if not source:
        raise HTTPException(404, "Knowledge source not found")
    return source


@router.post(path, response_model=KnowledgeSourceRead, status_code=201)
async def create_knowledge_source(
    payload: KnowledgeSourceCreate,
    user: User = Depends(current_user),
    access: StudioAccess = Depends(studio_access),
    db: AsyncSession = Depends(get_db),
):
    organization, _ = access
    source = KnowledgeSource(
        organization_id=organization.id, created_by_id=user.id, file=None, **payload.model_dump(),
    )
    db.add(source)
    await db.commit()
    return source


@uploads.post(path + "/upload", response_model=KnowledgeSourceRead, status_code=201)
async def upload_knowledge_source(
    file: UploadFile = File(),
    title: str | None = Form(default=None, max_length=300),
    context: str | None = Form(default=None, max_length=100_000),
    user: User = Depends(current_user),
    access: StudioAccess = Depends(studio_access),
    db: AsyncSession = Depends(get_db),
):
    organization, _ = access
    if file.size is not None and file.size > MAX_FILE_BYTES:
        raise HTTPException(413, "File is too large")
    data = await file.read(MAX_FILE_BYTES + 1)
    source = build_file_source(
        organization.id, user.id, file.filename or "", data, title=title, context=context,
    )
    db.add(source)
    await db.flush()
    await index_source(db, source)
    await db.commit()
    return source


router.include_router(uploads)


@router.get(path, response_model=list[KnowledgeSourceRead])
async def list_knowledge_sources(
    access: StudioAccess = Depends(studio_access), db: AsyncSession = Depends(get_db),
):
    organization, _ = access
    sources = await db.scalars(
        select(KnowledgeSource).where(KnowledgeSource.organization_id == organization.id)
        .order_by(KnowledgeSource.created_at.desc(), KnowledgeSource.id.desc())
    )
    return sources.all()


@router.get(path + "/{source_id}", response_model=KnowledgeSourceDetail)
async def get_knowledge_source(
    source_id: uuid.UUID,
    access: StudioAccess = Depends(studio_access),
    db: AsyncSession = Depends(get_db),
):
    return await find_source(db, access[0].id, source_id)


@router.patch(path + "/{source_id}/context", response_model=KnowledgeSourceDetail)
async def update_knowledge_context(
    source_id: uuid.UUID,
    payload: KnowledgeContextUpdate,
    access: StudioAccess = Depends(studio_access),
    db: AsyncSession = Depends(get_db),
):
    source = await find_source(db, access[0].id, source_id, lock=True)
    context = (payload.context or "").strip() or None
    if source.context != context:
        source.context = context
        if source.status != "draft":
            await index_source(db, source)
        await db.commit()
    return source


@router.post(path + "/{source_id}/index", response_model=KnowledgeSourceRead)
async def index_knowledge_source(
    source_id: uuid.UUID,
    access: StudioAccess = Depends(studio_access),
    db: AsyncSession = Depends(get_db),
):
    source = await find_source(db, access[0].id, source_id, lock=True)
    await index_source(db, source)
    await db.commit()
    return source


@router.get(path + "/{source_id}/chunks", response_model=list[KnowledgeChunkRead])
async def list_knowledge_chunks(
    source_id: uuid.UUID,
    access: StudioAccess = Depends(studio_access),
    db: AsyncSession = Depends(get_db),
):
    source = await find_source(db, access[0].id, source_id)
    chunks = await db.scalars(
        select(KnowledgeChunk).where(KnowledgeChunk.source_id == source.id)
        .order_by(KnowledgeChunk.chunk_index)
    )
    return chunks.all()


def file_range(header: str, size: int) -> tuple[int, int]:
    found = re.fullmatch(r"bytes=(\d{0,15})-(\d{0,15})", header)
    if found:
        first, last = found.groups()
        if first:
            start = int(first)
            end = min(int(last), size - 1) if last else size - 1
        else:
            start, end = max(0, size - int(last or 0)), size - 1
        if start <= end:
            return start, end
    raise HTTPException(
        416, "Range not satisfiable", headers={"Content-Range": f"bytes */{size}"},
    )


@router.get(
    path + "/{source_id}/file",
    response_class=Response,
    responses={
        200: {"content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}},
        206: {"description": "Requested byte range"},
        416: {"description": "Range not satisfiable"},
    },
)
async def get_knowledge_file(
    source_id: uuid.UUID,
    byte_range: str | None = Header(default=None, alias="Range"),
    access: StudioAccess = Depends(studio_access),
    db: AsyncSession = Depends(get_db),
):
    source = await find_source(db, access[0].id, source_id)
    file = source.file
    if not file:
        raise HTTPException(404, "Knowledge file not found")

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(file.filename, safe='')}",
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
    }
    value = KnowledgeFile.data
    code = 200
    if byte_range is not None:
        start, end = file_range(byte_range, file.size_bytes)
        value = func.substr(value, start + 1, end - start + 1)
        headers["Content-Range"] = f"bytes {start}-{end}/{file.size_bytes}"
        code = 206
    data = await db.scalar(select(value).where(KnowledgeFile.source_id == source.id))
    if data is None:
        raise HTTPException(404, "Knowledge file not found")
    return Response(data, status_code=code, headers=headers, media_type=file.media_type)


@router.post("/ai/ask", response_model=AiAskResponse)
async def ask_ai(
    payload: AiAskRequest, user: User = Depends(current_user), db: AsyncSession = Depends(get_db),
):
    organization, membership = await organization_access(payload.organization_id, user, db)
    if membership.role not in STUDIO_ROLES:
        raise HTTPException(403, "Insufficient role")

    result = await db.execute(
        select(
            KnowledgeChunk,
            KnowledgeSource.title,
            KnowledgeSource.source_type,
            KnowledgeFile.source_id.is_not(None),
        )
        .join(KnowledgeSource, KnowledgeSource.id == KnowledgeChunk.source_id)
        .outerjoin(KnowledgeFile, KnowledgeFile.source_id == KnowledgeSource.id)
        .where(KnowledgeSource.organization_id == organization.id, KnowledgeSource.status == "indexed")
        .order_by(KnowledgeSource.created_at.desc(), KnowledgeSource.id.desc(), KnowledgeChunk.chunk_index)
    )

    words = set(re.findall(r"[\w-]{3,}", payload.question.lower()))
    matches = []
    for row in result.all():
        chunk, title, source_type, has_file = row
        terms = set(re.findall(r"[\w-]{3,}", f"{title}\n{chunk.content}".lower()))
        score = len(words & terms)
        if score:
            matches.append((score, chunk, title, source_type, has_file))
    matches.sort(key=lambda match: match[0], reverse=True)

    citations = []
    answers = []
    prefix = get_settings().api_v1_prefix
    for _, chunk, title, source_type, has_file in matches[:payload.limit]:
        citations.append(AiCitation(
            source_id=chunk.source_id, title=title, chunk_id=chunk.id,
            chunk_index=chunk.chunk_index, source_type=source_type,
            file_url=(f"{prefix}{path}/{chunk.source_id}/file?organization_id={organization.id}"
                      if has_file else None),
        ))
        answers.append(f"[{title}] {chunk.content}")
    return AiAskResponse(
        answer="\n\n".join(answers) or "В базе знаний нет достаточно релевантных материалов для ответа.",
        citations=citations, grounded=bool(citations),
    )
