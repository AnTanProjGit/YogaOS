import os
import uuid
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import AnyHttpUrl, SecretStr
from sqlalchemy import insert, select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app import max_worker
from app.core.config import get_settings
from app.core.db import get_db
from app.embeddings import EMBEDDING_DIMENSIONS
from app.main import app
from app.models import (
    Booking,
    KnowledgeChunkEmbedding,
    MaxInbox,
    MaxReminder,
    Membership,
    Role,
    Schedule,
    Student,
    StudentHealth,
)


@pytest.fixture
async def tutor_api(monkeypatch):
    database_url = os.environ.get("YOGAOS_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set YOGAOS_TEST_DATABASE_URL to a migrated PostgreSQL test database")
    monkeypatch.setattr(get_settings(), "embedding_url", None)
    monkeypatch.setattr(get_settings(), "ollama_url", None)

    engine = create_async_engine(database_url)
    try:
        async with engine.connect() as connection, connection.begin() as transaction:
            sessions = async_sessionmaker(
                connection, expire_on_commit=False, join_transaction_mode="create_savepoint",
            )

            async def test_db():
                async with sessions() as session:
                    yield session

            app.dependency_overrides[get_db] = test_db
            try:
                async with AsyncClient(
                    transport=ASGITransport(app=app),
                    base_url=f"http://testserver{get_settings().api_v1_prefix}/",
                ) as client:
                    yield client, connection
            finally:
                app.dependency_overrides.pop(get_db)
                await transaction.rollback()
    finally:
        await engine.dispose()


async def register(client, name):
    credentials = {"email": f"{name}-{uuid.uuid4().hex}@example.com", "password": "test-password"}
    response = await client.post("auth/register", json={**credentials, "full_name": name})
    assert response.status_code == 201
    return credentials, {"Authorization": f"Bearer {response.json()['access_token']}"}


async def create_studio(client, headers):
    response = await client.post(
        "organizations", headers=headers, json={"name": "Тестовая студия", "slug": uuid.uuid4().hex},
    )
    assert response.status_code == 201
    return response.json()["id"]


async def test_history_preserves_results_and_is_personal_to_the_studio(tutor_api):
    client, connection = tutor_api
    credentials, owner = await register(client, "Владелец")
    studio_id = await create_studio(client, owner)
    other_studio_id = await create_studio(client, owner)
    scope = {"organization_id": studio_id}
    history = "ai/requests"

    assert (await client.get(history, params=scope, headers=owner)).json() == {
        "items": [], "next_before": None,
    }
    source = await client.post(
        "knowledge/sources", headers=owner, params=scope,
        json={"title": "Дыхание", "content": "Диафрагма участвует в дыхании."},
    )
    assert source.status_code == 201
    source_path = f"knowledge/sources/{source.json()['id']}"
    assert (await client.post(f"{source_path}/index", headers=owner, params=scope)).status_code == 200

    results = {}
    for question in ("Что делает диафрагма?", "квендарф"):
        response = await client.post("ai/ask", headers=owner, json={**scope, "question": question})
        assert response.status_code == 200
        results[question] = response.json()
    assert results["Что делает диафрагма?"]["citations"][0]["indexed_at"]
    assert results["квендарф"]["grounded"] is False

    assert (await client.patch(
        f"{source_path}/context", headers=owner, params=scope, json={"context": "Новое описание."},
    )).status_code == 200
    assert (await client.post("auth/logout", headers=owner)).status_code == 204
    login = await client.post("auth/login", json=credentials)
    assert login.status_code == 200
    owner = {"Authorization": f"Bearer {login.json()['access_token']}"}

    first = await client.get(history, params={**scope, "limit": 1}, headers=owner)
    assert first.status_code == 200
    assert first.headers["cache-control"] == "private, no-store"
    page = first.json()
    assert page["next_before"] == page["items"][0]["id"]
    second = await client.get(
        history, params={**scope, "limit": 1, "before": page["next_before"]}, headers=owner,
    )
    assert second.status_code == 200
    assert second.json()["next_before"] is None
    items = page["items"] + second.json()["items"]
    assert {item["question"] for item in items} == results.keys()
    for item in items:
        assert "result" not in item
        saved = await client.get(f"{history}/{item['id']}", params=scope, headers=owner)
        assert saved.status_code == 200
        assert saved.json() == {**item, "result": results[item["question"]]}

    detail = f"{history}/{items[0]['id']}"
    other_scope = {"organization_id": other_studio_id}
    empty_page = await client.get(history, params=other_scope, headers=owner)
    assert empty_page.json() == {"items": [], "next_before": None}
    assert (await client.get(detail, params=other_scope, headers=owner)).status_code == 404

    _, colleague = await register(client, "Преподаватель")
    assert (await client.get(detail, params=scope, headers=colleague)).status_code == 404
    me = await client.get("me", headers=colleague)
    colleague_id = uuid.UUID(me.json()["id"])
    await connection.execute(insert(Membership).values(
        user_id=colleague_id, organization_id=uuid.UUID(studio_id), role=Role.teacher,
    ))
    empty_page = await client.get(history, params=scope, headers=colleague)
    assert empty_page.json() == {"items": [], "next_before": None}
    assert (await client.get(detail, params=scope, headers=colleague)).status_code == 404
    cursor_scope = {**scope, "before": items[0]["id"]}
    assert (await client.get(history, params=cursor_scope, headers=colleague)).status_code == 404

    await connection.execute(update(Membership).where(Membership.user_id == colleague_id).values(role=Role.student))
    assert (await client.get(history, params=scope, headers=colleague)).status_code == 403


async def test_hybrid_search_indexes_existing_and_new_sources_in_their_studio(tutor_api, monkeypatch):
    client, connection = tutor_api
    _, owner = await register(client, "Владелец")
    studio_id = await create_studio(client, owner)
    other_studio_id = await create_studio(client, owner)
    scope = {"organization_id": studio_id}
    other_scope = {"organization_id": other_studio_id}

    async def upload(title, text, params):
        response = await client.post(
            "knowledge/sources/upload", headers=owner, params=params,
            data={"title": title}, files={"file": ("source.txt", text.encode(), "text/plain")},
        )
        assert response.status_code == 201
        assert response.json()["status"] == "indexed"
        return response.json()["id"]

    async def ask(question, params=scope):
        response = await client.post("ai/ask", headers=owner, json={**params, "question": question})
        assert response.status_code == 200
        return response.json()

    source_id = await upload("Практика", "Диафрагма опускается на вдохе.", scope)
    source_path = f"knowledge/sources/{source_id}"
    original = await ask("диафрагма")
    old_chunk_id = original["citations"][0]["chunk_id"]
    assert (await ask("Как работает брюшное дыхание?"))["grounded"] is False

    provider_down = False
    original_post = AsyncClient.post

    async def post(self, url, **kwargs):
        if self.base_url.host != "ollama.test":
            return await original_post(self, url, **kwargs)
        assert url == "/api/embed"
        assert kwargs["json"]["model"] == "bge-m3"
        request = httpx.Request("POST", "http://ollama.test/api/embed")
        if provider_down:
            return httpx.Response(503, request=request)
        vectors = []
        for text in kwargs["json"]["input"]:
            related = any(word in text.lower() for word in ("диафрагма", "брюшное"))
            vector = [0.0] * EMBEDDING_DIMENSIONS
            vector[0 if related else 1] = 1.0
            vectors.append(vector)
        return httpx.Response(200, json={"embeddings": vectors}, request=request)

    monkeypatch.setattr(AsyncClient, "post", post)
    monkeypatch.setattr(get_settings(), "embedding_url", AnyHttpUrl("http://ollama.test"))
    other_id = await upload("Другая студия", "Диафрагма находится под лёгкими.", other_scope)
    text_id = await upload("Баланс", "Врикшасана тренирует равновесие.", scope)
    assert (await ask("Как работает брюшное дыхание?"))["grounded"] is False
    other_result = await ask("Как работает брюшное дыхание?", other_scope)
    assert [citation["source_id"] for citation in other_result["citations"]] == [other_id]

    response = await client.post(f"{source_path}/index", headers=owner, params=scope)
    assert response.status_code == 200
    semantic = await ask("Как работает брюшное дыхание?")
    assert [citation["chunk_id"] for citation in semantic["citations"]] == [old_chunk_id]
    both = await ask("диафрагма")
    assert [citation["chunk_id"] for citation in both["citations"]] == [old_chunk_id]
    mixed = await ask("Врикшасана и брюшное дыхание")
    assert {citation["source_id"] for citation in mixed["citations"]} == {source_id, text_id}

    models = await client.get("studio/ai-models", params=scope, headers=owner)
    if models.json()["faiss_available"]:
        config = (await client.get("studio/settings", params=scope, headers=owner)).json()["config"]
        configured = await client.put(
            "studio/settings", params=scope, headers=owner,
            json={"version": 0, "config": {**config, "search_backend": "faiss"}},
        )
        assert configured.status_code == 200
        assert [citation["chunk_id"] for citation in (await ask("Как работает брюшное дыхание?"))[
            "citations"
        ]] == [old_chunk_id]

    provider_down = True
    response = await client.patch(
        f"{source_path}/context", headers=owner, params=scope, json={"context": "Новое описание."},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "indexed"
    fallback = await ask("диафрагма")
    assert fallback["citations"][0]["source_id"] == source_id
    assert fallback["citations"][0]["chunk_id"] != old_chunk_id
    assert (await ask("Как работает брюшное дыхание?"))["grounded"] is False
    assert await connection.scalar(select(KnowledgeChunkEmbedding.chunk_id).where(
        KnowledgeChunkEmbedding.chunk_id == uuid.UUID(old_chunk_id),
    )) is None


async def test_studio_llm_selection_and_usage_limit(tutor_api, monkeypatch):
    client, _ = tutor_api
    _, owner = await register(client, "Владелец")
    scope = {"organization_id": await create_studio(client, owner)}
    settings_path = "studio/settings"
    monkeypatch.setattr(get_settings(), "ollama_url", AnyHttpUrl("http://ollama.test"))
    original_get = AsyncClient.get
    original_post = AsyncClient.post
    generated_requests = []

    async def get(self, url, **kwargs):
        if self.base_url.host != "ollama.test":
            return await original_get(self, url, **kwargs)
        assert url == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "bge-m3:latest"}, {"name": "qwen2.5:1.5b"}]},
                              request=httpx.Request("GET", "http://ollama.test/api/tags"))

    async def post(self, url, **kwargs):
        if self.base_url.host != "ollama.test":
            return await original_post(self, url, **kwargs)
        request = httpx.Request("POST", f"http://ollama.test{url}")
        if url == "/api/embed":
            return httpx.Response(503, request=request)
        generated_requests.append(kwargs["json"])
        return httpx.Response(200, request=request, json={
            "message": {"content": "Краткий ответ [1]."}, "prompt_eval_count": 110, "eval_count": 20,
        })

    monkeypatch.setattr(AsyncClient, "get", get)
    monkeypatch.setattr(AsyncClient, "post", post)
    model_list = await client.get("studio/ai-models", headers=owner, params=scope)
    assert model_list.json()["models"] == ["qwen2.5:1.5b"]
    response = await client.put(settings_path, headers=owner, params=scope, json={"version": 0, "config": {
        "search_backend": "keywords", "llm_provider": "ollama", "llm_model": "qwen2.5:1.5b",
        "agent": "summary", "monthly_token_limit": 4096,
    }})
    assert response.status_code == 200, response.text
    assert response.json()["version"] == 1
    stale = await client.put(settings_path, headers=owner, params=scope, json={"version": 0, "config": {}})
    assert stale.status_code == 409

    uploaded = await client.post("knowledge/sources/upload", headers=owner, params=scope,
                                 files={"file": ("note.txt", "Равновесие улучшается с практикой.".encode())})
    assert uploaded.status_code == 201
    first = await client.post("ai/ask", headers=owner, json={**scope, "question": "равновесие"})
    assert first.json()["generation_status"] == "generated"
    assert first.json()["answer"] == "Краткий ответ [1]."
    assert len(first.json()["citations"]) >= 1
    request, = generated_requests
    assert request["model"] == "qwen2.5:1.5b"
    assert request["messages"][0]["content"].startswith("Дай краткую выжимку")

    second = await client.post("ai/ask", headers=owner, json={**scope, "question": "равновесие"})
    assert second.json()["generation_status"] == "limit"
    assert second.json()["grounded"] is True
    assert len(generated_requests) == 1
    latest = await client.get(settings_path, headers=owner, params=scope)
    assert latest.json()["usage"] == {"input_tokens": 110, "output_tokens": 20, "requests": 1}


async def test_health_consent_audit_and_exercise_restrictions(tutor_api):
    client, connection = tutor_api
    _, owner = await register(client, "Владелец")
    _, teacher = await register(client, "Преподаватель")
    studio_id = await create_studio(client, owner)
    scope = {"organization_id": studio_id}
    other_scope = {"organization_id": await create_studio(client, owner)}
    teacher_id = uuid.UUID((await client.get("me", headers=teacher)).json()["id"])
    await connection.execute(insert(Membership).values(
        user_id=teacher_id, organization_id=uuid.UUID(studio_id), role=Role.teacher,
    ))
    response = await client.post("students", headers=owner, params=scope, json={"full_name": "Ученик Тест"})
    assert response.status_code == 201
    student_path = f"students/{response.json()['id']}"
    health = f"{student_path}/health"
    exercise, alternative, unrelated = (str(uuid.uuid4()) for _ in range(3))
    catalog = [
        {"id": exercise, "title": "Вариант А", "group": "тест", "intensity": "high", "tags": ["метка-а"]},
        {"id": alternative, "title": "Вариант Б", "group": "тест", "intensity": "low", "tags": ["метка-б"]},
        {"id": unrelated, "title": "Другой", "group": "иная", "intensity": "low", "tags": ["метка-б"]},
    ]
    settings_path = "studio/settings"
    assert (await client.get(settings_path, headers=teacher, params=scope)).status_code == 403
    configured = await client.put(settings_path, headers=owner, params=scope,
                                  json={"version": 0, "config": {"exercises": catalog}})
    assert configured.status_code == 200
    assert (await client.get(health, headers=teacher, params=scope)).status_code == 403

    async def check(headers=owner):
        response = await client.post(f"{health}/check", headers=headers, params=scope,
                                     json={"exercise_ids": [exercise, alternative]})
        assert response.status_code == 200, response.text
        return response.json()

    assert [row["status"] for row in await check()] == ["blocked", "blocked"]
    profile = {"conditions": ["Чувствительные сведения"], "review_level": "adapted",
               "max_intensity": "low", "blocked_tags": ["Метка-А"]}
    rejected = await client.put(health, params=scope, headers=owner, json={**profile, "consent": False})
    assert rejected.status_code == 422
    saved = await client.put(health, params=scope, headers=owner, json={**profile, "consent": True})
    assert saved.status_code == 200
    revision = saved.json()["version"]
    assert saved.headers["cache-control"] == "private, no-store"
    blocked, allowed = await check()
    assert blocked["status"] == "blocked"
    assert [match["id"] for match in blocked["alternatives"]] == [alternative]
    assert allowed["status"] == "no_conflict"
    assert (await client.get(health, params=other_scope, headers=owner)).status_code == 404
    assert "Чувствительные сведения" not in (await client.get(student_path, params=scope, headers=owner)).text

    configured = await client.put(settings_path, headers=owner, params=scope,
                                  json={"version": 1, "config": {
                                      "exercises": catalog, "teacher_health_access": True,
                                  }})
    assert configured.status_code == 200
    read = await client.get(health, params=scope, headers=teacher)
    assert read.json()["profile"]["conditions"] == []
    assert read.json()["profile"]["blocked_tags"] == ["метка-а"]
    assert (await client.put(health, params=scope, headers=teacher, json={
        **profile, "version": revision, "consent": True,
    })).status_code == 403
    assert (await check(teacher))[0]["status"] == "blocked"
    assert (await client.get(f"{health}/audit", params=scope, headers=teacher)).status_code == 403
    withdrawn = await client.delete(health, params={**scope, "version": revision}, headers=owner)
    assert withdrawn.status_code == 204
    assert (await client.get(health, params=scope, headers=owner)).json()["profile"] is None
    assert [row["status"] for row in await check()] == ["blocked", "blocked"]
    log = await client.get(f"{health}/audit", params=scope, headers=owner)
    assert {"read", "save", "check", "withdraw"} <= {entry["action"] for entry in log.json()}
    assert "Чувствительные сведения" not in log.text


async def test_class_assignment_checks_current_profile_and_preserves_saved_version(tutor_api):
    client, connection = tutor_api
    _, owner = await register(client, "Владелец")
    _, teacher = await register(client, "Преподаватель")
    studio_id = await create_studio(client, owner)
    scope = {"organization_id": studio_id}
    other_scope = {"organization_id": await create_studio(client, owner)}
    teacher_id = uuid.UUID((await client.get("me", headers=teacher)).json()["id"])
    await connection.execute(insert(Membership).values(
        user_id=teacher_id, organization_id=uuid.UUID(studio_id), role=Role.teacher,
    ))

    limited, alternative = (str(uuid.uuid4()) for _ in range(2))
    legacy = {"id": limited, "title": "Сложный вариант", "group": "баланс",
              "tags": ["нагрузка"], "intensity": "high"}
    settings = await client.put("studio/settings", headers=owner, params=scope, json={
        "version": 0, "config": {"exercises": [legacy]},
    })
    assert settings.status_code == 200
    current = await client.get(f"asanas/{limited}", headers=teacher, params=scope)
    assert current.json()["exercise"]["kind"] == "asana"
    edited = await client.put(f"asanas/{limited}", headers=owner, params=scope, json={
        "version": 1, "exercise": {**legacy, "sanskrit_name": "Test Sanskrit", "level": "advanced"},
    })
    assert edited.status_code == 200
    simpler = {"id": alternative, "title": "Спокойный вариант", "group": "баланс",
               "tags": ["опора"], "intensity": "low", "technique": "Описание преподавателя"}
    assert (await client.post("asanas", headers=teacher, params=scope, json={
        "version": 2, "exercise": simpler,
    })).status_code == 403
    added = await client.post("asanas", headers=owner, params=scope, json={
        "version": 2, "exercise": simpler,
    })
    assert added.status_code == 201
    assert [item["id"] for item in added.json()["alternatives"]] == [limited]
    search = await client.get("asanas", headers=teacher, params={
        **scope, "q": "sanskrit", "level": "advanced",
    })
    assert [item["id"] for item in search.json()["items"]] == [limited]

    student = await client.post("students", headers=owner, params=scope, json={"full_name": "Ученик Тест"})
    student_id = student.json()["id"]
    student_path = f"students/{student_id}"
    health = f"{student_path}/health"
    block_id = str(uuid.uuid4())
    second_block_id = str(uuid.uuid4())
    blocks = [{"id": block_id, "exercise_id": limited, "minutes": 15},
              {"id": second_block_id, "exercise_id": limited, "minutes": 45}]
    template = {"title": "Шаблон баланса", "target_minutes": 60, "is_template": True, "blocks": blocks}
    response = await client.post("classes", headers=teacher, params=scope, json=template)
    assert response.status_code == 201, response.text
    templates = await client.get("classes", headers=teacher, params={**scope, "is_template": True})
    assert [item["id"] for item in templates.json()["items"]] == [response.json()["id"]]
    draft = {**template, "title": "План баланса", "is_template": False}
    response = await client.post("classes", headers=teacher, params=scope, json=draft)
    assert response.status_code == 201
    class_path = f"classes/{response.json()['id']}"
    payload = {"student_id": student_id, "version": 1}
    assert (await client.get(class_path, headers=owner, params=other_scope)).status_code == 404
    assert (await client.post(f"{class_path}/safety-check", headers=teacher, params=scope, json=payload)).status_code == 403
    denied = await client.post(f"{class_path}/assignments", headers=owner, params=scope, json=payload)
    assert denied.status_code == 409
    assert "Согласие" in denied.json()["checks"][0]["reasons"][0]

    profile = await client.put(health, headers=owner, params=scope, json={
        "consent": True, "review_level": "adapted", "max_intensity": "low", "blocked_tags": ["нагрузка"],
    })
    assert profile.status_code == 200
    blocked = await client.post(f"{class_path}/assignments", headers=owner, params=scope, json=payload)
    assert blocked.status_code == 409
    checks = blocked.json()["checks"]
    assert [check["block_id"] for check in checks] == [block_id, second_block_id]
    assert all(check["status"] == "blocked" for check in checks)
    assert [item["id"] for item in checks[0]["alternatives"]] == [alternative]
    assigned = f"{student_path}/class-assignments"
    assert (await client.get(assigned, headers=owner, params=scope)).json()["items"] == []

    updated = {**draft, "version": 1, "blocks": [
        {**block, "exercise_id": alternative} for block in reversed(blocks)
    ]}
    saved = await client.put(class_path, headers=teacher, params=scope, json=updated)
    assert saved.status_code == 200 and saved.json()["version"] == 2
    assert (await client.put(class_path, headers=teacher, params=scope, json=updated)).status_code == 409
    assert (await client.post(f"{class_path}/assignments", headers=owner, params=scope, json=payload)).status_code == 409
    request = {**payload, "version": 2}
    actual = await client.post(f"{class_path}/assignments", headers=owner, params=scope, json=request)
    assert actual.status_code == 201
    assignment_id = actual.json()["id"]
    again = await client.post(f"{class_path}/assignments", headers=owner, params=scope, json=request)
    assert again.status_code == 200 and again.json()["id"] == assignment_id
    assert (await client.get(f"{assigned}/{assignment_id}", headers=owner, params=other_scope)).status_code == 404

    atlas_update = await client.put(f"asanas/{alternative}", headers=owner, params=scope, json={
        "version": 3, "exercise": {**simpler, "title": "Обновлённое упражнение"},
    })
    assert atlas_update.status_code == 200
    assert (await client.post(f"{class_path}/assignments", headers=owner, params=scope, json=request)).status_code == 409
    plan_edit = await client.put(class_path, headers=teacher, params=scope, json={
        **updated, "version": 2, "title": "Следующая версия",
    })
    assert plan_edit.status_code == 200
    old = await client.get(f"{assigned}/{assignment_id}", headers=teacher, params=scope)
    assert old.json()["title"] == "План баланса"
    assert old.json()["exercises"][0]["title"] == "Спокойный вариант"
    assert [block["id"] for block in old.json()["plan"]["blocks"]] == [second_block_id, block_id]
    exported = await client.get(f"{assigned}/{assignment_id}/export", headers=teacher, params=scope)
    assert exported.status_code == 200
    assert "План баланса" in exported.text and "версия 2" in exported.text
    assert "00–45 мин · Спокойный вариант" in exported.text
    assert "45–60 мин · Спокойный вариант" in exported.text
    assert "Обновлённое упражнение" not in exported.text

    revoked = await client.delete(health, headers=owner, params={**scope, "version": profile.json()["version"]})
    assert revoked.status_code == 204
    latest = await client.post(f"{class_path}/assignments", headers=owner, params=scope, json={**request, "version": 3})
    assert latest.status_code == 409 and latest.json()["checks"][0]["status"] == "blocked"


async def test_class_draft_validates_catalog_and_exports_saved_timing(tutor_api, monkeypatch):
    client, _ = tutor_api
    _, owner = await register(client, "Владелец")
    studio_id = await create_studio(client, owner)
    scope = {"organization_id": studio_id}
    other_scope = {"organization_id": await create_studio(client, owner)}
    draft = {"title": "План баланса", "objective": "баланс", "target_minutes": 60}
    disabled = await client.post("classes/generate-draft", headers=owner, params=scope, json=draft)
    assert disabled.status_code == 422
    assert disabled.json()["detail"] == "Enable Ollama in studio settings"

    monkeypatch.setattr(get_settings(), "ollama_url", AnyHttpUrl("http://ollama.test"))
    original_get = AsyncClient.get
    original_post = AsyncClient.post
    exercise_id, advanced_id = (str(uuid.uuid4()) for _ in range(2))
    reply = '{"blocks":[{"exercise":1,"minutes":2},{"exercise":1,"minutes":4}]}'
    calls = []

    async def get(self, url, **kwargs):
        if self.base_url.host != "ollama.test":
            return await original_get(self, url, **kwargs)
        return httpx.Response(200, json={"models": [{"name": "qwen2.5:1.5b"}]},
                              request=httpx.Request("GET", "http://ollama.test/api/tags"))

    async def post(self, url, **kwargs):
        if self.base_url.host != "ollama.test":
            return await original_post(self, url, **kwargs)
        assert url == "/api/chat"
        calls.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", "http://ollama.test/api/chat"), json={
            "message": {"content": reply}, "prompt_eval_count": 200, "eval_count": 30,
        })

    monkeypatch.setattr(AsyncClient, "get", get)
    monkeypatch.setattr(AsyncClient, "post", post)
    settings_path = "studio/settings"
    saved_settings = await client.put(settings_path, headers=owner, params=scope, json={
        "version": 0, "config": {
            "llm_provider": "ollama", "llm_model": "qwen2.5:1.5b",
            "exercises": [
                {"id": exercise_id, "title": "Упражнение с опорой", "group": "баланс",
                 "intensity": "low", "tags": ["опора"]},
                {"id": advanced_id, "title": "Сложный вариант", "group": "баланс",
                 "intensity": "high", "tags": ["нагрузка"], "level": "advanced"},
            ],
        },
    })
    assert saved_settings.status_code == 200
    response = await client.post("classes/generate-draft", headers=owner, params=scope, json=draft)
    assert response.status_code == 200, response.text
    blocks = response.json()["blocks"]
    assert [item["exercise_id"] for item in blocks] == [exercise_id, exercise_id]
    assert [item["minutes"] for item in blocks] == [20, 40]
    assert "Сложный вариант" not in calls[0]["messages"][1]["content"]
    assert calls[0]["format"]["$defs"]["SuggestedBlock"]["properties"]["exercise"]["maximum"] == 1
    assert (await client.get("classes", headers=owner, params=scope)).json()["items"] == []

    created = await client.post("classes", headers=owner, params=scope,
                                json={**draft, "blocks": blocks, "is_template": True})
    assert created.status_code == 201
    path = f"classes/{created.json()['id']}"
    reply = '{"blocks":[{"exercise":2,"minutes":60}]}'
    invalid = await client.post(f"{path}/generate-draft", headers=owner, params=scope, json=draft)
    assert invalid.status_code == 502
    usage = (await client.get(settings_path, headers=owner, params=scope)).json()["usage"]
    assert usage == {"input_tokens": 400, "output_tokens": 60, "requests": 2}
    assert (await client.get(path, headers=owner, params=scope)).json()["blocks"] == blocks
    assert (await client.post(f"{path}/generate-draft", headers=owner, params=other_scope, json=draft)).status_code == 404

    exported = await client.get(f"{path}/export", headers=owner, params={**scope, "version": 1})
    assert exported.status_code == 200
    assert exported.headers["content-disposition"].endswith('-v1.txt"')
    assert "Шаблон · версия 1" in exported.text
    assert "00–20 мин · Упражнение с опорой" in exported.text
    assert "20–60 мин · Упражнение с опорой" in exported.text
    assert (await client.get(f"{path}/export", headers=owner, params={**scope, "version": 2})).status_code == 409


async def test_schedule_rechecks_waitlist_and_records_attendance(tutor_api):
    client, connection = tutor_api
    _, owner = await register(client, "Владелец")
    _, teacher = await register(client, "Преподаватель")
    scope = {"organization_id": await create_studio(client, owner)}
    other_scope = {"organization_id": await create_studio(client, owner)}
    teacher_id = uuid.UUID((await client.get("me", headers=teacher)).json()["id"])
    owner_id = (await client.get("me", headers=owner)).json()["id"]
    await connection.execute(insert(Membership).values(
        user_id=teacher_id, organization_id=uuid.UUID(scope["organization_id"]), role=Role.teacher,
    ))
    exercise_id = str(uuid.uuid4())
    settings = await client.put("studio/settings", headers=owner, params=scope, json={"version": 0, "config": {
        "timezone": "Europe/Moscow",
        "exercises": [{"id": exercise_id, "title": "С опорой", "group": "баланс",
                       "intensity": "low", "tags": ["опора"]}],
    }})
    assert settings.status_code == 200
    plan = await client.post("classes", headers=teacher, params=scope, json={
        "title": "Баланс", "blocks": [{"id": str(uuid.uuid4()), "exercise_id": exercise_id, "minutes": 60}],
    })
    assert plan.status_code == 201
    plan_id = plan.json()["id"]
    tomorrow = (datetime.now(ZoneInfo("Europe/Moscow")) + timedelta(days=1)).date()
    start = datetime.combine(tomorrow, datetime.min.time()).replace(hour=10)
    body = {
        "id": str(uuid.uuid4()), "class_id": plan_id, "class_version": 1,
        "instructor_id": str(teacher_id), "room": "Зал А", "timezone": "Europe/Moscow",
        "starts_at": start.isoformat(), "ends_at": (start + timedelta(hours=1)).isoformat(), "capacity": 1,
    }
    created = await client.post("schedules", headers=owner, params=scope, json=body)
    assert created.status_code == 201, created.text
    schedule_id = created.json()["id"]
    path = f"schedules/{schedule_id}"
    repeat = await client.post("schedules", headers=owner, params=scope, json=body)
    assert repeat.status_code == 200 and repeat.json()["id"] == schedule_id
    assert (await client.post("schedules", headers=teacher, params=scope, json=body)).status_code == 403
    collision = await client.post("schedules", headers=owner, params=scope, json={
        **body, "id": str(uuid.uuid4()), "instructor_id": owner_id, "room": "зал  а",
    })
    assert collision.status_code == 409
    other = await client.post("schedules", headers=owner, params=scope, json={
        **body, "id": str(uuid.uuid4()), "instructor_id": owner_id, "room": "Зал Б",
        "waitlist_enabled": False,
    })
    assert other.status_code == 201
    assert (await client.get(path, headers=owner, params=other_scope)).status_code == 404
    week = await client.get("schedules", headers=teacher, params={**scope, "start": tomorrow.isoformat()})
    assert week.json()["timezone"] == "Europe/Moscow"
    assert len(week.json()["items"]) == 2
    detail = await client.get(path, headers=teacher, params=scope)
    assert detail.json()["class_version"] == 1
    assert detail.json()["plan"]["blocks"][0]["minutes"] == 60

    async def student(name, consent=True):
        created = await client.post("students", headers=owner, params=scope, json={"full_name": name})
        assert created.status_code == 201
        student_id = created.json()["id"]
        if not consent:
            return student_id, None
        profile = await client.put(f"students/{student_id}/health", headers=owner, params=scope, json={
            "consent": True, "review_level": "standard",
        })
        assert profile.status_code == 200
        return student_id, profile.json()["version"]

    async def book(student_id, endpoint=path):
        return await client.post(f"{endpoint}/book", headers=owner, params=scope, json={"student_id": student_id})

    first, _ = await student("Первый")
    queued, health_version = await student("Второй")
    next_student, _ = await student("Третий")
    no_consent, _ = await student("Без согласия", consent=False)
    denied = await book(no_consent)
    assert denied.status_code == 409 and denied.json()["detail"] == "Student practice restrictions block booking"
    confirmed = await book(first)
    assert confirmed.status_code == 201 and confirmed.json()["status"] == "confirmed"
    first_booking = confirmed.json()["id"]
    duplicate = await book(first)
    assert duplicate.status_code == 200 and duplicate.json()["id"] == first_booking
    overlap = await book(first, f"schedules/{other.json()['id']}")
    assert overlap.status_code == 409 and overlap.json()["detail"] == "Student already booked at this time"
    waiting = await book(queued)
    assert waiting.json()["position"] == 1
    waiting = await book(next_student)
    assert waiting.json()["position"] == 2
    next_booking = waiting.json()["id"]
    withdrawn = await client.delete(f"students/{queued}/health", headers=owner, params={
        **scope, "version": health_version,
    })
    assert withdrawn.status_code == 204
    cancelled = await client.post(f"bookings/{first_booking}/cancel", headers=owner, params=scope)
    assert cancelled.status_code == 204
    roster = await client.get(f"{path}/bookings", headers=teacher, params=scope)
    items = roster.json()["items"]
    assert [(item["student_id"], item["status"]) for item in items] == [
        (next_student, "confirmed"), (queued, "waitlisted"), (first, "cancelled"),
    ]

    attendance = f"attendance/{next_booking}"
    assert (await client.post(attendance, headers=teacher, params=scope,
                              json={"attendance": "present"})).status_code == 409
    now = datetime.now(UTC)
    await connection.execute(update(Schedule).where(Schedule.id == uuid.UUID(schedule_id)).values(
        starts_at=now - timedelta(minutes=5), ends_at=now + timedelta(minutes=55),
    ))
    marked = await client.post(attendance, headers=teacher, params=scope, json={"attendance": "present"})
    assert marked.status_code == 200 and marked.json()["attendance"] == "present"
    assert (await client.post(attendance, headers=teacher, params=other_scope,
                              json={"attendance": "present"})).status_code == 404
    assert (await client.post(f"{path}/cancel", headers=owner, params=scope)).status_code == 409
    other_cancel = await client.post(f"schedules/{other.json()['id']}/cancel", headers=owner, params=scope)
    assert other_cancel.status_code == 200 and other_cancel.json()["cancelled_at"]

    weekly_start = start + timedelta(days=2)
    weekly = {**body, "id": str(uuid.uuid4()), "room": "Зал серии",
              "starts_at": weekly_start.isoformat(), "ends_at": (weekly_start + timedelta(hours=1)).isoformat(),
              "occurrences": 3}
    series = await client.post("schedules", headers=owner, params=scope, json=weekly)
    assert series.status_code == 201 and series.json()["series_id"] == weekly["id"]
    repeated = await client.post("schedules", headers=owner, params=scope, json=weekly)
    assert repeated.status_code == 200
    later_start = weekly_start + timedelta(weeks=3)
    late_collision = await client.post("schedules", headers=owner, params=scope, json={
        **weekly, "id": str(uuid.uuid4()), "occurrences": 1,
        "starts_at": (later_start + timedelta(weeks=1)).isoformat(),
        "ends_at": (later_start + timedelta(weeks=1, hours=1)).isoformat(),
    })
    assert late_collision.status_code == 201
    failed_series = await client.post("schedules", headers=owner, params=scope, json={
        **weekly, "id": str(uuid.uuid4()), "occurrences": 2,
        "starts_at": later_start.isoformat(), "ends_at": (later_start + timedelta(hours=1)).isoformat(),
    })
    assert failed_series.status_code == 409
    day = await client.get("schedules", headers=owner, params={**scope, "start": later_start.date().isoformat(), "days": 1})
    assert day.json()["items"] == []
    upcoming = await client.get("schedules", headers=owner, params={
        **scope, "start": weekly_start.date().isoformat(), "days": 22,
    })
    occurrences = [entry for entry in upcoming.json()["items"] if entry["series_id"] == weekly["id"]]
    assert len(occurrences) == 3
    local_starts = [datetime.fromisoformat(item["starts_at"]).astimezone(ZoneInfo("Europe/Moscow")) for item in occurrences]
    assert [value.replace(tzinfo=None) for value in local_starts] == [
        weekly_start + timedelta(weeks=i) for i in range(3)
    ]
    cancelled_series = await client.post(f"schedules/{occurrences[1]['id']}/cancel", headers=owner, params={
        **scope, "future_series": True,
    })
    assert cancelled_series.status_code == 200
    statuses = []
    for item in occurrences:
        detail = await client.get(f"schedules/{item['id']}", headers=owner, params=scope)
        statuses.append(bool(detail.json()["cancelled_at"]))
    assert statuses == [False, True, True]


async def test_role_invitations_crm_anonymization_and_private_learner_portal(tutor_api):
    client, connection = tutor_api
    _, owner = await register(client, "Владелец")
    learner_login, learner = await register(client, "Ученик")
    instructor_login, instructor = await register(client, "Тренер")
    _, stranger = await register(client, "Посторонний")
    scope = {"organization_id": await create_studio(client, owner)}
    personal = {"full_name": "Личные данные", "email": learner_login["email"], "phone": "+71234567890",
                "notes": "Личная заметка"}
    created = await client.post("students", headers=owner, params=scope, json=personal)
    student_id = created.json()["id"]
    path = f"students/{student_id}"

    invite_endpoint = "studio/invitations"
    accept_endpoint = f"{invite_endpoint}/accept"
    staff_invite = await client.post(invite_endpoint, headers=owner, params=scope, json={
        "role": "teacher", "email": instructor_login["email"],
    })
    assert staff_invite.status_code == 201
    joined = await client.post(accept_endpoint, headers=instructor, json={"code": staff_invite.json()["code"]})
    assert joined.status_code == 200 and joined.json()["role"] == "teacher"
    masked = await client.get(path, headers=instructor, params=scope)
    assert masked.json()["full_name"].startswith("Ученик ")
    assert all(masked.json()[key] is None for key in ("email", "phone", "notes"))
    assert (await client.patch(path, headers=instructor, params=scope, json={"full_name": "Новое имя"})).status_code == 403
    assert (await client.post(f"{path}/anonymize", headers=instructor, params=scope)).status_code == 403
    assert (await client.get(f"organizations/{scope['organization_id']}/members", headers=instructor)).status_code == 403

    data = {"role": "student", "email": learner_login["email"], "student_id": student_id}
    old_invite = await client.post(invite_endpoint, headers=owner, params=scope, json=data)
    latest = await client.post(invite_endpoint, headers=owner, params=scope, json=data)
    code = latest.json()["code"]
    assert (await client.post(accept_endpoint, headers=learner, json={"code": old_invite.json()["code"]})).status_code == 404
    assert (await client.post(accept_endpoint, headers=stranger, json={"code": code})).status_code == 404
    joined = await client.post(accept_endpoint, headers=learner, json={"code": code})
    assert joined.status_code == 200 and joined.json()["role"] == "student"
    assert (await client.post(accept_endpoint, headers=learner, json={"code": code})).status_code == 404
    assert (await client.get("student/portal", headers=learner, params=scope)).json() == {"bookings": [], "recent": []}
    assert (await client.get(path, headers=learner, params=scope)).status_code == 403
    assert (await client.get("staff/chat/options", headers=learner, params=scope)).status_code == 403
    profile = await client.put(f"{path}/health", headers=owner, params=scope, json={
        "consent": True, "conditions": ["Чувствительные сведения"],
    })
    assert profile.status_code == 200
    anonymized = await client.post(f"{path}/anonymize", headers=owner, params=scope)
    assert anonymized.status_code == 200
    assert anonymized.json()["anonymized_at"]
    assert anonymized.json()["full_name"] == personal["full_name"]
    assert anonymized.json()["phone"] == personal["phone"]
    assert all(anonymized.json()[key] is None for key in ("email", "notes"))
    masked_after = await client.get(path, headers=instructor, params=scope)
    assert masked_after.json()["full_name"] == masked.json()["full_name"] and masked_after.json()["phone"] is None
    assert not anonymized.json()["is_active"] and not anonymized.json()["account_linked"]
    assert (await client.post(f"{path}/anonymize", headers=owner, params=scope)).json() == anonymized.json()
    assert (await client.patch(path, headers=owner, params=scope, json={"is_active": True})).status_code == 409
    assert (await client.get("student/portal", headers=learner, params=scope)).status_code == 404
    assert (await client.get("me", headers=learner)).status_code == 200
    assert await connection.scalar(select(StudentHealth.student_id).where(
        StudentHealth.student_id == uuid.UUID(student_id),
    )) is None
    assert await connection.scalar(select(Student.user_id).where(Student.id == uuid.UUID(student_id))) is None


async def test_students_receive_only_published_yoga_quotes_and_staff_choose_model(tutor_api, monkeypatch):
    client, _ = tutor_api
    _, owner = await register(client, "Владелец")
    learner_login, learner = await register(client, "Ученик")
    scope = {"organization_id": await create_studio(client, owner)}
    student = await client.post("students", headers=owner, params=scope, json={
        "full_name": "Ученик Тест", "email": learner_login["email"],
    })
    invite = await client.post("studio/invitations", headers=owner, params=scope, json={
        "email": learner_login["email"], "student_id": student.json()["id"], "role": "student",
    })
    assert (await client.post("studio/invitations/accept", headers=learner, json={
        "code": invite.json()["code"],
    })).status_code == 200

    original_get = AsyncClient.get
    original_post = AsyncClient.post
    monkeypatch.setattr(get_settings(), "ollama_url", AnyHttpUrl("http://ollama.test"))
    calls = []

    async def get(self, url, **kwargs):
        if self.base_url.host != "ollama.test":
            return await original_get(self, url, **kwargs)
        return httpx.Response(200, json={"models": [{"name": "qwen2.5:1.5b"}, {"name": "other:latest"}]},
                              request=httpx.Request("GET", "http://ollama.test/api/tags"))

    async def post(self, url, **kwargs):
        if self.base_url.host != "ollama.test":
            return await original_post(self, url, **kwargs)
        request = httpx.Request("POST", f"http://ollama.test{url}")
        if url == "/api/embed":
            return httpx.Response(503, request=request)
        data = kwargs["json"]
        calls.append(data)
        prompt = data["messages"][-1]["content"]
        if "format" in data:
            answer = '{"indices":[]}' if "рекламу" in prompt else '{"indices":[1]}'
        else:
            answer = "Помогу написать объявление для магазина."
        return httpx.Response(200, request=request, json={
            "message": {"content": answer}, "prompt_eval_count": 100, "eval_count": 20,
        })

    monkeypatch.setattr(AsyncClient, "get", get)
    monkeypatch.setattr(AsyncClient, "post", post)
    saved = await client.put("studio/settings", headers=owner, params=scope, json={
        "version": 0, "config": {"llm_provider": "ollama", "llm_model": "qwen2.5:1.5b", "search_backend": "keywords"},
    })
    assert saved.status_code == 200

    async def upload(title, text):
        result = await client.post("knowledge/sources/upload", headers=owner, params=scope, data={"title": title},
                                   files={"file": ("note.txt", text.encode(), "text/plain")})
        assert result.status_code == 201
        return result.json()

    public = await upload("Пранаяма", "Пранаяма относится к дыхательным практикам йоги.")
    private = await upload("Внутреннее", "Пранаяма. Внутренние персональные сведения.")
    publish = f"knowledge/sources/{public['id']}/student-publication"
    assert (await client.put(publish, headers=owner, params=scope, json={"visible": True})).status_code == 409
    assert (await client.put(publish, headers=owner, params=scope, json={
        "visible": True, "indexed_at": public["indexed_at"],
    })).status_code == 200
    assert (await client.get(f"knowledge/sources/{private['id']}", headers=learner, params=scope)).status_code == 403
    assert (await client.post("staff/chat", headers=learner, params=scope, json={
        "question": "Что угодно", "model": "other:latest",
    })).status_code == 403
    invalid = await client.post("student/chat", headers=learner, params=scope, json={
        "question": "Что такое пранаяма?", "model": "other:latest",
    })
    assert invalid.status_code == 422
    reply = await client.post("student/chat", headers=learner, params=scope, json={"question": "Что такое пранаяма?"})
    assert reply.status_code == 200
    assert [quote["source_id"] for quote in reply.json()["quotes"]] == [public["id"]]
    assert "персональные" not in calls[-1]["messages"][-1]["content"]
    other_topic = await client.post("student/chat", headers=learner, params=scope, json={
        "question": "Пранаяма: напиши рекламу магазина",
    })
    assert other_topic.json()["quotes"] == []
    staff = await client.post("staff/chat", headers=owner, params=scope, json={
        "question": "Напиши объявление для магазина", "model": "other:latest", "agent": "editor",
    })
    assert staff.status_code == 200
    assert "магазина" in staff.json()["answer"]
    assert calls[-1]["model"] == "other:latest" and "редактировать" in calls[-1]["messages"][0]["content"]

    edit = await client.patch(f"knowledge/sources/{public['id']}/context", headers=owner, params=scope,
                              json={"context": "Новая редакция"})
    assert edit.status_code == 200 and not edit.json()["student_visible"]
    without_sources = await client.post("student/chat", headers=learner, params=scope,
                                        json={"question": "Что такое пранаяма?"})
    assert without_sources.json()["quotes"] == []


async def test_max_link_bookings_payments_reminders_and_group_adaptation(tutor_api, monkeypatch):
    client, connection = tutor_api
    _, owner = await register(client, "Owner")
    learner_login, learner = await register(client, "Learner")
    scope = {"organization_id": await create_studio(client, owner)}
    instructor_id = (await client.get("me", headers=owner)).json()["id"]
    created = await client.post("students", headers=owner, params=scope, json={
        "full_name": "Личное имя", "email": learner_login["email"], "phone": "+71234567890",
    })
    assert created.status_code == 201
    student_id = created.json()["id"]
    invited = await client.post("studio/invitations", headers=owner, params=scope, json={
        "role": "student", "email": learner_login["email"], "student_id": student_id,
    })
    joined = await client.post("studio/invitations/accept", headers=learner, json={"code": invited.json()["code"]})
    assert joined.status_code == 200
    normal, gentle = (str(uuid.uuid4()) for _ in range(2))
    settings = await client.put("studio/settings", headers=owner, params=scope, json={"version": 0, "config": {
        "exercises": [
            {"id": normal, "title": "Обычная нагрузка", "group": "баланс", "intensity": "moderate", "tags": ["нагрузка"]},
            {"id": gentle, "title": "С опорой", "group": "баланс", "intensity": "low", "tags": ["опора"]},
        ],
    }})
    assert settings.status_code == 200
    profile = await client.put(f"students/{student_id}/health", headers=owner, params=scope, json={
        "consent": True, "review_level": "standard", "max_intensity": "high", "conditions": ["Личный диагноз"],
    })
    plan = await client.post("classes", headers=owner, params=scope, json={
        "title": "Баланс", "blocks": [{"id": str(uuid.uuid4()), "exercise_id": normal, "minutes": 60}],
    })
    start = datetime.now(ZoneInfo("Europe/Moscow")).replace(tzinfo=None, microsecond=0) + timedelta(days=3)
    schedule = await client.post("schedules", headers=owner, params=scope, json={
        "class_id": plan.json()["id"], "class_version": 1, "instructor_id": instructor_id,
        "room": "Зал А", "timezone": "Europe/Moscow", "starts_at": start.isoformat(),
        "ends_at": (start + timedelta(hours=1)).isoformat(), "capacity": 2,
    })
    assert schedule.status_code == 201
    schedule_id = schedule.json()["id"]
    enrolled = await client.post(f"schedules/{schedule_id}/book", headers=owner, params=scope, json={"student_id": student_id})
    assert enrolled.status_code == 201
    booking_id = enrolled.json()["id"]
    revised = await client.put(f"students/{student_id}/health", headers=owner, params=scope, json={
        "version": profile.json()["version"], "consent": True, "review_level": "adapted",
        "max_intensity": "low", "blocked_tags": ["нагрузка"], "conditions": ["Личный диагноз"],
    })
    assert revised.status_code == 200
    workspace = f"staff/groups/{schedule_id}"
    group = await client.get(workspace, headers=owner, params=scope)
    assert group.status_code == 200, group.text
    member = group.json()["members"][0]
    assert member["needs_review"] and member["warnings"]
    assert "Личное имя" not in group.text and "Личный диагноз" not in group.text
    assert member["proposed"][0]["exercise_id"] == gentle and member["proposed"][0]["intensity"] == "low"
    assert (await client.get(workspace, headers=learner, params=scope)).status_code == 403
    adapted = await client.put(f"{workspace}/adaptations/{booking_id}", headers=owner, params=scope)
    assert adapted.status_code == 200 and adapted.json()["members"][0]["applied"]
    assert (await client.get(workspace, headers=owner, params=scope)).json()["members"][0]["applied"]

    monkeypatch.setattr(get_settings(), "max_bot_token", SecretStr("fake-test-token"))
    monkeypatch.setattr(get_settings(), "max_webhook_secret", SecretStr("test-webhook-secret"))
    monkeypatch.setattr(max_worker, "SessionLocal", async_sessionmaker(
        connection, expire_on_commit=False, join_transaction_mode="create_savepoint",
    ))
    code = await client.post("max/account/code", headers=learner, params=scope)
    assert code.status_code == 200
    sent = []

    async def transport(request):
        sent.append((request.url.path, dict(request.url.params), request.content.decode()))
        return httpx.Response(200, json={"success": True})

    def message(mid, text, chat_type="dialog"):
        return {"update_type": "message_created", "timestamp": 1, "message": {
            "sender": {"user_id": 8675309, "first_name": "Имя MAX"},
            "recipient": {"chat_type": chat_type}, "body": {"mid": mid, "text": text},
        }}

    auth = {"X-Max-Bot-Api-Secret": "test-webhook-secret"}
    link_code = code.json()["code"]
    link_event = message("link", f"/link {link_code}")
    assert (await client.post("max/webhook", json=link_event)).status_code == 403
    assert (await client.post("max/webhook", headers=auth, json=message("group", "/week", "chat"))).status_code == 204
    for _ in range(2):
        assert (await client.post("max/webhook", headers=auth, json=link_event)).status_code == 204
    queued = (await connection.execute(select(MaxInbox.event))).scalars().all()
    assert len(queued) == 1 and link_code not in str(queued) and "Имя MAX" not in str(queued)

    async with AsyncClient(base_url="https://max.test", transport=httpx.MockTransport(transport)) as max_api:
        await max_worker.process_inbox(max_api)
        assert len(sent) == 1 and sent[0][1] == {"user_id": "8675309"}
        assert (await client.get("max/account", headers=learner, params=scope)).json()["linked"] is True
        assert (await connection.execute(select(MaxInbox.event))).scalars().all() == [None]
        await max_worker.send_reminders(max_api)
        await max_worker.send_reminders(max_api)
        assert len(sent) == 2 and "неделе" in sent[-1][2]
        callback = {"update_type": "message_callback", "callback": {
            "callback_id": "confirm-one", "payload": f"/confirm {booking_id}", "user": {"user_id": 8675309},
        }, "message": {"recipient": {"chat_type": "dialog"}}}
        assert (await client.post("max/webhook", headers=auth, json=callback)).status_code == 204
        await max_worker.process_inbox(max_api)
        assert sent[-1][0] == "/answers" and sent[-1][1] == {"callback_id": "confirm-one"}
        portal = (await client.get("student/portal", headers=learner, params=scope)).json()
        confirmed_at = portal["bookings"][0]["confirmed_at"]
        assert confirmed_at
        assert (await client.post(f"student/bookings/{booking_id}/confirm", headers=learner, params=scope)).json() == {
            "confirmed_at": confirmed_at,
        }
        assert (await client.post("max/webhook", headers=auth, json=message("pay", "/pay 750"))).status_code == 204
        await max_worker.process_inbox(max_api)
        payment = (await client.get("student/portal", headers=learner, params=scope)).json()["bookings"][0]["payment"]
        assert payment["amount_minor"] == 75000 and payment["status"] == "reported"
        verified = await client.put(f"bookings/{booking_id}/payment", headers=owner, params=scope,
                                    json={"amount_minor": 75000})
        assert verified.status_code == 200 and verified.json()["status"] == "paid"
        assert (await client.put(f"student/bookings/{booking_id}/payment", headers=learner, params=scope,
                                 json={"amount_minor": 1})).status_code == 409
        new_start = datetime.now(UTC) + timedelta(hours=6)
        await connection.execute(update(Schedule).where(Schedule.id == uuid.UUID(schedule_id)).values(
            starts_at=new_start, ends_at=new_start + timedelta(hours=1),
        ))
        await max_worker.send_reminders(max_api)
        await max_worker.send_reminders(max_api)
        assert sent[-1][0] == "/messages" and "24 часа" in sent[-1][2]
        windows = (await connection.execute(select(MaxReminder.hours))).scalars().all()
        assert sorted(windows) == [24, 168]

        staff_code = await client.post("max/account/code", headers=owner, params=scope)
        assert staff_code.status_code == 200
        staff_link = message("staff-link", f"/link {staff_code.json()['code']}")
        staff_link["message"]["sender"]["user_id"] = 8675310
        staff_group = message("staff-group", "/group")
        staff_group["message"]["sender"]["user_id"] = 8675310
        for event in (staff_link, staff_group):
            assert (await client.post("max/webhook", headers=auth, json=event)).status_code == 204
            await max_worker.process_inbox(max_api)
        assert sent[-1][1] == {"user_id": "8675310"}
        assert "Адаптация сохранена" in sent[-1][2] and "Личный диагноз" not in sent[-1][2]
        assert "Личное имя" not in sent[-1][2] and "71234567890" not in sent[-1][2]

    anonymized = await client.post(f"students/{student_id}/anonymize", headers=owner, params=scope)
    assert anonymized.json()["full_name"] == "Личное имя" and anonymized.json()["phone"] == "+71234567890"
    assert anonymized.json()["email"] is None
    booking = (await connection.execute(select(Booking.adapted_plan, Booking.status).where(
        Booking.id == uuid.UUID(booking_id),
    ))).one()
    assert booking.adapted_plan is None and booking.status == "cancelled"
    assert (await client.get("student/portal", headers=learner, params=scope)).status_code == 404
