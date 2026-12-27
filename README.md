# YogaOS

YogaOS работает на FastAPI и PostgreSQL. Веб-кабинет находится в `frontend-static/` и открывается по адресу `http://127.0.0.1:8000/`. FastAPI обслуживает интерфейс и API на одном порту.

## Запуск

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
docker compose up -d postgres
alembic upgrade head
uvicorn app.main:app --reload
```

Для Windows используйте `.venv\\Scripts\\activate` и `copy .env.example .env`.
Документация API будет доступна по адресу `http://localhost:8000/docs`.

## Веб-кабинет

После запуска Uvicorn откройте `http://127.0.0.1:8000/`. Отдельная сборка и сервер фронтенда не требуются. Каталог `frontend/` содержит ранний прототип на Next.js.

[Экраны, примеры API и сценарий приёмки первого среза](docs/frontend/README.md).

## Реализовано

- регистрация и вход по email с access и refresh токенами;
- создание организации, выбор по членству и просмотр участников;
- роли `owner`, `admin`, `teacher`, `student`;
- CRUD студентов с проверкой принадлежности организации;
- библиотека организации с загрузкой файлов, оригиналами в PostgreSQL и текстовым индексом;
- provider-independent RAG-поиск с цитатами источников;
- health-check приложения и базы данных;
- миграция PostgreSQL через Alembic.

## База знаний

После регистрации и создания организации используйте `organization_id` в query-параметрах:

- `POST /api/v1/knowledge/sources` — создать источник из введённого текста.
- `POST /api/v1/knowledge/sources/upload` — принять `multipart/form-data` с полями `file`, необязательными `title` и `context`. Индекс строится при загрузке.
- `GET /api/v1/knowledge/sources/{id}` — получить метаданные файла и статус обработки.
- `PATCH /api/v1/knowledge/sources/{id}/context` — добавить описание или расшифровку в поиск.
- `GET /api/v1/knowledge/sources/{id}/file` — скачать исходные байты, в том числе через заголовок `Range`.
- `POST /api/v1/ai/ask` — найти фрагменты и получить цитаты с адресами оригиналов. Здесь `organization_id` передаётся в теле запроса.

Поддерживаются TXT, Markdown, CSV, JSON, PDF, DOCX, PNG, JPEG, GIF, WebP, MP4, M4V, MOV и WebM до 32 МБ. Для PDF и DOCX извлекается текст, для изображений и видео поиск использует описание или расшифровку. То же поле можно заполнить для скана PDF без текстового слоя. В кабинете доступны просмотр изображений, проигрывание видео в форматах браузера и скачивание оригинала.

Доступ к файлам и цитатам проверяется по членству в студии. Файлы сохраняются вместе с записями библиотеки в постоянном томе PostgreSQL. `YOGAOS_POSTGRES_PORT` задаёт локальный порт контейнера, а `DATABASE_URL` использует тот же порт.

## Голосовой поиск

В «Репетиторе» нажмите «Голосом», разрешите браузеру доступ к микрофону и произнесите вопрос. Запись можно остановить кнопкой или дождаться ограничения в 20 секунд. Проверьте текст в поле вопроса и нажмите «Найти в материалах».

Сервер распознаёт русскую речь локально. `POST /api/v1/ai/transcribe?organization_id=<UUID>` принимает аудио в поле `audio` формы `multipart/form-data` и возвращает `{"text":"..."}`. Запись не добавляется в библиотеку и не сохраняется в базе.

Установите зависимости голосового поиска командой `pip install -e ".[voice]"`. Распакуйте русскую модель Vosk 0.22 в каталог `models/vosk-model-small-ru-0.22/` или задайте её путь через `VOICE_MODEL_PATH`. Браузеру для записи нужен localhost или HTTPS. [Модель Vosk](https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip) · [Копия Rhasspy](https://huggingface.co/rhasspy/vosk-models/resolve/8e5f85a35b402c35022b5af62c101dd6a06d0219/ru/vosk-model-small-ru-0.22.zip)
