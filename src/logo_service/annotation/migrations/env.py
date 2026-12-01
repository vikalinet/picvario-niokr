"""Окружение Alembic для базы собственного набора.

Сервис вызывает миграции сам при первом подключении (db.migrate) и передаёт
готовое соединение. При запуске из командной строки адрес берётся из
LOGO_DATABASE_URL:

    LOGO_DATABASE_URL=postgresql+psycopg://... \\
        alembic -c src/logo_service/annotation/migrations/alembic.ini upgrade head
"""

from __future__ import annotations

import os

from alembic import context
from sqlalchemy import create_engine

from logo_service.annotation.db import metadata

config = context.config
target_metadata = metadata


def run(connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        # SQLite не умеет менять колонки на месте — Alembic пересобирает таблицу.
        render_as_batch=connection.dialect.name == "sqlite",
    )
    with context.begin_transaction():
        context.run_migrations()


connection = config.attributes.get("connection")
if connection is not None:
    run(connection)
else:
    url = os.environ.get("LOGO_DATABASE_URL")
    if not url:
        raise SystemExit("Задайте LOGO_DATABASE_URL — адрес базы набора")
    with create_engine(url).begin() as own_connection:
        run(own_connection)
