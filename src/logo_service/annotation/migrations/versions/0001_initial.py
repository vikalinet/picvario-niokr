"""Первая версия схемы: партии, картинки, разметка, сортировка, журнал правок.

Revision ID: 0001
Revises:
Create Date: 2026-10-07
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

# Схема записана явно, а не берётся из db.metadata: миграция — снимок на дату,
# и последующие правки модели не должны менять уже применённую версию.
Json = sa.JSON().with_variant(JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "batches",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("created_at", sa.String(32), nullable=False),
        sa.Column("updated_at", sa.String(32)),
        sa.Column("licence", sa.String(32), nullable=False),
        sa.Column("note", sa.Text, nullable=False),
        sa.Column("archives", Json, nullable=False),
        sa.Column("loose_count", sa.Integer, nullable=False),
        sa.Column("accepted", sa.Integer, nullable=False),
        sa.Column("duplicates", sa.Integer, nullable=False),
        sa.Column("refused", sa.Integer, nullable=False),
    )
    op.create_table(
        "images",
        sa.Column("key", sa.String(32), primary_key=True),
        sa.Column("sha256", sa.String(64), nullable=False, unique=True),
        sa.Column("original_file", sa.Text, nullable=False),
        sa.Column("work_file", sa.Text),
        sa.Column("work_scale", sa.Float),
        sa.Column("original_name", sa.Text, nullable=False),
        sa.Column("licence", sa.String(32), nullable=False),
        sa.Column("note", sa.Text, nullable=False),
        sa.Column("width", sa.Integer, nullable=False),
        sa.Column("height", sa.Integer, nullable=False),
        sa.Column("split", sa.String(16), nullable=False),
        sa.Column("uploaded_at", sa.String(32), nullable=False),
        sa.Column("batch_id", sa.String(64)),
        sa.Column("trashed_at", sa.String(32)),
    )
    op.create_index("ix_images_licence", "images", ["licence"])
    op.create_index("ix_images_batch_id", "images", ["batch_id"])
    op.create_table(
        "annotations",
        sa.Column("key", sa.String(32), primary_key=True),
        sa.Column("width", sa.Integer, nullable=False),
        sa.Column("height", sa.Integer, nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("boxes", Json, nullable=False),
        sa.Column("updated_at", sa.String(32)),
        sa.Column("updated_by", sa.Text),
    )
    op.create_index("ix_annotations_status", "annotations", ["status"])
    op.create_table(
        "autosort",
        sa.Column("key", sa.String(32), primary_key=True),
        sa.Column("has_logo", sa.Boolean),
        sa.Column("score", sa.Float),
        sa.Column("areas", Json, nullable=False),
        sa.Column("sorted_at", sa.String(32)),
        sa.Column("error", sa.Text),
    )
    op.create_table(
        "pending_suggestions",
        sa.Column("key", sa.String(32), primary_key=True),
        sa.Column("at", sa.String(32), nullable=False),
        sa.Column("proposals", Json, nullable=False),
        sa.Column("setup", Json, nullable=False),
    )
    op.create_table(
        "correction_records",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("key", sa.String(32), nullable=False),
        sa.Column("at", sa.String(32), nullable=False),
        sa.Column("width", sa.Integer, nullable=False),
        sa.Column("height", sa.Integer, nullable=False),
        sa.Column("suggested", sa.Integer, nullable=False),
        sa.Column("confirmed", sa.Integer, nullable=False),
        sa.Column("counts", Json, nullable=False),
        sa.Column("setup", Json, nullable=False),
        sa.Column("discrepancies", Json, nullable=False),
    )
    op.create_index("ix_correction_records_key", "correction_records", ["key"])
    op.create_table(
        "deleted_images",
        sa.Column("key", sa.String(32), primary_key=True),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("original_name", sa.Text, nullable=False),
        sa.Column("licence", sa.String(32), nullable=False),
        sa.Column("batch_id", sa.String(64)),
        sa.Column("uploaded_at", sa.String(32), nullable=False),
        sa.Column("deleted_at", sa.String(32), nullable=False),
    )
    op.create_table(
        "settings",
        sa.Column("name", sa.String(64), primary_key=True),
        sa.Column("value", Json, nullable=False),
    )


def downgrade() -> None:
    for table in (
        "settings",
        "deleted_images",
        "correction_records",
        "pending_suggestions",
        "autosort",
        "annotations",
        "images",
        "batches",
    ):
        op.drop_table(table)
