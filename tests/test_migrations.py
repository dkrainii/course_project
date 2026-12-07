"""Alembic migrations (migrations/) must build exactly the schema that models.py describes."""
import click
import pytest
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import inspect, text

from app import BASELINE_REVISION, MIGRATIONS_DIR, _baseline_metadata, create_app, upgrade_schema
from conftest import TEST_DATABASE_URL
from models import db


@pytest.fixture
def bare_app(tmp_path):
    """An app whose database has no tables at all (not even alembic_version)."""
    app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": TEST_DATABASE_URL or f"sqlite:///{tmp_path / 'bare.db'}",
        "SCORE_MODEL_DIR": None,
        "PHOTO_MODEL_DIR": None,
    })
    with app.app_context():
        db.drop_all()
        with db.engine.begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS alembic_version"))
    yield app
    with app.app_context():
        db.session.remove()
        db.engine.dispose()


def _schema_diff():
    with db.engine.connect() as conn:
        return compare_metadata(MigrationContext.configure(conn), db.metadata)


def _revision():
    with db.engine.connect() as conn:
        return MigrationContext.configure(conn).get_current_revision()


def test_migrations_on_an_empty_database_match_the_models(bare_app):
    with bare_app.app_context():
        upgrade_schema()
        assert _schema_diff() == []
        assert _revision() is not None


def test_upgrade_is_idempotent(bare_app):
    with bare_app.app_context():
        upgrade_schema()
        first = _revision()
        upgrade_schema()
        assert _revision() == first


@pytest.mark.sqlite_only
def test_database_from_before_migrations_is_upgraded_and_keeps_its_data(bare_app):
    with bare_app.app_context():
        _baseline_metadata().create_all(db.engine)  # what init-db built before Alembic
        db.session.execute(text("INSERT INTO micronutrients (name, unit) VALUES ('Zinc', 'mg')"))
        db.session.commit()

        upgrade_schema()

        assert _schema_diff() == []  # the later migrations ran on top of the baseline
        assert _revision() is not None
        assert db.session.execute(text("SELECT name FROM micronutrients")).scalars().all() == ["Zinc"]


@pytest.mark.sqlite_only
def test_outdated_database_from_before_migrations_is_refused(bare_app):
    with bare_app.app_context():
        _baseline_metadata().create_all(db.engine)
        with db.engine.begin() as conn:
            conn.execute(text("DROP INDEX ix_products_barcode"))
            conn.execute(text("ALTER TABLE products DROP COLUMN barcode"))

        with pytest.raises(click.ClickException, match="predates migrations"):
            upgrade_schema()
        assert "alembic_version" not in inspect(db.engine).get_table_names()


def test_baseline_revision_is_the_root_of_the_history():
    config = Config()
    config.set_main_option("script_location", MIGRATIONS_DIR)
    script = ScriptDirectory.from_config(config)
    assert script.get_base() == BASELINE_REVISION
