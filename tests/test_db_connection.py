import os
import pytest
from membrain.db.connection import get_connection, health_check


def test_get_connection_requires_database_url(monkeypatch):
    """Test that get_connection raises RuntimeError when DATABASE_URL is not set."""
    # Ensure DATABASE_URL is not set; monkeypatch restores it afterwards
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(RuntimeError, match="DATABASE_URL environment variable is not set"):
        get_connection()


def test_health_check_requires_database_url(monkeypatch):
    """Test that health_check raises RuntimeError when DATABASE_URL is not set and no connection provided."""
    # Ensure DATABASE_URL is not set; monkeypatch restores it afterwards
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(RuntimeError, match="DATABASE_URL environment variable is not set"):
        health_check()


@pytest.mark.integration
def test_health_check_live():
    """Integration test: verify health_check works against a real CockroachDB cluster.
    
    This test is skipped if DATABASE_URL is not configured.
    """
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        pytest.skip("DATABASE_URL not configured; skipping live integration test")
    
    conn = get_connection()
    try:
        assert health_check(conn) is True
    finally:
        conn.close()