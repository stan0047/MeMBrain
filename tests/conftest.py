"""Global pytest configuration and environment setup."""

import os
from pathlib import Path

import pytest


class MockCursor:
    """Mock cursor that properly supports context manager protocol."""

    def __init__(self, fetchall_return_value=None):
        self._fetchall_return_value = fetchall_return_value or []
        self.execute_calls = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        self.execute_calls.append((sql, params))

    def fetchall(self):
        return self._fetchall_return_value


class MockConnection:
    """Mock connection that returns a mock cursor."""

    def __init__(self, cursor_return_value=None):
        self._cursor = MockCursor(cursor_return_value)
        self.closed = False

    def cursor(self):
        return self._cursor

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


def create_mock_db(cursor_return_value=None):
    """Create a properly mocked database connection."""
    return MockConnection(cursor_return_value), None


@pytest.fixture
def mock_db():
    """Factory fixture returning (mock_conn, mock_cursor) for tests."""
    def _make(cursor_return_value=None):
        return create_mock_db(cursor_return_value)
    return _make


def pytest_configure(config):
    """Load .env file if present and DATABASE_URL is not set."""
    if not os.getenv("DATABASE_URL"):
        env_file = Path(__file__).parent.parent / ".env"
        if env_file.exists():
            with open(env_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        if k.strip() and not os.getenv(k.strip()):
                            os.environ[k.strip()] = v.strip()
