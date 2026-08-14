"""Focused tests for the hackathon UI data surface.

These verify the read-only endpoints the frontend consumes (status,
memory-map, lifecycle timeline) without touching a live database. They
reuse the FastAPI TestClient and mock at the connection boundary.
"""

from __future__ import annotations

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from demo_server import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def _no_db_seed(monkeypatch):
    """Never touch a real database during unit tests."""
    monkeypatch.setattr("demo_server._ensure_demo_seeded", lambda: None)
    yield


class _RoutingCursor:
    """Fake cursor that returns configured rows per query.

    Matches on the first SQL substring that appears in the executed
    statement, so two queries against the same table (e.g. the belief
    lookup vs. the superseding-generations lookup) can return different
    rows.
    """

    def __init__(self, queries):
        self._queries = queries
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        for needle, rows in self._queries:
            if needle in sql:
                self._rows = rows
                return None
        self._rows = []
        return None

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeConn:
    def __init__(self, queries):
        self._queries = queries

    def cursor(self):
        return _RoutingCursor(self._queries)

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _patch_connection(monkeypatch, queries):
    monkeypatch.setattr(
        "membrain.db.connection.get_connection",
        lambda: _FakeConn(queries),
    )


class TestStatusEndpoint:
    def test_status_returns_database_live_check(self, monkeypatch):
        monkeypatch.setattr("demo_server.health_check", lambda: True)
        monkeypatch.setattr(
            "demo_server.create_embedding_provider", lambda: object()
        )
        monkeypatch.setattr(
            "demo_server.create_reasoning_client", lambda: object()
        )
        resp = client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["database"]["ok"] is True
        assert data["embeddings"]["configured"] is True
        assert data["reasoning"]["configured"] is True
        assert "checked_at" in data

    def test_status_reports_unconfigured_honestly(self, monkeypatch):
        monkeypatch.setattr(
            "demo_server.health_check",
            lambda: (_ for _ in ()).throw(RuntimeError("no db")),
        )

        def boom():
            raise RuntimeError("missing API key")

        monkeypatch.setattr("demo_server.create_embedding_provider", boom)
        monkeypatch.setattr("demo_server.create_reasoning_client", boom)
        resp = client.get("/api/status")
        data = resp.json()
        assert data["database"]["ok"] is False
        assert data["embeddings"]["configured"] is False
        assert data["reasoning"]["configured"] is False
        assert data["database"]["detail"] == "no db"


class TestMemoryMapEndpoint:
    def _rows(self):
        b1 = str(uuid4())
        d1 = str(uuid4())
        a1 = str(uuid4())
        return [
            ("FROM beliefs", [
                (b1, "Latency began after deployment 742.", "revised", 0.15, 2, None, "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"),
            ]),
            ("FROM evidence", [
                (str(uuid4()), b1, "Latency began before deployment 742.", False, "monitoring-system", "demo-agent", "2026-01-02T00:00:00Z"),
            ]),
            ("FROM decisions", [
                (d1, "Rollback deployment 742.", "invalid", "demo-agent", "2026-01-01T00:01:00Z", "2026-01-02T00:00:00Z"),
            ]),
            ("FROM actions", [
                (a1, d1, "pending", "exec-ref-742", "2026-01-01T00:02:00Z", "2026-01-01T00:02:00Z"),
            ]),
            ("FROM dependencies", [
                (b1, d1, "depends_on", "2026-01-01T00:01:00Z"),
            ]),
            ("SELECT COUNT(*) FROM belief_revisions", [(1,)]),
        ]

    def test_memory_map_aggregates_all_entities(self, monkeypatch):
        _patch_connection(monkeypatch, self._rows())
        resp = client.get("/api/memory-map")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["beliefs"]) == 1
        assert data["beliefs"][0]["status"] == "revised"
        assert len(data["evidence"]) == 1
        assert data["evidence"][0]["supports"] is False
        assert len(data["decisions"]) == 1
        assert data["decisions"][0]["status"] == "invalid"
        assert len(data["actions"]) == 1
        assert data["actions"][0]["status"] == "pending"
        assert len(data["dependencies"]) == 1
        assert data["dependencies"][0]["dependency_type"] == "depends_on"
        assert data["revision_count"] == 1
        assert "generated_at" in data

    def test_memory_map_supersedes_link_included(self, monkeypatch):
        rows = self._rows()
        b1 = rows[0][1][0][0]
        b2 = str(uuid4())
        rows[0][1].append(
            (b2, "Latency began after deployment 742 was confirmed.", "active", 0.85, 1, b1, "2026-01-03T00:00:00Z", "2026-01-03T00:00:00Z")
        )
        _patch_connection(monkeypatch, rows)
        resp = client.get("/api/memory-map")
        data = resp.json()
        superseding = [b for b in data["beliefs"] if b["supersedes_belief_id"] == b1]
        assert len(superseding) == 1
        assert superseding[0]["status"] == "active"


class TestLifecycleTimeline:
    def _tables(self):
        b1 = str(uuid4())
        d1 = str(uuid4())
        return [
            ("FROM beliefs WHERE id = %s", [(b1, "Latency began after deployment 742.", "revised", 0.85, "2026-01-01T00:00:00Z")]),
            ("FROM evidence WHERE belief_id", [(str(uuid4()), b1, "Latency began before deployment 742.", False, "monitoring-system", "demo-agent", "2026-01-02T00:00:00Z")]),
            ("FROM belief_revisions WHERE belief_id", [("active", "revised", 0.85, 0.15, "Evidence contradicts belief", "demo-agent", "2026-01-02T00:00:00Z")]),
            ("JOIN decisions", [(d1, "Rollback deployment 742.", "invalid", "demo-agent", "2026-01-01T00:01:00Z", "2026-01-02T00:01:00Z")]),
            ("WHERE supersedes_belief_id = %s", []),
        ]

    def test_timeline_orders_events_chronologically(self, monkeypatch):
        b1 = str(uuid4())
        _patch_connection(monkeypatch, self._tables())
        resp = client.get(f"/api/beliefs/{b1}/timeline")
        assert resp.status_code == 200
        data = resp.json()
        types = [e["type"] for e in data["events"]]
        assert types[0] == "belief_established"
        assert "evidence_created" in types
        assert "belief_revised" in types
        assert "decision_created" in types
        assert "decision_invalidated" in types
        ats = [e["at"] for e in data["events"]]
        assert ats == sorted(ats)

    def test_timeline_includes_superseding_generation(self, monkeypatch):
        b1 = str(uuid4())
        b2 = str(uuid4())
        tables = [
            ("FROM beliefs WHERE id = %s", [(b1, "Latency began after deployment 742.", "revised", 0.15, "2026-01-01T00:00:00Z")]),
            ("FROM evidence WHERE belief_id", []),
            ("FROM belief_revisions WHERE belief_id", []),
            ("JOIN decisions", []),
            ("WHERE supersedes_belief_id = %s", [(b2, "Latency began after deployment 742 was confirmed.", "active", 0.85, "2026-01-03T00:00:00Z")]),
        ]
        _patch_connection(monkeypatch, tables)
        resp = client.get(f"/api/beliefs/{b1}/timeline")
        data = resp.json()
        gens = [e for e in data["events"] if e["type"] == "generation_established"]
        assert len(gens) == 1
        assert gens[0]["belief_id"] == b2

    def test_timeline_not_found(self, monkeypatch):
        _patch_connection(monkeypatch, [("FROM beliefs WHERE id = %s", [])])
        resp = client.get(f"/api/beliefs/{uuid4()}/timeline")
        assert resp.status_code == 404

    def test_timeline_invalid_id(self):
        resp = client.get("/api/beliefs/not-a-uuid/timeline")
        assert resp.status_code == 400