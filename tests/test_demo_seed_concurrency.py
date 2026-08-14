"""Live concurrency test: demo seeding must be idempotent.

Golden invariant (deployment): concurrent first-requests to a fresh demo
deployment must not create duplicate demo state (B1/D1/A1) even when multiple
containers seed at once.

Uses real CockroachDB connections (integration test). The embedding provider is
mocked at the boundary so the test exercises the seeding transaction race
without a live Voyage call.
"""

from __future__ import annotations

import os
import threading
from unittest.mock import patch

import pytest

import demo_server
from membrain.db.connection import get_connection
from membrain.embeddings import EmbeddingResult


class _FakeEmbeddingProvider:
    """Minimal provider returning a valid 1024-dim embedding for any text."""

    def embed(self, text: str) -> EmbeddingResult:
        return EmbeddingResult(
            vector=[0.01] * 1024,
            dimension=1024,
            model_id="test-model",
            provider="test",
        )


@pytest.fixture(scope="module")
def live_db():
    """Skip unless DATABASE_URL is configured."""
    if not os.getenv("DATABASE_URL"):
        pytest.skip("DATABASE_URL not configured")
    yield


def _demo_belief_ids(cur):
    """Collect every demo belief id (deterministic B1 or superseding generations)."""
    cur.execute(
        "SELECT id FROM beliefs WHERE id = %s OR statement ILIKE %s",
        (str(demo_server.DEMO_B1_ID), "%Latency began after deployment%"),
    )
    return [str(r[0]) for r in cur.fetchall()]


def _clean_demo_state():
    """Remove any demo state (old random-ID seeds or deterministic IDs).

    Deletes in FK order so evidence/belief_revisions referencing any demo
    belief (B1 or a superseding generation B2) do not block removal — the demo
    incident flow attaches evidence to the belief being revised.
    """
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                belief_ids = _demo_belief_ids(cur)

                cur.execute(
                    "DELETE FROM actions WHERE decision_id = %s OR id = %s",
                    (str(demo_server.DEMO_D1_ID), str(demo_server.DEMO_A1_ID)),
                )
                cur.execute(
                    "DELETE FROM dependencies WHERE belief_id = %s OR decision_id = %s",
                    (str(demo_server.DEMO_B1_ID), str(demo_server.DEMO_D1_ID)),
                )
                if belief_ids:
                    cur.execute(
                        "DELETE FROM belief_revisions WHERE belief_id = ANY(%s)",
                        (belief_ids,),
                    )
                    cur.execute(
                        "DELETE FROM evidence WHERE belief_id = ANY(%s)",
                        (belief_ids,),
                    )
                cur.execute(
                    "DELETE FROM decisions WHERE id = %s OR description ILIKE %s",
                    (str(demo_server.DEMO_D1_ID), "%Rollback deployment 742%"),
                )
                if belief_ids:
                    cur.execute("DELETE FROM beliefs WHERE id = ANY(%s)", (belief_ids,))
    finally:
        conn.close()


@pytest.mark.integration
def test_concurrent_demo_seeding_is_idempotent(live_db):
    """Four concurrent first-requests produce exactly one copy of demo state."""
    demo_server._DEMO_SEEDED = False
    _clean_demo_state()

    errors = []
    barrier = threading.Barrier(4)

    def worker():
        try:
            with patch("demo_server.create_embedding_provider") as mock_factory:
                mock_factory.return_value = _FakeEmbeddingProvider()
                barrier.wait()
                demo_server._ensure_demo_seeded()
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=90)

    assert not errors, f"Seeding workers failed: {errors}"

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM beliefs WHERE statement ILIKE %s",
                ("%Latency began after deployment%",),
            )
            assert cur.fetchone()[0] == 1, "exactly one demo belief B1 must exist"

            cur.execute(
                "SELECT COUNT(*) FROM decisions WHERE description ILIKE %s",
                ("%Rollback deployment 742%",),
            )
            assert cur.fetchone()[0] == 1, "exactly one demo decision D1 must exist"

            cur.execute(
                "SELECT COUNT(*) FROM dependencies WHERE belief_id = %s AND decision_id = %s",
                (str(demo_server.DEMO_B1_ID), str(demo_server.DEMO_D1_ID)),
            )
            assert cur.fetchone()[0] == 1, "exactly one demo dependency must exist"

            cur.execute(
                "SELECT COUNT(*) FROM actions WHERE execution_ref = 'exec-ref-742'"
            )
            assert cur.fetchone()[0] == 1, "exactly one demo action A1 must exist"
    finally:
        conn.close()

    demo_server._DEMO_SEEDED = False

    # Restore the DB to a clean, un-seeded state so the mocked embedding used
    # in this test never leaks into the canonical demo data (the deployed demo
    # server re-seeds with the real configured embedding provider on first use).
    _clean_demo_state()
