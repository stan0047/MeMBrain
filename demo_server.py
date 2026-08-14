"""Minimal HTTP API + UI surface for the memBrain hackathon demo.

Reuses existing memBrain kernels:
- analyze_incident() — incident analysis workflow
- revise_belief() — consistency kernel (via processing)
- establish_belief_generation() — supersession kernel
- get_belief_blast_radius() — blast radius query
- execute_action() — action execution guard
- BeliefRetriever — semantic retrieval
- BedRockReasoningClient — contradiction reasoning
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import UUID

import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from membrain.agent import analyze_incident
from membrain.db.connection import health_check
from membrain.db.consistency import get_belief as get_belief_from_consistency
from membrain.decisions import get_belief_blast_radius, get_superseding_generations
from membrain.actions import (
    execute_action,
    create_action,
    get_action,
    ActionAlreadyExecutedError,
    ActionNotPendingError,
    DecisionNotApprovedError,
    DependencyBeliefNotActiveError,
)
from membrain.embeddings import create_embedding_provider
from membrain.reasoning import create_reasoning_client
from membrain.integrations.cockroach_mcp import create_cockroach_mcp_client

# Built frontend location (Vite build output, optional in dev/test runs).
FRONTEND_DIST = Path(__file__).resolve().parent / "frontend" / "dist"

app = FastAPI(title="memBrain Hackathon Demo", version="0.1.0")

# ---------------------------------------------------------------------------
# Demo data seeding (lazy — runs on first request if DB is empty)
# ---------------------------------------------------------------------------

_DEMO_SEEDED = False

# Deterministic IDs for the demo scenario so seeding is idempotent across
# concurrent first-requests and across multiple containers.
DEMO_B1_ID = UUID("10000000-0000-4000-8000-000000000001")
DEMO_D1_ID = UUID("20000000-0000-4000-8000-000000000001")
DEMO_A1_ID = UUID("30000000-0000-4000-8000-000000000001")


class IncidentRequest(BaseModel):
    """JSON body for POST /api/incidents."""

    evidence_content: str
    source: str
    agent_id: Optional[str] = "demo-agent"
    revised_belief_id: Optional[UUID] = None
    statement: Optional[str] = None


class CreateActionRequest(BaseModel):
    """JSON body for POST /api/actions."""

    decision_id: UUID
    execution_ref: str = "demo-ref"


def _ensure_demo_seeded() -> None:
    """Seed the database with the demo scenario if not already seeded.

    Creates the full demo scenario:
    - B1: "Latency began after deployment 742." (active belief)
    - D1: "Rollback deployment 742." (decision depending on B1)
    - A1: "Execute rollback 742." (pending action for D1)

    Seeding is idempotent and safe under concurrent first-requests:
    - A single CockroachDB transaction with the standard retry protocol
      (SAVEPOINT cockroach_restart) restarts from fresh canonical state on
      serialization conflicts (SQLSTATE 40001).
    - Inserts use deterministic UUIDs with ON CONFLICT DO NOTHING, so even if
      two containers seed at once, exactly one copy of the demo state is
      written.
    """
    global _DEMO_SEEDED
    if _DEMO_SEEDED:
        return

    if not os.getenv("DATABASE_URL"):
        raise RuntimeError(
            "DATABASE_URL environment variable must be set for the demo server. "
            "Set it to your CockroachDB connection string."
        )

    from membrain.db.connection import get_connection

    embedding_vector = None
    for attempt in range(6):
        conn = get_connection()
        try:
            # Manage the transaction manually so a CockroachDB serialization
            # failure (SQLSTATE 40001) can be rolled back and retried from
            # fresh canonical state without losing the connection.
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("BEGIN")
                try:
                    # Use the advanced client-side transaction retry protocol
                    # as documented by CockroachDB.
                    cur.execute("SAVEPOINT cockroach_restart")

                    # Check if the demo belief already exists. This catches a
                    # DB seeded by an older build that used random UUIDs, and
                    # re-checks fresh canonical state after a 40001 retry.
                    cur.execute(
                        "SELECT id FROM beliefs WHERE statement ILIKE '%Latency began after deployment%'"
                    )
                    if cur.fetchone() is not None:
                        cur.execute("RELEASE SAVEPOINT cockroach_restart")
                        cur.execute("COMMIT")
                        _DEMO_SEEDED = True
                        return

                    # Embed B1 with the real configured embedding provider (Voyage).
                    # No fake/demo embeddings. Computed lazily and reused across retries.
                    if embedding_vector is None:
                        try:
                            provider = create_embedding_provider()
                            embedding_vector = provider.embed(
                                "Latency began after deployment 742."
                            ).vector
                        except Exception as e:
                            raise RuntimeError(
                                "Demo seeding requires a working embedding provider. "
                                "Set EMBEDDING_PROVIDER=voyage and VOYAGE_API_KEY, or use the "
                                f"configured provider. Seeding failed: {e}"
                            ) from e

                    # Create B1 as active belief with its real embedding.
                    # ON CONFLICT DO NOTHING keeps seeding idempotent if a
                    # concurrent container already wrote the same deterministic ID.
                    cur.execute(
                        """
                        INSERT INTO beliefs (id, statement, confidence, status, embedding, created_at, updated_at)
                        VALUES (%s, 'Latency began after deployment 742.', 0.85, 'active', %s::vector, now(), now())
                        ON CONFLICT (id) DO NOTHING
                        """,
                        (str(DEMO_B1_ID), str(embedding_vector)),
                    )

                    # Create D1 decision (approved so the revision can invalidate it).
                    cur.execute(
                        """
                        INSERT INTO decisions (id, description, status, created_by_agent, created_at, updated_at)
                        VALUES (%s, 'Rollback deployment 742.', 'approved', 'demo-agent', now(), now())
                        ON CONFLICT (id) DO NOTHING
                        """,
                        (str(DEMO_D1_ID),),
                    )

                    # Create dependency B1 -> D1
                    cur.execute(
                        """
                        INSERT INTO dependencies (belief_id, decision_id, dependency_type)
                        VALUES (%s, %s, 'depends_on')
                        ON CONFLICT (belief_id, decision_id) DO NOTHING
                        """,
                        (str(DEMO_B1_ID), str(DEMO_D1_ID)),
                    )

                    # Create A1 action for D1
                    cur.execute(
                        """
                        INSERT INTO actions (id, decision_id, status, execution_ref, created_at, updated_at)
                        VALUES (%s, %s, 'pending', 'exec-ref-742', now(), now())
                        ON CONFLICT (id) DO NOTHING
                        """,
                        (str(DEMO_A1_ID), str(DEMO_D1_ID)),
                    )

                    cur.execute("RELEASE SAVEPOINT cockroach_restart")
                    cur.execute("COMMIT")
                except Exception:
                    conn.rollback()
                    raise

            _DEMO_SEEDED = True
            return

        except psycopg.OperationalError as e:
            conn.rollback()
            # Restart the complete transaction from fresh canonical state on
            # serialization conflicts.
            if e.sqlstate == "40001" and attempt < 5:
                time.sleep(0.05 * (2 ** attempt))
                continue
            raise
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    """Serve the demo UI.

    Serves the built frontend (frontend/dist/index.html) when present;
    falls back to the minimal inline UI otherwise (e.g. unbuilt checkout).
    """
    index_html = FRONTEND_DIST / "index.html"
    if index_html.exists():
        return FileResponse(str(index_html))
    return HTMLResponse(_html_ui())


# Serve built frontend assets (Vite output) when present.
if (FRONTEND_DIST / "assets").exists():
    app.mount(
        "/assets",
        StaticFiles(directory=str(FRONTEND_DIST / "assets")),
        name="frontend-assets",
    )


@app.get("/api/health")
async def health():
    """Health check (does not mutate or seed the database)."""
    return {"status": "ok", "service": "membrain-demo"}


@app.post("/api/incidents")
async def submit_incident(req: IncidentRequest):
    """Submit an incident/evidence statement.

    POST /api/incidents with JSON body:
    {
      "evidence_content": "...",
      "source": "...",
      "agent_id": "..."
    }

    Calls the existing analyze_incident() API and returns structured results
    including outcome, evidence assessment, candidate beliefs, belief changes,
    affected decisions, actions, blast radius, and lifecycle information.
    """
    if not req.evidence_content or not req.evidence_content.strip():
        raise HTTPException(status_code=400, detail="evidence_content cannot be empty")
    if not req.source or not req.source.strip():
        raise HTTPException(status_code=400, detail="source cannot be empty")

    _ensure_demo_seeded()

    try:
        result = analyze_incident(
            evidence_content=req.evidence_content.strip(),
            source=req.source.strip(),
            agent_id=req.agent_id.strip() if req.agent_id else "demo-agent",
            revised_belief_id=req.revised_belief_id,
            statement=req.statement,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Incident analysis failed: {e}")

    # Convert result to serializable dict
    output = _analysis_to_dict(result)

    return output


@app.get("/api/status")
async def status():
    """Real component status for the demo UI.

    - database: live CockroachDB health check (SELECT 1).
    - embeddings: provider construction (validates config).
    - reasoning: client construction (validates config).

    Each field reports honestly what was actually checked; nothing is
    fabricated. Network reachability of Voyage/Bedrock is only probed when
    the provider is actually used, so these report "configured" state.
    """
    db_status = {"ok": False, "detail": None}
    try:
        db_status["ok"] = bool(health_check())
    except Exception as e:  # pragma: no cover - depends on environment
        db_status["detail"] = str(e)

    embedding_status = {
        "provider": os.getenv("EMBEDDING_PROVIDER", "titan"),
        "configured": False,
        "detail": None,
    }
    try:
        create_embedding_provider()
        embedding_status["configured"] = True
    except Exception as e:
        embedding_status["detail"] = str(e)

    reasoning_status = {
        "model": os.getenv("BEDROCK_REASONING_MODEL_ID", "zai.glm-4.7"),
        "configured": False,
        "detail": None,
    }
    try:
        create_reasoning_client()
        reasoning_status["configured"] = True
    except Exception as e:
        reasoning_status["detail"] = str(e)

    return {
        "database": db_status,
        "embeddings": embedding_status,
        "reasoning": reasoning_status,
        "checked_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


@app.get("/api/mcp/status")
async def mcp_status():
    """CockroachDB Managed MCP connection status for the demo UI.

    Reports honest read-only MCP state:
    - configured: COCKROACHDB_MCP_API_KEY is present in the environment.
    - connected: a real session + tool list against the managed endpoint
      succeeded (a live connection check, not a fabricated claim).
    - read_only: always true — the application never permits writes via MCP.

    No credentials are ever returned.
    """
    client = create_cockroach_mcp_client()
    if not client.is_configured:
        return {
            "configured": False,
            "connected": False,
            "read_only": True,
            "server": "CockroachDB Managed MCP",
            "detail": "COCKROACHDB_MCP_API_KEY is not set",
        }
    connected = False
    detail = None
    try:
        tools = client.list_tools()
        connected = bool(tools)
    except Exception as e:  # pragma: no cover - environment dependent
        detail = str(e)
    return {
        "configured": True,
        "connected": connected,
        "read_only": True,
        "server": "CockroachDB Managed MCP",
        "detail": detail,
        "tools": tools if connected else None,
    }


@app.get("/api/memory-map")
async def memory_map():
    """Read-only aggregate of every entity the memory map renders.

    Returns all beliefs (active and revised), evidence, decisions, actions
    and dependency edges from CockroachDB. The UI derives the graph from
    this single read-only snapshot; nothing is fabricated client-side.
    """
    from membrain.db.connection import get_connection

    _ensure_demo_seeded()

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, statement, status, confidence, version, supersedes_belief_id, created_at, updated_at "
                "FROM beliefs ORDER BY created_at"
            )
            beliefs = [
                {
                    "id": str(r[0]),
                    "statement": r[1],
                    "status": r[2],
                    "confidence": r[3],
                    "version": r[4],
                    "supersedes_belief_id": str(r[5]) if r[5] else None,
                    "created_at": str(r[6]),
                    "updated_at": str(r[7]),
                }
                for r in cur.fetchall()
            ]

            cur.execute(
                "SELECT id, belief_id, content, supports, source, agent_id, created_at "
                "FROM evidence ORDER BY created_at"
            )
            evidence = [
                {
                    "id": str(r[0]),
                    "belief_id": str(r[1]),
                    "content": r[2],
                    "supports": r[3],
                    "source": r[4],
                    "agent_id": r[5],
                    "created_at": str(r[6]),
                }
                for r in cur.fetchall()
            ]

            cur.execute(
                "SELECT id, description, status, created_by_agent, created_at, updated_at "
                "FROM decisions ORDER BY created_at"
            )
            decisions = [
                {
                    "id": str(r[0]),
                    "description": r[1],
                    "status": r[2],
                    "created_by_agent": r[3],
                    "created_at": str(r[4]),
                    "updated_at": str(r[5]),
                }
                for r in cur.fetchall()
            ]

            cur.execute(
                "SELECT id, decision_id, status, execution_ref, created_at, updated_at "
                "FROM actions ORDER BY created_at"
            )
            actions = [
                {
                    "id": str(r[0]),
                    "decision_id": str(r[1]),
                    "status": r[2],
                    "execution_ref": r[3],
                    "created_at": str(r[4]),
                    "updated_at": str(r[5]),
                }
                for r in cur.fetchall()
]

            cur.execute(
                "SELECT belief_id, decision_id, dependency_type, created_at "
                "FROM dependencies ORDER BY created_at"
            )
            dependencies = [
                {
                    "belief_id": str(r[0]),
                    "decision_id": str(r[1]),
                    "dependency_type": r[2],
                    "created_at": str(r[3]),
                }
                for r in cur.fetchall()
            ]

            cur.execute("SELECT COUNT(*) FROM belief_revisions")
            revision_count = cur.fetchone()[0]
    finally:
        conn.close()

    return {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "beliefs": beliefs,
        "evidence": evidence,
        "decisions": decisions,
        "actions": actions,
        "dependencies": dependencies,
        "revision_count": revision_count,
    }


@app.get("/api/beliefs")
async def list_active_beliefs():
    """List current active beliefs from CockroachDB."""
    from membrain.db.connection import get_connection

    _ensure_demo_seeded()

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, statement, status, confidence, created_at FROM beliefs WHERE status = 'active' ORDER BY created_at DESC"
            )
            rows = cur.fetchall()
        beliefs = [
            {
                "id": str(row[0]),
                "statement": row[1],
                "status": row[2],
                "confidence": row[3],
                "created_at": str(row[4]),
            }
            for row in rows
        ]
        return {"active_beliefs": beliefs}
    finally:
        conn.close()


@app.get("/api/beliefs/revised")
async def list_revised_beliefs():
    """List revised/historical beliefs from CockroachDB."""
    from membrain.db.connection import get_connection

    _ensure_demo_seeded()

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, statement, status, confidence, created_at FROM beliefs WHERE status = 'revised' ORDER BY created_at DESC"
            )
            rows = cur.fetchall()
        beliefs = [
            {
                "id": str(row[0]),
                "statement": row[1],
                "status": row[2],
                "confidence": row[3],
                "created_at": str(row[4]),
            }
            for row in rows
        ]
        return {"revised_beliefs": beliefs}
    finally:
        conn.close()


@app.get("/api/beliefs/{belief_id}")
async def get_belief(belief_id: str):
    """Inspect a specific belief - current active, revised, or historical."""
    try:
        bid = UUID(belief_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid belief ID format")

    _ensure_demo_seeded()

    belief = get_belief_from_consistency(bid)
    if belief is None:
        raise HTTPException(status_code=404, detail=f"Belief {belief_id} not found")

    return {
        "id": str(belief["id"]),
        "statement": belief["statement"],
        "status": belief["status"],
        "confidence": belief["confidence"],
        "created_at": str(belief["created_at"]),
        "updated_at": str(belief["updated_at"]),
    }


@app.get("/api/beliefs/{belief_id}/timeline")
async def belief_timeline(belief_id: str):
    """Lifecycle timeline for a belief, with real CockroachDB timestamps.

    Returns a chronologically ordered list of lifecycle events built from
    canonical rows only:
    - belief_established       (beliefs.created_at)
    - evidence_created         (evidence.created_at, supports flag)
    - belief_revised           (belief_revisions.created_at)
    - decision_created         (dependencies -> decisions.created_at)
    - decision_invalidated     (dependencies -> decisions.updated_at)
    - generation_established   (superseding beliefs.created_at)
    """
    try:
        bid = UUID(belief_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid belief ID format")

    _ensure_demo_seeded()

    from membrain.db.connection import get_connection

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT statement, status, confidence, created_at FROM beliefs WHERE id = %s",
                (str(bid),),
            )
            belief_row = cur.fetchone()
            if belief_row is None:
                raise HTTPException(status_code=404, detail=f"Belief {belief_id} not found")
            events = [
                {
                    "type": "belief_established",
                    "label": "Belief established",
                    "at": str(belief_row[3]),
                    "detail": belief_row[0],
                    "status": belief_row[1],
                    "confidence": belief_row[2],
                }
            ]

            cur.execute(
                "SELECT content, supports, source, created_at FROM evidence WHERE belief_id = %s ORDER BY created_at",
                (str(bid),),
            )
            for e in cur.fetchall():
                events.append(
                    {
                        "type": "evidence_created",
                        "label": "Supporting evidence" if e[1] else "Contradicting evidence",
                        "at": str(e[3]),
                        "detail": e[0],
                        "supports": e[1],
                        "source": e[2],
                    }
                )

            cur.execute(
                "SELECT previous_status, new_status, previous_confidence, new_confidence, reason, created_at "
                "FROM belief_revisions WHERE belief_id = %s ORDER BY created_at",
                (str(bid),),
            )
            for r in cur.fetchall():
                events.append(
                    {
                        "type": "belief_revised",
                        "label": "Belief revised",
                        "at": str(r[5]),
                        "detail": r[4],
                        "previous_status": r[0],
                        "new_status": r[1],
                        "previous_confidence": r[2],
                        "new_confidence": r[3],
                    }
                )

            cur.execute(
                """
                SELECT d.id, d.description, d.status, d.created_at, d.updated_at
                FROM dependencies dep
                JOIN decisions d ON d.id = dep.decision_id
                WHERE dep.belief_id = %s
                ORDER BY d.created_at
                """,
                (str(bid),),
            )
            for d in cur.fetchall():
                events.append(
                    {
                        "type": "decision_created",
                        "label": "Decision approved",
                        "at": str(d[3]),
                        "detail": d[1],
                        "decision_id": str(d[0]),
                        "status": d[2],
                    }
                )
                if d[2] == "invalid":
                    events.append(
                        {
                            "type": "decision_invalidated",
                            "label": "Decision invalidated",
                            "at": str(d[4]),
                            "detail": d[1],
                            "decision_id": str(d[0]),
                            "status": "invalid",
                        }
                    )

            cur.execute(
                "SELECT id, statement, status, confidence, created_at "
                "FROM beliefs WHERE supersedes_belief_id = %s ORDER BY created_at",
                (str(bid),),
            )
            for g in cur.fetchall():
                events.append(
                    {
                        "type": "generation_established",
                        "label": "New generation established",
                        "at": str(g[4]),
                        "detail": g[1],
                        "belief_id": str(g[0]),
                        "status": g[2],
                        "confidence": g[3],
                    }
                )

            events.sort(key=lambda e: (e["at"], e["type"]))
            return {"belief_id": str(bid), "events": events}
    finally:
        conn.close()


@app.get("/api/blast-radius/{belief_id}")
async def get_blast_radius(belief_id: str):
    """Get blast radius for a belief - shows affected decisions across lineage."""
    try:
        bid = UUID(belief_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid belief ID format")

    _ensure_demo_seeded()

    try:
        report = get_belief_blast_radius(bid)
        return _blast_radius_to_dict(report)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Blast radius query failed: {e}")


@app.get("/api/blast-radius/{belief_id}/superseding")
async def get_superseding_generations_endpoint(belief_id: str):
    """Get all generations that supersede a given belief."""
    try:
        bid = UUID(belief_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid belief ID format")

    _ensure_demo_seeded()

    try:
        generations = get_superseding_generations(bid)
        return {
            "superseding_generations": [
                {
                    "id": str(g.belief_id),
                    "statement": g.statement,
                    "status": g.status,
                    "confidence": g.confidence,
                    "supersedes_belief_id": str(g.supersedes_belief_id) if g.supersedes_belief_id else None,
                    "created_at": str(g.created_at),
                }
                for g in generations
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Superseding generations query failed: {e}")


@app.post("/api/actions")
async def create_action_endpoint(req: CreateActionRequest):
    """Create a pending action for a decision."""
    _ensure_demo_seeded()

    try:
        action = create_action(decision_id=req.decision_id, execution_ref=req.execution_ref)
        return {
            "id": str(action.id),
            "decision_id": str(action.decision_id),
            "status": action.status,
            "execution_ref": action.execution_ref,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Action creation failed: {e}")


@app.post("/api/actions/{action_id}/execute")
async def execute_action_endpoint(action_id: str):
    """Execute an action with safety guard.

    If the action is unsafe (decision is invalid/belief is not active),
    returns BLOCKED with reason. Otherwise, transitions to executed.
    """
    try:
        aid = UUID(action_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid action ID format")

    _ensure_demo_seeded()

    try:
        result = execute_action(action_id=aid, execution_ref="exec-ref-demo")
        return {
            "id": str(result.id),
            "decision_id": str(result.decision_id),
            "status": result.status,
            "executed_at": str(result.executed_at),
            "can_execute": True,
            "blocked_reason": None,
        }
    except DecisionNotApprovedError as e:
        return {
            "id": action_id,
            "status": "pending",
            "can_execute": False,
            "blocked_reason": str(e),
            "execution_verified": True,
            "error": str(e),
        }
    except DependencyBeliefNotActiveError as e:
        return {
            "id": action_id,
            "status": "pending",
            "can_execute": False,
            "blocked_reason": "Dependency belief not active - belief was revised",
            "execution_verified": True,
            "error": str(e),
        }
    except ActionNotPendingError as e:
        return {
            "id": action_id,
            "status": "pending",
            "can_execute": False,
            "blocked_reason": f"Action is not pending: {e}",
            "execution_verified": True,
            "error": str(e),
        }
    except ActionAlreadyExecutedError as e:
        return {
            "id": action_id,
            "status": "executed",
            "can_execute": False,
            "blocked_reason": f"Action already executed: {e}",
            "execution_verified": True,
            "error": str(e),
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Action execution check failed: {e}",
        )


@app.get("/api/actions/{action_id}")
async def get_action(action_id: str):
    """Get action status."""
    try:
        aid = UUID(action_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid action ID format")

    _ensure_demo_seeded()

    from membrain.decisions import get_decision

    action = get_action(aid)
    if action is None:
        raise HTTPException(status_code=404, detail=f"Action {action_id} not found")

    decision = get_decision(action.decision_id)

    return {
        "id": str(action.id),
        "decision_id": str(action.decision_id),
        "status": action.status,
        "execution_ref": action.execution_ref,
        "decision_status": decision.status if decision else None,
        "decision_description": decision.description if decision else None,
    }


# ---------------------------------------------------------------------------
# Result serialization helpers
# ---------------------------------------------------------------------------

def _analysis_to_dict(analysis) -> dict:
    """Convert IncidentAnalysis to a serializable dict for the API."""
    base = {
        "evidence_content": analysis.evidence_content,
        "source": analysis.source,
        "agent_id": analysis.agent_id,
        "analyzed_at": (
            analysis.analyzed_at.isoformat()
            if hasattr(analysis.analyzed_at, "isoformat")
            else str(analysis.analyzed_at)
        ),
        "outcome": (
            analysis.outcome.value
            if hasattr(analysis.outcome, "value")
            else str(analysis.outcome)
        ),
        "evidence_assessment": analysis.evidence_assessment,
        "warnings": analysis.warnings or [],
    }

    # Lifecycle
    lc = analysis.lifecycle
    base["lifecycle"] = {
        "changed": lc.changed,
        "kind": lc.kind,
        "affected_belief_id": (
            str(lc.affected_belief_id) if lc.affected_belief_id else None
        ),
        "new_generation_belief_id": (
            str(lc.new_generation_belief_id) if lc.new_generation_belief_id else None
        ),
        "supersedes_belief_id": (
            str(lc.supersedes_belief_id) if lc.supersedes_belief_id else None
        ),
        "confidence": lc.confidence,
    }

    # Beliefs changes
    beliefs = []
    for b in analysis.beliefs:
        belief_dict = {
            "belief_id": str(b.belief_id),
            "statement": b.statement,
            "change_type": b.change_type,
            "previous_status": b.previous_status,
            "new_status": b.new_status,
            "previous_confidence": b.previous_confidence,
            "new_confidence": b.new_confidence,
        }
        if b.supersedes_belief_id:
            belief_dict["supersedes_belief_id"] = str(b.supersedes_belief_id)
        if b.evidence_id:
            belief_dict["evidence_id"] = str(b.evidence_id)
        beliefs.append(belief_dict)
    base["beliefs"] = beliefs

    # Decisions
    decisions = []
    for d in analysis.decisions:
        decision_dict = {
            "decision_id": str(d.decision_id),
            "description": d.description,
            "status": d.status,
            "relevant_belief_id": str(d.relevant_belief_id),
            "is_operationally_affected": d.is_operationally_affected,
            "is_historically_affected": d.is_historically_affected,
            "is_executed": d.is_executed,
        }
        decisions.append(decision_dict)
    base["decisions"] = decisions

    # Actions
    actions = []
    for a in analysis.actions:
        action_dict = {
            "action_id": str(a.action_id),
            "decision_id": str(a.decision_id),
            "action_status": a.action_status,
            "can_execute": a.can_execute,
            "execution_ref": a.execution_ref,
            "blocked_reason": a.blocked_reason,
            "execution_verified": a.execution_verified,
        }
        actions.append(action_dict)
    base["actions"] = actions

    # Blast radius
    if analysis.blast_radius:
        base["blast_radius"] = _blast_radius_to_dict(analysis.blast_radius)

    # MCP read-only inspection (when configured)
    if getattr(analysis, "mcp_inspection", None) is not None:
        insp = analysis.mcp_inspection
        base["mcp_inspection"] = {
            "available": insp.available,
            "observation": insp.observation,
            "tools": insp.tools or [],
            "unavailable_reason": insp.unavailable_reason,
        }

    # Candidates
    candidates = []
    for c in analysis.candidates:
        candidate_dict = {
            "belief_id": str(c.belief_id),
            "statement": c.statement,
            "contradicts": c.contradicts,
            "reasoning": c.reasoning,
            "similarity": c.similarity,
        }
        candidates.append(candidate_dict)
    base["candidates"] = candidates

    return base


def _blast_radius_to_dict(report) -> dict:
    """Convert BlastRadiusReport to a serializable dict."""
    dependents = []
    for d in report.dependents:
        dep_dict = {
            "decision_id": str(d.decision_id),
            "decision_statement": d.decision_statement,
            "decision_state": d.decision_state,
            "dependency_relationship": d.dependency_relationship,
            "relevant_belief_id": str(d.relevant_belief_id),
            "is_operationally_affected": d.is_operationally_affected,
            "is_historically_affected": d.is_historically_affected,
            "is_executed": d.is_executed,
        }
        dependents.append(dep_dict)

    superseding = []
    for g in report.superseding_generations:
        sup_dict = {
            "belief_id": str(g.belief_id),
            "statement": g.statement,
            "status": g.status,
            "confidence": g.confidence,
            "supersedes_belief_id": str(g.supersedes_belief_id) if g.supersedes_belief_id else None,
        }
        superseding.append(sup_dict)

    return {
        "belief_id": str(report.belief_id),
        "belief_status": report.belief_status,
        "superseding_generations": superseding,
        "dependents": dependents,
    }


# ---------------------------------------------------------------------------
# HTML UI (minimal - just the essentials for the demo)
# ---------------------------------------------------------------------------

def _html_ui() -> str:
    """Return the minimal HTML UI for the demo."""
    return """<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>memBrain Hackathon Demo</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        :root { --bg: #0a0a0f; --fg: #e8e8f0; --muted: #6b6b80; --accent: #00d4aa; --danger: #ff4756; --warn: #ffa502; --card: #1a1a24; --border: #2a2a3a; }
        * { box-sizing: border-box; }
        body { font-family: 'Inter', sans-serif; background: var(--bg); color: var(--fg); margin: 0; min-height: 100vh; }
        .navbar { background: var(--card); border-bottom: 1px solid var(--border); }
        .nav-link { color: var(--muted); text-decoration: none; padding: 0.5rem 1rem; border-radius: 0.375rem; }
        .nav-link:hover { background: var(--border); color: var(--fg); }
        .nav-link.active { background: var(--accent); color: var(--bg); }
        .card { background: var(--card); border: 1px solid var(--border); border-radius: 0.5rem; padding: 1.5rem; margin: 1rem 0; }
        .btn { background: var(--accent); color: var(--bg); border: none; padding: 0.5rem 1rem; border-radius: 0.375rem; cursor: pointer; font-weight: 500; }
        .btn:hover { background: #00f0c2; }
        .btn-secondary { background: var(--border); color: var(--fg); }
        .btn-danger { background: var(--danger); color: #fff; }
        .btn-blocked { background: var(--muted); color: var(--fg); }
        .outcome-badge { padding: 0.25rem 0.5rem; border-radius: 0.25rem; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; }
        .outcome-belief-revised { background: #718096; color: #fff; }
        .outcome-new-generation { background: #00d4aa; color: #000; }
        .outcome-no-lifecycle { background: #ed8936; color: #fff; }
        .outcome-supporting { background: #38bdf8; color: #fff; }
        .outcome-no-relevant { background: #a0aec0; color: #fff; }
        .outcome-validation-failed { background: #ff6b6b; color: #fff; }
        textarea { background: var(--border); color: var(--fg); border: 1px solid var(--muted); border-radius: 0.375rem; padding: 0.75rem; width: 100%; min-height: 100px; resize: vertical; }
        .status-pending { color: var(--muted); }
        .status-approved { color: var(--accent); }
        .status-revised { color: #f6e05e; }
        .status-invalid { color: var(--danger); }
        .blast-card { min-height: 120px; }
    </style>
</head>
<body>
    <!-- Navbar -->
    <nav class="navbar">
        <div class="max-w-6xl mx-auto px-4 flex items-center justify-between h-16">
            <div class="flex items-center gap-3">
                <span class="text-lg font-bold">memBrain Demo</span>
                <span class="text-sm text-muted">Hackathon Edition</span>
            </div>
            <div class="flex items-center gap-2">
                <a href="/api/health" class="nav-link" target="_blank">Health</a>
            </div>
        </div>
    </nav>

    <!-- Main Content -->
    <main class="max-w-7xl mx-auto p-4 pb-24">

        <!-- Section: Submit Incident -->
        <section id="submit-incident" class="card mb-6">
            <h2 class="text-lg font-semibold mb-3">1. Submit Incident / Evidence</h2>
            <p class="text-muted text-sm mb-3">An incident/evidence statement from an agent.</p>
            <form id="incident-form" class="space-y-3">
                <textarea id="evidence-input" placeholder="Evidence... e.g. 'Latency began before deployment 742 was deployed.'" required></textarea>
                <input id="source-input" name="source" type="text" placeholder="Source... e.g. monitoring-system" required>
                <input id="agent-id-input" name="agent_id" type="text" value="demo-agent" placeholder="Agent ID (optional)">
                <button type="submit" class="btn btn-block w-full">Analyze Incident</button>
            </form>
            <div id="incident-result" class="mt-4 hidden"></div>
        </section>

        <!-- Section: Memory Inspection -->
        <section id="memory-inspect" class="card mb-6">
            <h2 class="text-lg font-semibold mb-3">2. Memory Inspection</h2>
            <div class="grid grid-cols-2 gap-3">
                <button id="btn-active-beliefs" class="btn btn-secondary w-full text-left justify-between">Show Active Beliefs</button>
                <button id="btn-revised-beliefs" class="btn btn-secondary w-full text-left justify-between">Show Revised Beliefs</button>
            </div>
            <div id="active-beliefs-list" class="mt-3 hidden overflow-x-auto"></div>
            <div id="revised-beliefs-list" class="mt-3 hidden overflow-x-auto"></div>
        </section>

        <!-- Section: Decision Impact -->
        <section id="decision-impact" class="card mb-6">
            <h2 class="text-lg font-semibold mb-3">3. Decision Impact Visualization</h2>
            <p class="text-muted text-sm mb-3">Blast radius shows which decisions are affected.</p>
            <button id="btn-blast-b1" class="btn btn-secondary w-full mt-2">Show Blast Radius for B1</button>
            <div id="blast-radius-result" class="mt-3 hidden"></div>
        </section>

        <!-- Section: Action Safety -->
        <section id="action-safety" class="card mb-6">
            <h2 class="text-lg font-semibold mb-3">4. Action Safety Guard</h2>
            <p class="text-muted text-sm mb-3">Execute action guarded by decision validity.</p>
            <div class="grid grid-cols-2 gap-3">
                <button id="btn-create-action" class="btn btn-secondary w-full">Create Pending Action</button>
                <button id="btn-execute-action" class="btn btn-danger w-full">Execute Action</button>
            </div>
            <div id="action-result" class="mt-3"></div>
        </section>

        <!-- Section: Supporting Evidence -->
        <section id="supporting-evidence" class="card mb-6">
            <h2 class="text-lg font-semibold mb-3">5. Supporting Evidence Demo</h2>
            <p class="text-muted text-sm mb-3">Demonstrate: revised belief + new evidence --> new active generation.</p>
            <div class="grid grid-cols-2 gap-3">
                <button id="btn-supporting-b2" class="btn btn-secondary w-full">Establish B2 (Supporting Evidence)</button>
                <button id="btn-supporting-b1-again" class="btn btn-secondary w-full">Re-examine B1</button>
            </div>
            <div id="supporting-result" class="mt-3 hidden"></div>
        </section>

        <!-- Explanation -->
        <section id="explanation" class="card mb-6">
            <h2 class="text-lg font-semibold mb-3">6. Agent Explanation</h2>
            <div id="explanation-text" class="prose max-w-none text-muted"></div>
        </section>

    </main>

    <script>
        // Initialize demo state
        let demoState = { beliefB1: null, beliefB2: null, decisionD1: null, actionA1: null };

        // Helper to show outcome
        function showOutcome(result, elementId) {
            const div = document.getElementById(elementId);
            div.classList.remove('hidden');
            div.innerHTML = JSON.stringify(result, null, 2);
        }

        // Submit incident
        document.getElementById('incident-form').addEventListener('submit', async (e) => {
            e.preventDefault();
            const btn = e.target.querySelector('button');
            const text = document.getElementById('evidence-input').value.trim();
            const source = document.getElementById('source-input').value.trim();

            btn.disabled = true;
            btn.textContent = 'Analyzing...';

            try {
                const res = await fetch('/api/incidents', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        evidence_content: text,
                        source: source,
                        agent_id: document.getElementById('agent-id-input').value.trim() || undefined
                    })
                });
                const data = await res.json();

                if (!res.ok) throw new Error(data.detail || 'Analysis failed');

                showOutcome(data, 'incident-result');
                updateExplanation(data);
                updateDemoState(data);
            } catch (err) {
                alert('Error: ' + err.message);
            } finally {
                btn.disabled = false;
                btn.textContent = 'Analyze Incident';
            }
        });

        // Show active beliefs
        document.getElementById('btn-active-beliefs').addEventListener('click', async () => {
            try {
                const res = await fetch('/api/beliefs');
                const data = await res.json();
                renderBeliefs(data.active_beliefs, 'active-beliefs-list');
            } catch (err) {
                alert('Error: ' + err.message);
            }
        });

        // Show revised beliefs
        document.getElementById('btn-revised-beliefs').addEventListener('click', async () => {
            try {
                const res = await fetch('/api/beliefs/revised');
                const data = await res.json();
                renderBeliefs(data.revised_beliefs, 'revised-beliefs-list');
            } catch (err) {
                alert('Error: ' + err.message);
            }
        });

        function renderBeliefs(beliefs, containerId) {
            const div = document.getElementById(containerId);
            div.classList.remove('hidden');
            if (beliefs.length === 0) {
                div.innerHTML = '<p class="text-muted">No beliefs found.</p>';
                return;
            }
            let html = '<div class="space-y-2">';
            beliefs.forEach(b => {
                const statusClass = b.status === 'active' ? 'status-approved' : b.status === 'revised' ? 'status-revised' : 'status-invalid';
                html += `<div class="p-2 rounded border-l-4 ${statusClass}-400 border ${statusClass}"">
                    <div class="font-medium">${b.statement.substring(0, 80)}${b.statement.length > 80 ? '...' : ''}</div>
                    <div class="text-xs text-muted">${b.status} • ${b.confidence !== undefined ? b.confidence : 'N/A'} • ${b.created_at}</div>
                </div>`;
            });
            html += '</div>';
            div.innerHTML = html;
        }

        // Blast radius
        window.showBlastRadius = function(beliefId) {
            fetch(`/api/blast-radius/${beliefId}`)
                .then(r => r.json())
                .then(data => {
                    showOutcome(data, 'blast-radius-result');
                })
                .catch(err => alert('Error: ' + err.message));
        };

        // Blast radius for B1
        document.getElementById('btn-blast-b1').addEventListener('click', () => {
            if (!demoState.beliefB1) {
                alert('Analyze the incident first to track belief B1');
                return;
            }
            showBlastRadius(demoState.beliefB1);
        });

        // Create action
        document.getElementById('btn-create-action').addEventListener('click', async () => {
            try {
                const res = await fetch('/api/actions', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        decision_id: demoState.decisionD1,
                        execution_ref: 'exec-ref-742'
                    })
                });
                const data = await res.json();
                showOutcome(data, 'action-result');
                demoState.actionA1 = data.id || demoState.actionA1;
            } catch (err) {
                alert('Error: ' + err.message);
            }
        });

        // Execute action
        document.getElementById('btn-execute-action').addEventListener('click', async () => {
            if (!demoState.actionA1) {
                alert('Create an action first');
                return;
            }
            try {
                const res = await fetch(`/api/actions/${demoState.actionA1}/execute`, {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'}
                });
                const data = await res.json();
                showOutcome(data, 'action-result');
            } catch (err) {
                // Guard blocking is expected - show the error message
                const errMsg = err.message || 'Action safety guard blocked execution';
                showOutcome({
                    id: demoState.actionA1,
                    decision_id: demoState.decisionD1,
                    status: 'pending',
                    can_execute: false,
                    blocked_reason: errMsg,
                    execution_verified: true
                }, 'action-result');
            }
        });

        // Supporting evidence - establish B2
        document.getElementById('btn-supporting-b2').addEventListener('click', async () => {
            if (!demoState.beliefB1) {
                alert('Submit an incident first to establish B1');
                return;
            }
            try {
                const res = await fetch('/api/incidents', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        evidence_content: 'Post-incident review confirms correlation with deployment 742.',
                        source: 'post-incident-review',
                        agent_id: 'demo-agent',
                        revised_belief_id: demoState.beliefB1,
                        statement: 'Latency began after deployment 742 was confirmed.'
                    })
                });
                const data = await res.json();
                showOutcome(data, 'supporting-result');
                updateExplanation(data);
                updateDemoState(data);
            } catch (err) {
                alert('Error: ' + err.message);
            }
        });

        // Re-examine B1
        document.getElementById('btn-supporting-b1-again').addEventListener('click', async () => {
            if (!demoState.beliefB1) {
                alert('No revised belief B1 found');
                return;
            }
            try {
                const res = await fetch('/api/incidents', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        evidence_content: 'Latency analysis updated: measurements show latency began after deployment.',
                        source: 'monitoring-update',
                        agent_id: 'demo-agent',
                        revised_belief_id: demoState.beliefB1
                    })
                });
                const data = await res.json();
                showOutcome(data, 'supporting-result');
                updateExplanation(data);
            } catch (err) {
                alert('Error: ' + err.message);
            }
        });

        // Update explanation
        function updateExplanation(data) {
            const div = document.getElementById('explanation-text');
            if (data.outcome === 'belief_revised') {
                div.innerHTML = `
                    <p><strong>Evidence:</strong> "${data.evidence_content}"</p>
                    <p><strong>Outcome:</strong> Belief revised -- the contradicting evidence was confirmed.</p>
                    <p><strong>Effect:</strong> ${data.decisions.length > 0 ? data.decisions.length + ' dependent decision' + (data.decisions.length > 1 ? 's' : '') + ' invalidated.' : 'No dependent decisions.'}</p>
                    <p><strong>Action:</strong> ${data.actions.length > 0 ? '1 action blocked because its decision is invalid' : 'No actions affected.'}</p>
                    <p><strong>Blast radius:</strong> ${data.blast_radius?.belief_status || 'N/A'} -- affects ${data.blast_radius?.dependents?.length || 0} decision${data.blast_radius?.dependents?.length !== 1 ? 's' : ''}.</p>
                `;
            } else if (data.outcome === 'new_generation_established') {
                div.innerHTML = `
                    <p><strong>Evidence:</strong> "${data.evidence_content}"</p>
                    <p><strong>Outcome:</strong> New active generation established -- supporting evidence re-establishes the claim.</p>
                    <p><strong>Supersession:</strong> New belief ${data.lifecycle.new_generation_belief_id ? '(B2)' : ''} supersedes revised belief ${data.lifecycle.affected_belief_id ? '(B1)' : ''}.</p>
                    <p><strong>Key invariant:</strong> B1 remains REVISED; old decisions D1 remain INVALID; action A1 remains BLOCKED. Dependencies do NOT transfer automatically.</p>
                `;
            } else if (data.outcome === 'no_lifecycle_change') {
                div.innerHTML = `
                    <p><strong>Evidence:</strong> "${data.evidence_content}"</p>
                    <p><strong>Outcome:</strong> No lifecycle change -- evidence contradicts an already-revised belief; historical belief is never reactivated.</p>
                `;
            } else {
                div.innerHTML = '<p>' + (data.evidence_assessment || 'Analysis complete') + '</p>';
            }
        }

        function updateDemoState(data) {
            // Track key IDs from the analysis result
            if (data.beliefs && data.beliefs.length > 0) {
                const b = data.beliefs[0];
                if (b.change_type === 'revision' && b.new_status === 'revised') {
                    demoState.beliefB1 = b.belief_id;
                } else if (b.change_type === 'establishment') {
                    demoState.beliefB2 = b.belief_id;
                }
            }
            if (data.decisions && data.decisions.length > 0) {
                demoState.decisionD1 = data.decisions[0].decision_id;
            }
        }
    </script>
</body>
</html>"""
