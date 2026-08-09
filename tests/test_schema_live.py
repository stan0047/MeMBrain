import os
import pytest
from membrain.db.connection import get_connection
from membrain.db.migrations import run_migrations, verify_schema


@pytest.mark.integration
def test_run_migrations_live():
    """Integration test: apply migrations to a real CockroachDB cluster.
    
    This test is skipped if DATABASE_URL is not configured.
    """
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        pytest.skip("DATABASE_URL not configured; skipping live migration test")
    
    # Run migrations
    run_migrations()
    
    # Verify schema after migration
    verify_schema()


@pytest.mark.integration
def test_migrations_idempotent():
    """Integration test: running migrations twice should be safe.
    
    This test is skipped if DATABASE_URL is not configured.
    """
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        pytest.skip("DATABASE_URL not configured; skipping live migration test")
    
    # Run migrations first time
    run_migrations()
    
    # Run migrations second time - should be no-op
    run_migrations()
    
    # Verify schema still correct
    verify_schema()


@pytest.mark.integration
def test_foreign_key_enforcement():
    """Integration test: verify foreign key constraints are enforced.
    
    This test is skipped if DATABASE_URL is not configured.
    """
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        pytest.skip("DATABASE_URL not configured; skipping live FK test")
    
    conn = get_connection()
    
    try:
        with conn.cursor() as cur:
            # Try to insert evidence with non-existent belief_id - should fail
            with pytest.raises(Exception) as exc_info:
                cur.execute("""
                    INSERT INTO evidence (id, belief_id, content, supports, source, agent_id)
                    VALUES (gen_random_uuid(), gen_random_uuid(), 'test', true, 'test', 'test')
                """)
            conn.rollback()
            
            # Verify it's a foreign key violation
            assert "foreign key" in str(exc_info.value).lower() or \
                   "23503" in str(exc_info.value), \
                f"Expected FK violation, got: {exc_info.value}"
            
            print("  ✓ Foreign key constraint enforced on evidence.belief_id")
            
    finally:
        conn.close()


@pytest.mark.integration
def test_vector_column_type():
    """Integration test: verify beliefs.embedding is VECTOR(1024)."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        pytest.skip("DATABASE_URL not configured; skipping live vector test")
    
    conn = get_connection()
    
    try:
        with conn.cursor() as cur:
            # Check column type
            cur.execute("""
                SELECT data_type, udt_name 
                FROM information_schema.columns 
                WHERE table_name = 'beliefs' AND column_name = 'embedding'
            """)
            result = cur.fetchone()
            assert result is not None
            assert 'vector' in result[1].lower()
            
            print(f"  ✓ beliefs.embedding type: {result}")
            
            # Try inserting a vector to verify it works
            # Use a simple 1024-dim vector (all zeros)
            test_vector = "[" + ",".join(["0.0"] * 1024) + "]"
            cur.execute("""
                INSERT INTO beliefs (statement, confidence, status, embedding)
                VALUES (%s, %s, %s, %s::vector)
                RETURNING id
            """, ("Test belief", 0.5, "active", test_vector))
            
            result = cur.fetchone()
            assert result is not None
            belief_id = result[0]
            
            # Clean up
            cur.execute("DELETE FROM beliefs WHERE id = %s", (belief_id,))
            conn.commit()
            
            print("  ✓ Vector insert and delete works")
            
    finally:
        conn.close()


@pytest.mark.integration
def test_vector_index_exists():
    """Integration test: verify vector index was created."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        pytest.skip("DATABASE_URL not configured; skipping live vector index test")
    
    conn = get_connection()
    
    try:
        with conn.cursor() as cur:
            # Check for vector index on beliefs.embedding
            cur.execute("""
                SELECT indexname, indexdef 
                FROM pg_indexes 
                WHERE tablename = 'beliefs' 
                AND indexname LIKE '%embedding%'
            """)
            indexes = cur.fetchall()
            
            assert len(indexes) > 0, "No vector index found on beliefs.embedding"
            
            for idx_name, idx_def in indexes:
                print(f"  ✓ Index: {idx_name}")
                print(f"    Definition: {idx_def}")
                assert "vector_cosine_ops" in idx_def.lower(), \
                    f"Index should use vector_cosine_ops: {idx_def}"
            
    finally:
        conn.close()