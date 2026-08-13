import os
import pytest

# Static tests that don't require DATABASE_URL
# These test the migration file structure and SQL syntax


def test_migration_file_exists():
    """Test that the initial migration file exists."""
    migration_path = os.path.join(
        os.path.dirname(__file__), "..", "migrations", "001_initial_schema.sql"
    )
    assert os.path.exists(migration_path), "Migration file 001_initial_schema.sql not found"


def test_migration_has_required_tables():
    """Test that the migration creates all required tables."""
    migration_path = os.path.join(
        os.path.dirname(__file__), "..", "migrations", "001_initial_schema.sql"
    )
    
    with open(migration_path, 'r') as f:
        sql = f.read()
    
    required_tables = [
        "beliefs",
        "evidence", 
        "belief_revisions",
        "decisions",
        "dependencies",
        "actions"
    ]
    # schema_migrations is created by the migration runner, not in the SQL file
    
    for table in required_tables:
        # Check for CREATE TABLE statement
        assert f"CREATE TABLE {table}" in sql, f"Missing CREATE TABLE {table}"


def test_decision_reconsiderations_migration_exists():
    """Test that the decision reconsiderations migration exists."""
    migration_path = os.path.join(
        os.path.dirname(__file__), "..", "migrations", "002_decision_reconsiderations.sql"
    )
    assert os.path.exists(migration_path), "Migration file 002_decision_reconsiderations.sql not found"


def test_decision_reconsiderations_schema():
    """Test that decision reconsiderations preserve explicit review state."""
    migration_path = os.path.join(
        os.path.dirname(__file__), "..", "migrations", "002_decision_reconsiderations.sql"
    )

    with open(migration_path, 'r') as f:
        sql = f.read()

    assert "CREATE TABLE decision_reconsiderations" in sql
    assert "decision_id UUID NOT NULL REFERENCES decisions (id) ON DELETE RESTRICT" in sql
    assert "belief_id UUID NOT NULL REFERENCES beliefs (id) ON DELETE RESTRICT" in sql
    assert "revision_id UUID NOT NULL REFERENCES belief_revisions (id) ON DELETE RESTRICT" in sql
    assert "status IN ('open', 'resolved')" in sql


def test_beliefs_table_has_vector_column():
    """Test that beliefs table has VECTOR(1024) embedding column."""
    migration_path = os.path.join(
        os.path.dirname(__file__), "..", "migrations", "001_initial_schema.sql"
    )
    
    with open(migration_path, 'r') as f:
        sql = f.read()
    
    # Check for VECTOR(1024) - corrected dimension per Titan Text Embeddings V2
    assert "embedding VECTOR(1024)" in sql, "beliefs.embedding should be VECTOR(1024)"
    
    # Check for vector index with cosine ops
    assert "vector_cosine_ops" in sql, "Vector index should use vector_cosine_ops for cosine similarity"
    assert "CREATE VECTOR INDEX" in sql, "Should have CREATE VECTOR INDEX statement"


def test_decision_states():
    """Test that decisions table uses the correct state machine."""
    migration_path = os.path.join(
        os.path.dirname(__file__), "..", "migrations", "001_initial_schema.sql"
    )
    
    with open(migration_path, 'r') as f:
        sql = f.read()
    
    # Check for correct decision states (no review_required ambiguity)
    assert "status IN ('proposed', 'approved', 'invalid', 'executed')" in sql, \
        "Decision states should be: proposed, approved, invalid, executed"


def test_belief_states():
    """Test that beliefs table uses the correct states."""
    migration_path = os.path.join(
        os.path.dirname(__file__), "..", "migrations", "001_initial_schema.sql"
    )
    
    with open(migration_path, 'r') as f:
        sql = f.read()
    
    # Check for correct belief states
    assert "status IN ('active', 'revised')" in sql, \
        "Belief states should be: active, revised"


def test_confidence_constraints():
    """Test that confidence is constrained to 0.0-1.0 range."""
    migration_path = os.path.join(
        os.path.dirname(__file__), "..", "migrations", "001_initial_schema.sql"
    )
    
    with open(migration_path, 'r') as f:
        sql = f.read()
    normalized_sql = " ".join(sql.split())
    
    # Check for CHECK constraints on confidence
    assert "confidence >= 0.0 AND confidence <= 1.0" in normalized_sql, \
        "Confidence should be constrained to 0.0-1.0"


def test_no_cascade_delete_on_evidence():
    """Test that evidence table doesn't use CASCADE DELETE (preserves history)."""
    migration_path = os.path.join(
        os.path.dirname(__file__), "..", "migrations", "001_initial_schema.sql"
    )
    
    with open(migration_path, 'r') as f:
        sql = f.read()
    
    # Evidence should use ON DELETE RESTRICT to preserve history
    assert "ON DELETE RESTRICT" in sql, "Should use RESTRICT to preserve epistemic history"


def test_dependencies_composite_pk():
    """Test that dependencies table has composite primary key."""
    migration_path = os.path.join(
        os.path.dirname(__file__), "..", "migrations", "001_initial_schema.sql"
    )
    
    with open(migration_path, 'r') as f:
        sql = f.read()
    
    assert "PRIMARY KEY (belief_id, decision_id)" in sql, \
        "Dependencies should have composite primary key"


def test_vector_index_enabled_setting():
    """Test that migration enables vector index feature."""
    migration_path = os.path.join(
        os.path.dirname(__file__), "..", "migrations", "001_initial_schema.sql"
    )
    
    with open(migration_path, 'r') as f:
        sql = f.read()
    
    # The SET CLUSTER SETTING is now in the Python migration runner, not the SQL file
    # Check that the migration runner handles it
    runner_path = os.path.join(
        os.path.dirname(__file__), "..", "src", "membrain", "db", "migrations.py"
    )
    with open(runner_path, 'r') as f:
        runner_code = f.read()
    
    assert "feature.vector_index.enabled = true" in runner_code, \
        "Migration runner should enable vector index feature"
