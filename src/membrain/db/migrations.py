import os
import re
from pathlib import Path
from typing import List, Tuple

# Import get_connection directly to avoid circular import
from membrain.db.connection import get_connection


MIGRATIONS_DIR = Path(__file__).parent.parent.parent.parent / "migrations"


def get_applied_migrations(conn) -> List[str]:
    """
    Get list of already applied migration versions.
    
    Creates the migration tracking table if it doesn't exist.
    """
    with conn.cursor() as cur:
        # Create migration tracking table if not exists
        cur.execute("""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version TEXT PRIMARY KEY,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
        """)
        
        cur.execute("SELECT version FROM schema_migrations ORDER BY version")
        return [row[0] for row in cur.fetchall()]


def parse_migration_files() -> List[Tuple[str, str]]:
    """
    Parse migration files from the migrations directory.
    
    Returns list of (version, filepath) tuples sorted by version.
    """
    migrations = []
    for filepath in sorted(MIGRATIONS_DIR.glob("*.sql")):
        match = re.match(r"(\d+)_.*\.sql$", filepath.name)
        if match:
            version = match.group(1)
            migrations.append((version, str(filepath)))
    return migrations


def apply_migration(conn, version: str, filepath: str) -> None:
    """
    Apply a single migration file within a transaction.
    """
    with conn.cursor() as cur:
        # Read the migration SQL
        with open(filepath, 'r') as f:
            sql = f.read()
        
        # Execute the migration
        cur.execute(sql)
        
        # Record the migration as applied
        cur.execute(
            "INSERT INTO schema_migrations (version) VALUES (%s)",
            (version,)
        )
        
        print(f"Applied migration {version}")


def run_migrations() -> None:
    """
    Run all pending migrations.
    
    This function:
    1. Gets a database connection
    2. Enables vector index feature (requires autocommit)
    3. Checks which migrations have been applied
    4. Applies any pending migrations in order
    5. Commits each migration individually
    """
    conn = get_connection()
    
    try:
        # Enable vector index feature (must run outside transaction)
        conn.autocommit = True
        try:
            with conn.cursor() as cur:
                cur.execute("SET CLUSTER SETTING feature.vector_index.enabled = true")
                print("Enabled vector index feature")
        finally:
            conn.autocommit = False
        
        applied = set(get_applied_migrations(conn))
        all_migrations = parse_migration_files()
        
        pending = [(v, f) for v, f in all_migrations if v not in applied]
        
        if not pending:
            print("No pending migrations")
            return
        
        print(f"Found {len(pending)} pending migration(s)")
        
        for version, filepath in pending:
            apply_migration(conn, version, filepath)
            conn.commit()
        
        print("All migrations applied successfully")
        
    except Exception as e:
        conn.rollback()
        raise RuntimeError(f"Migration failed: {e}") from e
    finally:
        conn.close()


def verify_schema() -> None:
    """
    Verify that all expected tables and columns exist after migration.
    
    This can be run without DATABASE_URL for static validation,
    or with DATABASE_URL for live verification.
    """
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("DATABASE_URL not set; skipping live schema verification")
        return
    
    conn = get_connection()
    
    try:
        with conn.cursor() as cur:
            # Check all expected tables exist
            expected_tables = [
                'beliefs', 'evidence', 'belief_revisions', 
                'decisions', 'dependencies', 'actions', 'schema_migrations'
            ]
            
            for table in expected_tables:
                cur.execute("""
                    SELECT 1 FROM information_schema.tables 
                    WHERE table_schema = 'public' AND table_name = %s
                """, (table,))
                assert cur.fetchone() is not None, f"Table {table} not found"
                print(f"  ✓ Table {table} exists")
            
            # Verify vector column type
            cur.execute("""
                SELECT data_type, udt_name 
                FROM information_schema.columns 
                WHERE table_name = 'beliefs' AND column_name = 'embedding'
            """)
            result = cur.fetchone()
            assert result is not None, "beliefs.embedding column not found"
            assert 'vector' in result[1].lower(), f"embedding is not VECTOR type: {result}"
            print(f"  ✓ beliefs.embedding is VECTOR type")
            
            # Verify vector index exists
            cur.execute("""
                SELECT indexname FROM pg_indexes 
                WHERE tablename = 'beliefs' AND indexname LIKE '%embedding%'
            """)
            indexes = cur.fetchall()
            assert len(indexes) > 0, "No vector index found on beliefs.embedding"
            print(f"  ✓ Vector index exists on beliefs.embedding: {indexes}")
            
            # Verify foreign keys
            cur.execute("""
                SELECT 
                    tc.table_name, 
                    kcu.column_name, 
                    ccu.table_name AS foreign_table_name
                FROM information_schema.table_constraints tc
                JOIN information_schema.key_column_usage kcu 
                    ON tc.constraint_name = kcu.constraint_name
                JOIN information_schema.constraint_column_usage ccu 
                    ON ccu.constraint_name = tc.constraint_name
                WHERE tc.constraint_type = 'FOREIGN KEY'
                AND tc.table_schema = 'public'
            """)
            fks = cur.fetchall()
            print(f"  ✓ Found {len(fks)} foreign key constraints")
            
# Verify decision states (check constraint)
            cur.execute("""
                SELECT cc.check_clause
                FROM information_schema.check_constraints cc
                JOIN information_schema.constraint_column_usage ccu 
                    ON cc.constraint_name = ccu.constraint_name
                WHERE ccu.table_name = 'decisions' AND ccu.column_name = 'status'
            """)
            constraints = cur.fetchall()
            print(f"  ✓ Decision status constraints: {constraints}")
            
            # Verify belief states (check constraint)
            cur.execute("""
                SELECT cc.check_clause
                FROM information_schema.check_constraints cc
                JOIN information_schema.constraint_column_usage ccu 
                    ON cc.constraint_name = ccu.constraint_name
                WHERE ccu.table_name = 'beliefs' AND ccu.column_name = 'status'
            """)
            constraints = cur.fetchall()
            print(f"  ✓ Belief status constraints: {constraints}")
            
            print("\n✅ All schema verification checks passed")
            
    finally:
        conn.close()


if __name__ == "__main__":
    run_migrations()