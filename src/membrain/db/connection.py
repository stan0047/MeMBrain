import os
import psycopg
from psycopg import sql

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def get_connection():
    """
    Create a new database connection using DATABASE_URL from environment.
    
    Returns:
        psycopg.Connection: A new connection to CockroachDB.
        
    Raises:
        RuntimeError: If DATABASE_URL is not set.
        psycopg.OperationalError: If connection fails.
    """
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is not set")
    
    return psycopg.connect(database_url)


def health_check(conn=None):
    """
    Execute a simple health check query (SELECT 1) against the database.
    
    Args:
        conn: Optional existing connection. If not provided, creates a new one.
        
    Returns:
        bool: True if health check passes, False otherwise.
        
    Raises:
        RuntimeError: If DATABASE_URL is not set and no connection provided.
        psycopg.OperationalError: If query fails.
    """
    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True
    
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            result = cur.fetchone()
            return result is not None and result[0] == 1
    finally:
        if should_close:
            conn.close()