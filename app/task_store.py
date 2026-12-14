import json
import sqlite3

from pathlib import Path
from contextlib import contextmanager


# 1. 数据库路径
BASE_DIR = Path(__file__).resolve().parents[1]

RUNTIME_DIR = BASE_DIR / "runtime"

RUNTIME_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DB_PATH = RUNTIME_DIR / "tasks.sqlite"


# 2. 管理数据库连接
@contextmanager
def database():

    conn = sqlite3.connect(
        str(DB_PATH),
        timeout=10
    )

    try:

        with conn:
            yield conn

    finally:

        conn.close()


# 3. 初始化数据库
def init_db():

    with database() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS approval_events (
                approval_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                approved INTEGER NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)


# 4. 保存或更新任务
def save_task(task_id, task):

    payload = json.dumps(
        task,
        ensure_ascii=False
    )

    with database() as conn:

        conn.execute("""
            INSERT INTO tasks (task_id, payload)
            VALUES (?, ?)

            ON CONFLICT(task_id)
            DO UPDATE SET payload = excluded.payload
        """, (task_id, payload))


# 5. 查询任务
def get_task(task_id):

    with database() as conn:

        row = conn.execute("""
            SELECT payload
            FROM tasks
            WHERE task_id = ?
        """, (task_id,)).fetchone()

    if row is None:
        return None

    return json.loads(row[0])


# 6. 接收人工审批
def claim_approval(
    task_id,
    approval_id,
    approved
):

    with database() as conn:

        conn.execute("BEGIN IMMEDIATE")

        row = conn.execute("""
            SELECT payload
            FROM tasks
            WHERE task_id = ?
        """, (task_id,)).fetchone()

        if row is None:
            return "not_found"

        task = json.loads(row[0])

        if task["status"] != "waiting_approval":
            return "invalid_status"

        if task["approval_id"] != approval_id:
            return "invalid_approval"

        task["status"] = "running"

        payload = json.dumps(
            task,
            ensure_ascii=False
        )

        conn.execute("""
            UPDATE tasks
            SET payload = ?
            WHERE task_id = ?
        """, (payload, task_id))

        conn.execute("""
            INSERT INTO approval_events (
                approval_id,
                task_id,
                approved
            )
            VALUES (?, ?, ?)
        """, (
            approval_id,
            task_id,
            int(approved)
        ))

        return "ok"


# 7. 初始化
init_db()