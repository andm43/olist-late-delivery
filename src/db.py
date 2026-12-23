"""Koneksi ke PostgreSQL. Password dibaca dari file .env atau variabel lingkungan, tidak pernah ditulis di kode."""
import os
from pathlib import Path

from sqlalchemy import URL, create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def get_engine() -> Engine:
    _load_dotenv()
    user = os.getenv("PGUSER", "postgres")
    password = os.getenv("PGPASSWORD", "")
    host = os.getenv("PGHOST", "localhost")
    port = os.getenv("PGPORT", "5432")
    db = os.getenv("PGDATABASE", "olist")
    # URL.create aman untuk password yang memuat karakter seperti @ atau /
    engine = create_engine(URL.create("postgresql+psycopg2", user, password, host, int(port), db))
    try:
        with engine.connect() as conn:
            conn.execute(text("select 1"))
    except OperationalError as exc:
        raise SystemExit(
            "Gagal terhubung ke PostgreSQL. Cek: (1) servis PostgreSQL berjalan, "
            f"(2) database '{db}' sudah dibuat, (3) PGPASSWORD di file .env benar.\n"
            f"Detail: {exc.orig}"
        ) from None
    return engine
