"""Private gallery writer. Run only inside an image_work slot."""

from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from uuid import uuid4
import os
import re
import shutil
import sqlite3
import stat

from PIL import Image

LIMIT = 10 * 1024**3
RESERVE = 5 * 1024**3
SCHEMA = """
CREATE TABLE IF NOT EXISTS assets(
    hash TEXT PRIMARY KEY, mime TEXT, width INTEGER, height INTEGER, size INTEGER,
    original BLOB, thumb BLOB);
CREATE TABLE IF NOT EXISTS works(
    id TEXT PRIMARY KEY, hash TEXT REFERENCES assets(hash), created_at INTEGER,
    kind TEXT, model TEXT, stream_id TEXT, chat_name TEXT, prompt TEXT, duration_ms INTEGER,
    favorite INTEGER DEFAULT 0, share_hash TEXT DEFAULT '', share_until INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS works_recent ON works(created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS works_favorite ON works(favorite, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS works_stream ON works(stream_id, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS works_asset ON works(hash);
CREATE INDEX IF NOT EXISTS works_share ON works(share_hash);
"""


def redact_prompt(text: str) -> str:
    return re.sub(r'(?i)\b(?:https?://\S+|data:image/\S+|sk-[\w-]+|bearer\s+\S+|'
                  r'(?:api[_-]?key|token|password)["\']?\s*[:=]\s*\S+)', '***', text)


def chat_name(message: dict) -> str:
    info = message.get('message_info')
    if not isinstance(info, dict):
        return ''
    group = info.get('group_info')
    person = info.get('user_info')
    if isinstance(group, dict) and group:
        name = group.get('group_name')
        return name.strip()[:256] if isinstance(name, str) else ''
    if not group and isinstance(person, dict):
        name = person.get('user_nickname')
        if isinstance(name, str) and name.strip():
            return name.strip()[:250] + '的私聊'
    return ''


def _database(data_dir: Path) -> Path:
    directory = data_dir / 'gallery'
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.resolve() != data_dir.resolve() / 'gallery':
        raise ValueError('unsafe gallery directory')
    if os.name == 'posix':
        directory.chmod(0o700)
    path = directory / 'gallery.sqlite3'
    for suffix in ('', '-journal', '-wal', '-shm'):
        candidate = directory / (path.name + suffix)
        try:
            metadata = candidate.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise ValueError('unsafe gallery file')
    if not path.exists():
        try:
            path.touch(mode=0o600, exist_ok=False)
        except FileExistsError:
            # A concurrent first draw may have created it after the checks above.
            if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
                raise ValueError('unsafe gallery file')
    if os.name == 'posix':
        path.chmod(0o600)
    return path


def _status(db: sqlite3.Connection, code: str) -> str:
    db.execute("INSERT OR REPLACE INTO state(key,value) VALUES('last_error',?)", (code,))
    return code


def archive(data_dir: Path, image: bytes, created_at: int, kind: str, model: str,
            stream_id: str, name: str, prompt: str, duration_ms: int) -> str:
    path = _database(Path(data_dir))
    digest = sha256(image).hexdigest()
    with closing(sqlite3.connect(path, timeout=0.15)) as db:
        db.execute('PRAGMA foreign_keys=ON')
        db.executescript(SCHEMA)
        try:
            with Image.open(BytesIO(image)) as source:
                mime = Image.MIME[source.format]
                width, height = source.size
                source.thumbnail((480, 480))
                out = BytesIO()
                source.convert('RGB').save(out, 'JPEG', quality=85)
                thumb = out.getvalue()
            # Serialize quota check, asset deduplication and work creation with other writers.
            with db:
                db.execute('BEGIN IMMEDIATE')
                new = not db.execute('SELECT 1 FROM assets WHERE hash=?', (digest,)).fetchone()
                extra = len(image) + len(thumb) if new else 0
                if shutil.disk_usage(path.parent).free < RESERVE + extra:
                    return _status(db, 'low_disk')
                if new:
                    used, = db.execute('SELECT coalesce(sum(size+length(thumb)),0) FROM assets').fetchone()
                    if used + extra > LIMIT:
                        return _status(db, 'full')
                    db.execute('INSERT INTO assets(hash,mime,width,height,size,original,thumb) VALUES(?,?,?,?,?,?,?)',
                               (digest, mime, width, height, len(image), image, thumb))
                db.execute('INSERT INTO works(id,hash,created_at,kind,model,stream_id,chat_name,prompt,duration_ms) '
                           'VALUES(?,?,?,?,?,?,?,?,?)', (uuid4().hex, digest, created_at, kind, model, stream_id,
                                                        name, redact_prompt(prompt), duration_ms))
                return _status(db, '')
        except Exception:
            with db:
                return _status(db, 'error')
