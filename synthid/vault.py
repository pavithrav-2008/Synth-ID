"""Encrypted verification records (workflow step 5).

One record per protected file, a few hundred bytes each, AES-256-GCM encrypted:
    {id, owner, owner_tag, modality, sha256 (of the protected file), wm_key_id, seed,
     created, expires}
No pixels, no audio, no original-file hash is kept. The store lives in ``$SYNTHID_HOME``
(default ``~/.synthid``):
    master.key     32 random bytes, created on first use, file mode 0600
    records.jsonl  one encrypted record per line

The watermark key is derived from the master key (HKDF), so detection works on any machine
holding the same master key; set ``SYNTHID_WM_KEY`` (hex) to share only the watermark key with
a verifier who should not be able to read the records.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

DEFAULT_RETENTION_DAYS = 365


def _home() -> Path:
    return Path(os.environ.get("SYNTHID_HOME", Path.home() / ".synthid")).expanduser()


def _hkdf(master: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=b"synthid-v1", info=info).derive(master)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Vault:
    def __init__(self, home: Optional[os.PathLike] = None):
        self.home = Path(home) if home else _home()
        self.home.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.home, 0o700)
        except OSError:
            pass
        self.key_path = self.home / "master.key"
        self.records_path = self.home / "records.jsonl"
        self._master = self._load_master()
        self._aead = AESGCM(_hkdf(self._master, b"records"))

    # ------------------------------------------------------------------ keys
    def _load_master(self) -> bytes:
        if self.key_path.exists():
            k = self.key_path.read_bytes()
            if len(k) != 32:
                raise ValueError(f"{self.key_path} is not a 32-byte key")
            return k
        k = secrets.token_bytes(32)
        fd = os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(k)
        return k

    @property
    def wm_key(self) -> bytes:
        env = os.environ.get("SYNTHID_WM_KEY")
        return bytes.fromhex(env) if env else _hkdf(self._master, b"watermark")

    @property
    def wm_key_id(self) -> str:
        return hashlib.sha256(self.wm_key).hexdigest()[:12]

    def owner_tag(self, owner: str) -> int:
        """Stable 32-bit tag for an owner name (keyed, so tags do not reveal the name)."""
        d = hmac.new(_hkdf(self._master, b"owner-tag"), owner.strip().lower().encode(), hashlib.sha256).digest()
        return int.from_bytes(d[:4], "big")

    # ------------------------------------------------------------------ records
    def _seal(self, rec: Dict) -> str:
        nonce = secrets.token_bytes(12)
        ct = self._aead.encrypt(nonce, json.dumps(rec, separators=(",", ":")).encode(), rec["id"].encode())
        return json.dumps({"id": rec["id"], "n": base64.b64encode(nonce).decode(), "c": base64.b64encode(ct).decode()})

    def _open(self, line: str) -> Dict:
        o = json.loads(line)
        pt = self._aead.decrypt(base64.b64decode(o["n"]), base64.b64decode(o["c"]), o["id"].encode())
        return json.loads(pt)

    def _lines(self) -> List[str]:
        if not self.records_path.exists():
            return []
        return [l for l in self.records_path.read_text().splitlines() if l.strip()]

    def _rewrite(self, lines: Iterable[str]) -> None:
        tmp = self.records_path.with_suffix(".tmp")
        tmp.write_text("".join(l + "\n" for l in lines))
        os.replace(tmp, self.records_path)

    def add(self, owner: str, modality: str, sha256: str, seed: int,
            retention_days: Optional[float] = DEFAULT_RETENTION_DAYS, extra: Optional[Dict] = None) -> Dict:
        now = time.time()
        rec = {"id": uuid.uuid4().hex[:16], "owner": owner, "owner_tag": self.owner_tag(owner),
               "modality": modality, "sha256": sha256, "wm_key_id": self.wm_key_id, "seed": int(seed),
               "created": int(now), "expires": int(now + retention_days * 86400) if retention_days else None}
        if extra:
            rec.update(extra)
        line = self._seal(rec)
        with open(self.records_path, "a") as f:
            f.write(line + "\n")
        try:
            os.chmod(self.records_path, 0o600)
        except OSError:
            pass
        rec["_stored_bytes"] = len(line)
        return rec

    def records(self, include_expired: bool = False) -> List[Dict]:
        now = time.time()
        out = []
        for l in self._lines():
            r = self._open(l)
            if include_expired or not r.get("expires") or r["expires"] > now:
                out.append(r)
        return out

    def find(self, sha256: Optional[str] = None, owner_tag: Optional[int] = None) -> List[Dict]:
        return [r for r in self.records()
                if (sha256 is None or r["sha256"] == sha256) and (owner_tag is None or r["owner_tag"] == owner_tag)]

    def delete(self, record_id: Optional[str] = None, owner: Optional[str] = None) -> int:
        """Delete one record, or every record of an owner (user-initiated deletion)."""
        if not record_id and not owner:
            raise ValueError("give a record id or an owner")
        keep, n = [], 0
        tag = self.owner_tag(owner) if owner else None
        for l in self._lines():
            r = self._open(l)
            if (record_id and r["id"] == record_id) or (tag is not None and r["owner_tag"] == tag):
                n += 1
            else:
                keep.append(l)
        self._rewrite(keep)
        return n

    def purge_expired(self) -> int:
        now = time.time()
        keep, n = [], 0
        for l in self._lines():
            r = self._open(l)
            if r.get("expires") and r["expires"] <= now:
                n += 1
            else:
                keep.append(l)
        self._rewrite(keep)
        return n
