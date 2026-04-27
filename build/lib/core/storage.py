"""File storage utility – save uploads with collision-safe names and clean up."""

import aiofiles
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile

UPLOAD_DIR = Path("uploads")


class FileStore:
    """Manages physical file uploads and cleanup."""

    def __init__(self, upload_dir: Path = UPLOAD_DIR) -> None:
        self._upload_dir = upload_dir

    async def save_uploaded_file(self, upload_file: UploadFile) -> Path:
        """Persist an uploaded file with a unique prefix to avoid collisions."""
        self._upload_dir.mkdir(parents=True, exist_ok=True)

        original = Path(upload_file.filename or "upload")
        unique_name = f"{uuid4().hex[:8]}_{original.stem}{original.suffix}"
        dest = self._upload_dir / unique_name

        async with aiofiles.open(dest, "wb") as f:
            while chunk := await upload_file.read(1024 * 64):
                await f.write(chunk)

        return dest

    async def cleanup_file(self, file_path: Path) -> None:
        """Remove a file from disk if it exists."""
        if file_path.exists():
            file_path.unlink()
