"""
upload_utils.py - multipart upload collection for /search/intelligent.

WHY THIS EXISTS
---------------
FastAPI (at least up to 0.104.x, which the Modal image pins) rejects a
request that attaches exactly ONE file to a parameter declared as
`Optional[List[UploadFile]] = File(None)` with 422
"Input should be a valid list": a single multipart value arrives as a
scalar, not a list. Users search with a single photo most of the time, so
the repeated "files" field is parsed manually from the request instead.
Starlette caches the parsed form, so the declared Form(...) parameters
(query, top_k, ...) keep working unchanged.
"""
from typing import Any, List, Optional

from fastapi import Request, UploadFile


def _is_upload(value: Any) -> bool:
    return hasattr(value, "read")


async def collect_upload_files(
    request: Request,
    legacy_file: Optional[UploadFile] = None,
    legacy_image: Optional[UploadFile] = None,
) -> List[Any]:
    """
    Collect image uploads from the repeated "files" field plus the legacy
    single "file" / "image" fields, in that order. Returns [] on any parse
    failure (never raises).
    """
    files: List[Any] = []
    try:
        form = await request.form()
        files.extend(v for v in form.getlist("files") if _is_upload(v))
    except Exception:
        files = []
    for legacy in (legacy_file, legacy_image):
        if legacy is not None:
            files.append(legacy)
    return files
