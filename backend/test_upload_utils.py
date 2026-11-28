"""Regression tests: a SINGLE attached image must not 422.

FastAPI rejects one file sent to a parameter declared as
`Optional[List[UploadFile]] = File(None)` with 422 "Input should be a valid
list". /search/intelligent therefore parses the multipart form manually via
upload_utils.collect_upload_files. These tests pin that behaviour with a
minimal FastAPI app (no torch / catalog needed):

    pytest backend/test_upload_utils.py
"""
import io

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.testclient import TestClient

from upload_utils import collect_upload_files

app = FastAPI()


@app.post("/probe")
async def probe(
    request: Request,
    file: UploadFile = File(None),
    image: UploadFile = File(None),
    query: str = Form(""),
):
    files = await collect_upload_files(request, file, image)
    return {"query": query, "n": len(files)}


client = TestClient(app)


def _jpeg(name="img.jpg"):
    return ("files", (name, io.BytesIO(b"\xff\xd8-fake-jpeg-"), "image/jpeg"))


def test_single_image_under_files_is_accepted():
    """The exact case that 422'd before the fix: one photo + text."""
    r = client.post("/probe", data={"query": "but i want it in black"},
                    files=[_jpeg()])
    assert r.status_code == 200, r.text
    assert r.json() == {"query": "but i want it in black", "n": 1}


def test_multiple_images_under_files_are_accepted():
    r = client.post("/probe", data={"query": ""}, files=[_jpeg("a.jpg"), _jpeg("b.jpg")])
    assert r.status_code == 200
    assert r.json()["n"] == 2


def test_no_files_is_accepted():
    r = client.post("/probe", data={"query": "black sofa"})
    assert r.status_code == 200
    assert r.json() == {"query": "black sofa", "n": 0}


def test_legacy_single_file_field_is_accepted():
    r = client.post("/probe", files={"file": ("x.jpg", io.BytesIO(b"j"), "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["n"] == 1


def test_legacy_image_alias_is_accepted():
    r = client.post("/probe", files={"image": ("y.jpg", io.BytesIO(b"j"), "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["n"] == 1
