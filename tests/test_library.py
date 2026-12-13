"""Importing, listing, reading, locating and removing documents through the API."""

import struct
import time

import pytest

from ragstudio import config
from tests.pdfs import handbook, make_pdf


def upload(client, *files):
    response = client.post("/api/documents", files=[("files", f) for f in files])
    assert response.status_code == 200
    return response.json()["job"]


def wait(client, job_id, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == job_id)
        if job["status"] in ("done", "failed", "stopped"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def statuses(job):
    return sorted((r["item"], r["status"], r.get("code")) for r in job["results"])


@pytest.fixture
def book_bytes(tmp_path):
    return handbook(tmp_path / "book.pdf").read_bytes()


@pytest.fixture
def imported(client, book_bytes):
    job = wait(client, upload(client, ("Handbook.pdf", book_bytes, "application/pdf"))["id"])
    return job["results"][0]["id"]


class TestImport:
    def test_pdf_txt_md_and_refusals(self, client, book_bytes, tmp_path):
        scanned = make_pdf(tmp_path / "scan.pdf", [[], []]).read_bytes()      # pages, no text
        job = wait(client, upload(
            client,
            ("Handbook.pdf", book_bytes, "application/pdf"),
            ("folder/poznamky.txt", "Hojení ran probíhá ve fázích.".encode("cp1250"), "text/plain"),
            ("notes.md", b"# Notes\n\nSome *markdown*.", "text/markdown"),
            ("photo.jpg", b"\xff\xd8", "image/jpeg"),
            ("scan.pdf", scanned, "application/pdf"),
            ("broken.pdf", b"%PDF-1.4 nonsense", "application/pdf"),
        )["id"])
        assert job["status"] == "done" and job["done"] == job["total"] == 6
        assert statuses(job) == [
            ("Handbook.pdf", "imported", None), ("broken.pdf", "failed", "unreadable"),
            ("notes.md", "imported", None), ("photo.jpg", "failed", "unsupported_type"),
            ("poznamky.txt", "imported", None), ("scan.pdf", "failed", "no_text"),
        ]
        listing = client.get("/api/documents").json()
        assert listing["totals"]["documents"] == 3
        assert listing["totals"]["pages"] == 4 + 1 + 1
        by_name = {d["filename"]: d for d in listing["documents"]}
        assert by_name["poznamky.txt"]["kind"] == "txt"
        assert by_name["Handbook.pdf"]["title"] == "ACME Handbook"
        assert by_name["Handbook.pdf"]["tokens_est"] > 0
        assert list(config.incoming_dir().iterdir()) == []

    def test_same_file_twice_is_a_duplicate(self, client, book_bytes, imported):
        job = wait(client, upload(client, ("Copy of handbook.pdf", book_bytes, "application/pdf"))["id"])
        assert job["results"] == [{"item": "Copy of handbook.pdf", "status": "duplicate", "id": imported}]
        assert client.get("/api/documents").json()["totals"]["documents"] == 1

    def test_stored_copy_is_named_by_hash(self, client, imported):
        document = client.get(f"/api/documents/{imported}").json()
        assert (config.files_dir() / document["stored_name"]).exists()
        assert document["stored_name"] == document["sha256"] + ".pdf"


class TestRead:
    def test_document_with_pages(self, client, imported):
        document = client.get(f"/api/documents/{imported}").json()
        assert document["page_count"] == 4
        assert [p["page_no"] for p in document["pages"]] == [1, 2, 3, 4]

    def test_raw_and_clean_text(self, client, imported):
        raw = client.get(f"/api/documents/{imported}/text", params={"view": "raw"}).json()["text"]
        clean = client.get(f"/api/documents/{imported}/text").json()["text"]
        assert "ACME Clinical Handbook" in raw and "\r\n" in raw
        assert "ACME Clinical Handbook" not in clean and "international" in clean
        kept = client.get(f"/api/documents/{imported}/text", params={"headers": False}).json()["text"]
        assert "ACME Clinical Handbook" in kept

    def test_locate_a_span_in_clean_text(self, client, imported):
        clean = client.get(f"/api/documents/{imported}/text").json()["text"]
        start = clean.index("international consensus")
        found = client.get(f"/api/documents/{imported}/locate",
                           params={"start": start, "end": start + len("international consensus")}).json()
        assert found["page"] == 2
        assert len(found["rects"]) == 2
        raw = client.get(f"/api/documents/{imported}/text", params={"view": "raw"}).json()["text"]
        assert raw[found["raw_start"]:found["raw_end"]] == "inter￾national consensus"

    def test_locate_on_the_last_page(self, client, imported):
        clean = client.get(f"/api/documents/{imported}/text").json()["text"]
        start = clean.index("Smoking")
        assert client.get(f"/api/documents/{imported}/locate",
                          params={"start": start, "end": start + 7}).json()["page"] == 4

    def test_locate_raw_over_several_pages_boxes_every_page(self, client, imported):
        pages = client.get(f"/api/documents/{imported}").json()["pages"]
        start, end = pages[1]["raw_start"], pages[2]["raw_start"] + 20
        found = client.get(f"/api/documents/{imported}/locate-raw", params={"raw_start": start, "raw_end": end}).json()
        assert (found["page"], found["page_end"]) == (2, 3)
        assert sorted(found["boxes"]) == ["2", "3"] and all(found["boxes"].values())
        assert found["rects"] == found["boxes"]["2"]

    def test_page_image(self, client, imported):
        response = client.get(f"/api/documents/{imported}/pages/2/image", params={"scale": 1.0})
        assert response.headers["content-type"] == "image/png"
        assert struct.unpack(">II", response.content[16:24]) == (595, 842)
        again = client.get(f"/api/documents/{imported}/pages/2/image", params={"scale": 1.0})
        assert again.content == response.content            # served from the cache

    @pytest.mark.parametrize("path, code", [
        ("/api/documents/999", "document_not_found"),
        ("/api/documents/{id}/pages/9/image", "page_not_found"),
    ])
    def test_not_found(self, client, imported, path, code):
        response = client.get(path.format(id=imported))
        assert response.status_code == 404 and response.json()["code"] == code


class TestRemove:
    def test_delete_removes_rows_file_and_cache(self, client, imported):
        document = client.get(f"/api/documents/{imported}").json()
        client.get(f"/api/documents/{imported}/pages/1/image")
        assert client.delete(f"/api/documents/{imported}").json() == {"deleted": imported, "rejected_questions": 0}
        assert client.get(f"/api/documents/{imported}").status_code == 404
        assert not (config.files_dir() / document["stored_name"]).exists()
        assert not (config.page_cache_dir() / document["sha256"]).exists()
        assert client.get("/api/documents").json()["totals"]["documents"] == 0

    def test_delete_waits_for_running_jobs(self, client, imported, monkeypatch):
        monkeypatch.setattr(client.app.state.jobs, "busy", lambda: True)
        response = client.delete(f"/api/documents/{imported}")
        assert response.status_code == 409 and response.json()["code"] == "job_running"
        assert client.get(f"/api/documents/{imported}").status_code == 200

    def test_delete_waits_for_a_question_being_answered(self, client, imported):
        # Ask and Playground runs are not jobs, but they read the document's chunks and pages.
        jobs = client.app.state.jobs
        with jobs.reading():
            response = client.delete(f"/api/documents/{imported}")
            assert response.status_code == 409 and response.json()["code"] == "answer_running"
        assert client.delete(f"/api/documents/{imported}").json() == {"deleted": imported, "rejected_questions": 0}

    def test_a_deleted_documents_id_is_never_given_again(self, client, imported):
        # Stored citations name documents by id; a reused id would open another file.
        client.delete(f"/api/documents/{imported}")
        job = wait(client, upload(client, ("notes.txt", "Something else entirely.".encode(), "text/plain"))["id"])
        assert job["results"][0]["id"] > imported
