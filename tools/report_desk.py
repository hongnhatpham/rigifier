"""Publish a folder (index.html plus assets) to Report Desk as a private report, or update it.

    python tools/report_desk.py DIR REPORT_ID "Title" "One-line description" [--kind "Design options"]

Follows https://reports.bynhat.com/post/agent-publishing.json: project `rigifier`, revision-checked
uploads, publish, then an authenticated GET of the canonical URL. The API key comes from
REPORTDESK_API_KEY or ~/.codex/.env and is never printed.
"""

import argparse
import datetime
import json
import mimetypes
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

API = "https://reports.bynhat.com"
PROJECT = {"id": "rigifier", "name": "Rigifier",
           "summary": "One-click rigging, skinning and game engine export for Blender.", "isPublished": True}


def key():
    k = os.environ.get("REPORTDESK_API_KEY")
    if not k:
        env = os.path.expanduser("~/.codex/.env")
        for line in open(env, encoding="utf-8").read().splitlines():
            m = re.match(r"\s*(export\s+)?REPORTDESK_API_KEY=(.*)", line)
            if m:
                k = m.group(2).strip().strip("\"'")
    if not k:
        sys.exit("No REPORTDESK_API_KEY on this machine.")
    return k


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def call(method, path, body=None, ctype="application/json", raw=False):
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    req = urllib.request.Request(API + path, data=data, method=method)
    req.add_header("Authorization", "Bearer " + key())
    req.add_header("User-Agent", "ReportDesk agent/1.0 (rigifier)")
    if data is not None:
        req.add_header("Content-Type", ctype)
    opener = urllib.request.build_opener(NoRedirect)
    try:
        with opener.open(req, timeout=60) as r:
            out = r.read()
            return r.status, (out if raw else json.loads(out or b"{}"))
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        sys.exit(f"{method} {path.split('?')[0]} failed: HTTP {e.code} {text[:400]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("report_id")
    ap.add_argument("title")
    ap.add_argument("description")
    ap.add_argument("--kind", default="Report")
    a = ap.parse_args()

    _, cat = call("GET", "/api/manage/catalog")
    projects = {p["id"] for p in cat.get("projects", [])}
    if PROJECT["id"] not in projects:
        call("PUT", "/api/manage/projects", PROJECT)
        print("created project", PROJECT["id"])
    report = next((r for r in cat.get("reports", []) if r["id"] == a.report_id), None)
    meta = {"id": a.report_id, "projectId": PROJECT["id"], "sourcePath": "", "title": a.title,
            "date": datetime.date.today().strftime("%d %B %Y").lstrip("0"), "kind": a.kind,
            "description": a.description, "tags": ["rigifier"],
            "expectedRevision": report["revision"] if report else 0}
    if not report:
        meta["isPublic"] = False
    _, res = call("PUT", "/api/manage/reports", meta)
    rev, public_id = res["report"]["revision"], res["report"]["publicId"]
    url = f"{API}/r/{public_id}/"

    files = []
    for root, _, names in os.walk(a.dir):
        for n in names:
            full = os.path.join(root, n)
            rel = os.path.relpath(full, a.dir).replace(os.sep, "/")
            if rel == "index.html" or (rel.endswith((".jpg", ".jpeg", ".webp", ".svg")) and not rel.startswith("crop")
                                       and not rel.startswith("shot")):
                files.append((rel, full))
    files.sort(key=lambda f: f[0] != "index.html")
    for rel, full in files:
        body = open(full, "rb").read()
        if rel == "index.html":  # the Copy choices prompt names the report it came from
            body = body.replace(b'data-report-url=""', f'data-report-url="{url}"'.encode())
        ctype = mimetypes.guess_type(rel)[0] or "application/octet-stream"
        q = urllib.parse.urlencode({"reportId": a.report_id, "path": rel, "expectedRevision": rev})
        _, res = call("PUT", f"/api/manage/files?{q}", body, ctype)
        rev = res["file"]["revision"]
    _, res = call("POST", "/api/manage/publish", {"id": a.report_id, "expectedRevision": rev})
    rev = res.get("report", {}).get("revision", rev)
    status, html = call("GET", f"/r/{public_id}/", raw=True)
    ok = status == 200 and a.title.encode() in html
    print(json.dumps({"project": PROJECT["id"], "report": a.report_id, "publicId": public_id, "url": url,
                      "revision": rev, "files": len(files), "verified": ok}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
