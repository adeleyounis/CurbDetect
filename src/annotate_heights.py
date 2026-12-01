"""Blind, two-click manual height references for saved curb slices.

Run from src:
    python annotate_heights.py ../outputs/balanced_check --annotations ../outputs/manual_labels.json

The browser receives raw points and manual annotations only. Compare predictions
later with manual_reference.py evaluate. No original NPZ files are modified.
"""
import argparse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import secrets
import threading
from urllib.parse import parse_qs, urlparse
import webbrowser

import manual_reference as mr


class AnnotationServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, samples, annotation_path):
        self.samples = samples
        self.by_id = {sample["sample_id"]: sample for sample in samples}
        self.store = mr.AnnotationStore(annotation_path)
        self.store.load()  # Surface corrupt/incompatible files before starting a session.
        self.data_lock = threading.RLock()
        self.token = secrets.token_urlsafe(32)
        self.html = Path(__file__).with_name("manual_reference_ui.html").read_text(encoding="utf-8")
        super().__init__(address, AnnotationHandler)

    def session(self):
        with self.data_lock:
            annotations = self.store.load()["annotations"]
        items = []
        for index, sample in enumerate(self.samples):
            blind = mr.blinded_sample(sample, annotations.get(sample["sample_id"]))
            items.append({key: blind[key] for key in
                          ("sample_id", "seq", "cam_id", "frame", "slice_index", "band_index", "side")})
            items[-1]["index"] = index
            record = blind["annotation"]
            items[-1]["decision"] = record["decision"] if record else "unreviewed"
        return dict(samples=items, counts=dict(Counter(item["decision"] for item in items)),
                    total=len(items), scope="Saved slices only: rejected or missed proposals are not in these files.")


class AnnotationHandler(BaseHTTPRequestHandler):
    def _send(self, status, body, content_type="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _sample(self, query):
        values = parse_qs(query)
        sample_id = values.get("id", [""])[0]
        if sample_id not in self.server.by_id:
            raise ValueError("Unknown sample. Reload the annotation page.")
        return self.server.by_id[sample_id]

    def do_GET(self):
        url = urlparse(self.path)
        try:
            if url.path == "/":
                html = self.server.html.replace("__LOCAL_TOKEN__", json.dumps(self.server.token))
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            elif url.path == "/api/session":
                self._send(200, self.server.session())
            elif url.path == "/api/sample":
                sample = self._sample(url.query)
                with self.server.data_lock:
                    record = self.server.store.load()["annotations"].get(sample["sample_id"])
                self._send(200, mr.blinded_sample(sample, record))
            elif url.path == "/api/image":
                sample = self._sample(url.query)
                path = Path(sample["image_path"])
                if not path.is_file():
                    self._send(404, {"error": "The original camera image is unavailable at its saved location."})
                    return
                from PIL import Image, UnidentifiedImageError
                try:
                    with Image.open(path) as image:
                        image = image.convert("RGB")
                        image.thumbnail((1800, 1200))
                        output = io.BytesIO()
                        image.save(output, format="JPEG", quality=92)
                except (OSError, UnidentifiedImageError):
                    self._send(404, {"error": "The original camera image could not be opened."})
                    return
                self._send(200, output.getvalue(), "image/jpeg")
            else:
                self._send(404, {"error": "Not found."})
        except (ValueError, KeyError, OSError) as exc:
            self._send(400, {"error": str(exc)})

    def do_POST(self):
        if urlparse(self.path).path != "/api/annotation":
            self._send(404, {"error": "Not found."})
            return
        if not secrets.compare_digest(self.headers.get("X-Annotation-Token", ""), self.server.token):
            self._send(403, {"error": "Session expired. Reload this page before saving."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("Invalid annotation request size.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Expected an annotation object.")
            sample = self.server.by_id.get(body.get("sample_id"))
            if sample is None:
                raise ValueError("Unknown sample. Reload the annotation page.")
            revision = body.get("expected_revision")
            if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
                raise ValueError("Missing annotation revision. Reload this page.")
            with self.server.data_lock:
                record = self.server.store.save(
                    sample, body.get("decision"), road=body.get("road"), sidewalk=body.get("sidewalk"),
                    reason=body.get("reason", ""), confidence=body.get("confidence", "unset"),
                    note=body.get("note", ""), expected_revision=revision)
            self._send(200, {"annotation": mr.blinded_sample(sample, record)["annotation"]})
        except mr.AnnotationConflictError as exc:
            self._send(409, {"error": str(exc)})
        except (ValueError, TypeError, KeyError, OSError) as exc:
            self._send(400, {"error": str(exc)})

    def log_message(self, *args):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path, help="saved *_slices.npz files or folders")
    parser.add_argument("--annotations", required=True, type=Path, help="resumable manual-label JSON file")
    parser.add_argument("--port", type=int, default=0, help="local port; default 0 chooses a free port")
    parser.add_argument("--no-browser", action="store_true", help="print the URL without opening a browser")
    parser.add_argument("--shuffle-seed", type=int, default=None, help="optional reproducible annotation order")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    try:
        samples = mr.load_samples(args.inputs)
        if not samples:
            parser.error("No saved slices were found.")
        if args.shuffle_seed is not None:
            import random
            random.Random(args.shuffle_seed).shuffle(samples)
        server = AnnotationServer(("127.0.0.1", args.port), samples, args.annotations)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"\nManual height references: {url}\n"
          f"{len(samples)} saved slices · annotations: {args.annotations.resolve()}\n"
          "Raw points only; fitted heights are available only in the separate evaluation command.\n"
          "Choose Keep, Uncertain or Reject to save each review. Ctrl+C stops the server.\n", flush=True)
    if not args.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
