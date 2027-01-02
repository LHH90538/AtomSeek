"""Run the bundled AtomSeek workspace on loopback. No hosted service is required."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import threading
import time
import webbrowser

from fastapi import FastAPI, Form, HTTPException, Request, Response, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from atomseek.inference import Predictor
from atomseek.abbreviations import abbreviation_entries
from atomseek.chemdraw import to_cdxml
from atomseek.mol_json_smiles import from_mol_json

HERE = Path(__file__).resolve().parent
DETECTOR = "moldet_v2_yolo11n_640_general.pt"
HASH = "f309cc4f491d1bf67edb5eb9cfd4187d7a4648adb280bb9664ec56b9fc3ca25a"
REVISION = "mol-json-q256-ema969312"


def load_detector(path, device):
    if not path.is_file() or path.stat().st_size != 5454419 or hashlib.sha256(path.read_bytes()).hexdigest() != HASH:
        raise SystemExit("Missing or unexpected MolDetv2 checkpoint. See local/README.md.")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO
    model = YOLO(str(path), task="detect")

    def detect(image):
        result = model.predict(image, imgsz=640, conf=0.3, verbose=False,
                               device=device, half=device.startswith("cuda"))[0]
        boxes = []
        for x, y, right, bottom in result.boxes.xyxy.tolist():
            box = [max(0, math.floor(x)), max(0, math.floor(y)),
                   min(image.width, math.ceil(right)), min(image.height, math.ceil(bottom))]
            if box[2] > box[0] and box[3] > box[1]:
                boxes.append(box)
        return boxes
    detect(Image.new("RGB", (640, 640), "white"))
    return detect


def create_app(predictor, detector=None):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    lock = threading.Lock()

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if (host.split(":")[0] not in ("localhost", "127.0.0.1")
                or origin not in (None, "http://" + host)
                or request.headers.get("sec-fetch-site") == "cross-site" and request.method != "GET"):
            return Response(status_code=403)
        if request.method == "POST":
            size = request.headers.get("content-length", "")
            if not size.isdecimal() or int(size) > 16 * 1024**2 or "transfer-encoding" in request.headers:
                return Response(status_code=413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
            "connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
        return response

    @app.get("/healthz")
    @app.get("/api/status")
    def status():
        return dict(ready=True, device=str(predictor.device), detector=detector is not None,
                    workspace="atomseek-local")

    @app.get("/api/atomseek/abbreviations")
    def abbreviations():
        return {"entries": abbreviation_entries()}

    @app.post("/api/atomseek/chemdraw/export")
    @app.post("/api/atomseek/extended-smiles")
    def convert(request: Request, graph: dict, image_size: tuple[int, int]):
        try:
            if len(graph["symbols"]) > 512 or min(image_size) < 1 or max(image_size) > 100000:
                raise ValueError()
            if request.url.path.endswith("export"):
                return Response(to_cdxml(graph, image_size), media_type="application/xml")
            result = from_mol_json(graph, image_size)
            if result["has_query_labels"]:
                return dict(value=result["display_cxsmiles"], format="CXSMILES")
            return dict(value=result["canonical_smiles"], format="SMILES")
        except Exception as exc:
            raise HTTPException(422, "Cannot convert this Mol-JSON structure") from exc

    @app.post("/api/molecules/image")
    def recognize(image: UploadFile, plugins: str = Form("{}")):
        start = time.monotonic()
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "Recognition in progress. Retry shortly.")
        try:
            try:
                detect = json.loads(plugins).get("molecules", {}).get("options", {}).get("detectMolecules", False)
                with Image.open(image.file, formats=["PNG", "JPEG", "WEBP", "BMP", "GIF", "TIFF"]) as src:
                    if src.width * src.height > 20000000:
                        raise ValueError()
                    rgba = ImageOps.exif_transpose(src).convert("RGBA")
                    rgb = Image.new("RGB", rgba.size, "white")
                    rgb.paste(rgba, mask=rgba.getchannel("A"))
            except Exception as exc:
                raise HTTPException(400, "Invalid image or settings. Maximum 20 megapixels.") from exc
            if detect and detector is None:
                raise HTTPException(409, "MolDetv2 unavailable. Crop one molecule.")
            boxes = detector(rgb) if detect else [[0, 0, *rgb.size]]
            if not boxes:
                raise HTTPException(422, "No molecule detected. Crop one molecule and disable pre-detection.")
            if len(boxes) > 100:
                raise HTTPException(422, "More than 100 regions. Split the image.")
            molecules = []
            for i, box in enumerate(boxes):
                row = predictor.predict(rgb.crop(box))
                molecules.append(dict(id=f"molecule-{i+1}", bbox=box,
                    detector_metadata=dict(source="MolDetv2" if detect else "whole_image"),
                    carbon=row.get("mol_json"), raw_carbon=row.get("raw_mol_json"),
                    **{key: row.get(key) for key in ("status", "smiles", "image_size", "smiles_status",
                       "smiles_has_query_labels", "molecular", "conversion_reason", "error", "engine")}))
            figure = dict(width=rgb.width, height=rgb.height, image_path="local", molecules=molecules)
            return dict(status="completed", id="local", selection=dict(image=figure, molecule=molecules[0]),
                        timings_seconds=dict(total=time.monotonic()-start))
        finally:
            lock.release()

    app.mount("/", StaticFiles(directory=HERE / "web", html=True))
    return app


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=HERE.parent / "weights")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--port", type=int, default=18110)
    parser.add_argument("--download", action="store_true", help="Fetch public weights before startup")
    parser.add_argument("--detect", action="store_true", help="Enable separately licensed MolDetv2")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.download:
        from huggingface_hub import hf_hub_download, snapshot_download
        snapshot_download("Lanva/AtomSeek", revision=REVISION, local_dir=args.weights, token=False,
                          allow_patterns=["atomseek.safetensors", "inference.json", "characters.json", "model.json"])
        if args.detect:
            hf_hub_download("UniParser/MolDetv2", DETECTOR, revision="88b3836ae4fe692dd2d4c123b4aa0d4a5039eb75",
                            local_dir=args.weights, token=False)
        digest = hashlib.sha256()
        with (args.weights / "atomseek.safetensors").open("rb") as weights:
            for chunk in iter(lambda: weights.read(1048576), b""):
                digest.update(chunk)
        if digest.hexdigest() != "5041c8fa1da513a03eda1bcc69e0ca39fc9b871679a63ac9a0f70d358a60b09a":
            parser.error("Unexpected AtomSeek checkpoint. Check local/README.md.")
    if not (args.weights / "inference.json").is_file():
        parser.error("Missing weights. Run once with --download, or specify --weights DIRECTORY.")
    if not 0 <= args.port <= 65535:
        parser.error("Invalid port")
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", args.port))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/#recognize"
        model = Predictor(args.weights / "inference.json", device=None if args.device == "auto" else args.device)
        detector = load_detector(args.weights / DETECTOR, str(model.device)) if args.detect else None
        app = create_app(model, detector)
        print(f"AtomSeek {model.device} | MolDetv2 {bool(detector)} | {url}", flush=True)
        if not args.no_browser:
            threading.Timer(1, webbrowser.open, args=(url,)).start()
        uvicorn.Server(uvicorn.Config(app, proxy_headers=False, access_log=False)).run(sockets=[sock])


if __name__ == "__main__":
    main()
