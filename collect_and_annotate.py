"""Collect real robotic-arm images with Playwright and annotate with Grounding DINO."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
import os
import time
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
from coco_utils import validate_coco
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".playwright-browsers"))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
RAW = ROOT / "data" / "raw"
COCO = ROOT / "data" / "annotations.json"
CATEGORY = {"id": 1, "name": "industrial robotic arm", "supercategory": "robot"}
GROUNDING_DINO_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"


def collect_images(target: int, out_dir: Path = RAW) -> list[Path]:
    """Use Bing Images via Playwright, validate original images, and remove exact duplicates."""
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    patterns = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")
    files = [path for pattern in patterns for path in out_dir.glob(pattern)]
    seen = {hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    queries = [
        "industrial robotic arm factory",
        "robotic welding arm",
        "industrial robot arm assembly line",
        "robot arm manufacturing",
        "Fanuc industrial robot arm",
        "ABB robotic arm factory",
        "KUKA welding robot factory",
        "Yaskawa robotic arm manufacturing",
        "robotic arm automotive assembly line",
        "six axis industrial robot arm",
        "industrial robot palletizing arm",
        "industrial robotic painting arm",
        "robotic arm CNC factory",
        "industrial cobot arm factory",
        "robot arm assembly plant",
        "industrial robot machine tending",
    ]
    session = requests.Session()
    retry = Retry(total=3, connect=3, read=3, backoff_factor=.4, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        for query in queries:
            if len(files) >= target:
                break
            page.goto("https://www.bing.com/images/search?q=" + quote(query), wait_until="domcontentloaded", timeout=60000)
            for _ in range(5):
                page.mouse.wheel(0, 2500)
                page.wait_for_timeout(800)
            urls = page.locator("a.iusc").evaluate_all("els => els.map(e => { try { return JSON.parse(e.getAttribute('m') || '{}').murl } catch (_) { return null } }).filter(s => typeof s === 'string' && s.startsWith('http'))")
            for url in urls:
                if len(files) >= target:
                    break
                try:
                    response = session.get(url, timeout=(10, 25), headers={"User-Agent": "Mozilla/5.0"})
                    if response.status_code != 200 or len(response.content) < 20_000:
                        continue
                    digest = hashlib.sha256(response.content).hexdigest()
                    if digest in seen:
                        continue
                    with Image.open(BytesIO(response.content)) as im:
                        image_format = (im.format or "").lower()
                        if im.width < 640 or im.height < 480:
                            continue
                        im.verify()
                    suffix = {"jpeg": "jpg", "jpg": "jpg", "png": "png", "webp": "webp", "bmp": "bmp"}.get(image_format)
                    if suffix is None:
                        continue
                    path = out_dir / f"{digest[:16]}.{suffix}"
                    path.write_bytes(response.content)
                    seen.add(digest)
                    files.append(path)
                except (requests.RequestException, UnidentifiedImageError, OSError):
                    continue
                time.sleep(0.15)
        browser.close()
    session.close()
    return files


def annotate(images: list[Path], output: Path = COCO, threshold: float = 0.28) -> dict:
    """Run open-source Grounding DINO zero-shot detection and save COCO boxes."""
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

    model_id = "IDEA-Research/grounding-dino-tiny"
    processor = AutoProcessor.from_pretrained(model_id, revision=GROUNDING_DINO_REVISION)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, revision=GROUNDING_DINO_REVISION)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    coco = {"info": {"description": "Industrial robotic arms, Grounding DINO zero-shot labels"}, "licenses": [], "images": [], "annotations": [], "categories": [CATEGORY]}
    aid = 1
    for iid, path in enumerate(tqdm(images, desc="Grounding DINO"), 1):
        try:
            with Image.open(path) as im:
                image = im.convert("RGB")
            w, h = image.size
            inputs = processor(images=image, text="industrial robotic arm.", return_tensors="pt").to(device)
            with torch.inference_mode():
                outputs = model(**inputs)
            result = processor.post_process_grounded_object_detection(outputs, inputs.input_ids, box_threshold=threshold, text_threshold=threshold, target_sizes=[(h, w)])[0]
            coco["images"].append({"id": iid, "file_name": str(path.relative_to(ROOT)).replace("\\", "/"), "width": w, "height": h})
            for box, score in zip(result["boxes"].cpu().tolist(), result["scores"].cpu().tolist()):
                x1, y1, x2, y2 = box
                x1, y1, x2, y2 = max(0., x1), max(0., y1), min(float(w), x2), min(float(h), y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                bw, bh = x2-x1, y2-y1
                coco["annotations"].append({"id": aid, "image_id": iid, "category_id": 1, "bbox": [x1, y1, bw, bh], "area": bw*bh, "iscrowd": 0, "segmentation": [], "score": score})
                aid += 1
        except (OSError, ValueError) as exc:
            print(f"Skipping {path}: {exc}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    validate_coco(coco)
    return coco


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--threshold", type=float, default=0.28)
    args = parser.parse_args()
    paths = collect_images(args.count)
    print(f"Collected {len(paths)} validated unique images")
    if len(paths) < args.count:
        raise RuntimeError(f"Required {args.count} images; obtained {len(paths)}")
    data = annotate(paths, threshold=args.threshold)
    print(f"Saved {len(data['annotations'])} annotations to {COCO}")


if __name__ == "__main__":
    main()
