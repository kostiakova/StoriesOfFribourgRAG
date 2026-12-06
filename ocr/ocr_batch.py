#!/usr/bin/env python3
"""
Parallel OCR pipeline for book page photos using Ollama + qwen2.5vl:3b
Processes images in data/images/ across 3 GPU workers.
Outputs to data/raw_text/
"""

import sys
import time
import argparse
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Optional, Tuple
import requests

# Add shared to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.config import (
    OCR_WORKER_PORTS, OCR_MODEL, OCR_MAX_IMAGE_DIM,
    OCR_REQUEST_TIMEOUT, OCR_MAX_RETRIES, RAW_TEXT_DIR
)
from shared.utils import setup_logging, preprocess_image


# Per-worker context sizes (VRAM-optimized)
WORKER_CONFIG = {
    11435: {"num_ctx": 3072, "num_batch": 256, "num_predict": 6144},
    11436: {"num_ctx": 3072, "num_batch": 256, "num_predict": 6144},
    11437: {"num_ctx": 3072, "num_batch": 256, "num_predict": 6144},
}

# OCR Prompt
OCR_SYSTEM_PROMPT = """You are an expert OCR system for historical Russian books. Extract text from book page photographs with maximum accuracy.

Rules:
1. Output ONLY the extracted text, no commentary, no markdown, no explanations.
2. Preserve paragraph structure - separate paragraphs with blank lines.
3. Handle Cyrillic (modern and pre-reform/буквица), word hyphenation at line breaks - join hyphenated words across lines.
4. Ignore page numbers, headers, footers, marginalia unless they are part of main text.
5. Shadows from book binding (gutter shadows) - infer text if possible, mark unclear with [?].
6. Do not add any formatting, headers, or metadata.
7. Temperature: 0 (deterministic)."""

OCR_USER_PROMPT = """Extract all readable text from this book page image. Follow the rules above exactly."""

FULL_PROMPT = f"{OCR_SYSTEM_PROMPT}\n\n{OCR_USER_PROMPT}"


@dataclass
class Worker:
    port: int
    available: bool = True
    current_task: Optional[str] = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def check_health(self) -> bool:
        try:
            resp = requests.get(f"{self.url}/api/tags", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def get_options(self) -> dict:
        return WORKER_CONFIG.get(self.port, {"num_ctx": 3072, "num_batch": 256, "num_predict": 4096})

    def generate(self, image_b64: str, prompt: str) -> Tuple[bool, str]:
        opts = self.get_options()
        payload = {
            "model": OCR_MODEL,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
            "options": {
                "temperature": 0,
                **opts,
            }
        }
        try:
            resp = requests.post(
                f"{self.url}/api/generate",
                json=payload,
                timeout=OCR_REQUEST_TIMEOUT
            )
            if resp.status_code == 200:
                data = resp.json()
                return True, data.get("response", "").strip()
            else:
                return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
        except requests.exceptions.Timeout:
            return False, "Timeout"
        except Exception as e:
            return False, str(e)


def output_path_for(image_path: Path) -> Path:
    RAW_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    return RAW_TEXT_DIR / image_path.with_suffix('.txt').name


def already_processed(image_path: Path, force: bool) -> bool:
    if force:
        return False
    out_path = output_path_for(image_path)
    return out_path.exists() and out_path.stat().st_size > 0


def process_image(worker: Worker, image_path: Path, force: bool, logger) -> dict:
    result = {
        'image': str(image_path),
        'success': False,
        'text': '',
        'error': '',
        'worker_port': worker.port,
        'duration': 0.0,
        'retries': 0
    }

    if already_processed(image_path, force):
        result['success'] = True
        result['text'] = '[SKIPPED - already exists]'
        logger.info(f"SKIP {image_path.name} (output exists)")
        return result

    img_b64 = preprocess_image(image_path, OCR_MAX_IMAGE_DIM)
    if img_b64 is None:
        result['error'] = 'Preprocessing failed'
        return result

    for attempt in range(OCR_MAX_RETRIES):
        result['retries'] = attempt + 1
        start = time.time()
        success, text = worker.generate(img_b64, FULL_PROMPT)
        result['duration'] = time.time() - start

        if success and text:
            result['success'] = True
            result['text'] = text
            out_path = output_path_for(image_path)
            out_path.write_text(text, encoding='utf-8')
            logger.info(f"OK {image_path.name} on port {worker.port} ({result['duration']:.1f}s, ctx={worker.get_options()['num_ctx']})")
            break
        else:
            result['error'] = text
            logger.warning(f"Attempt {attempt+1}/{OCR_MAX_RETRIES} failed for {image_path.name} on port {worker.port}: {text}")
            if attempt < OCR_MAX_RETRIES - 1:
                time.sleep(5 * (attempt + 1))
            else:
                logger.error(f"FAILED {image_path.name} after {OCR_MAX_RETRIES} attempts: {text}")

    return result


def process_worker_batch(worker: Worker, image_paths: List[Path], force: bool, logger) -> List[dict]:
    """Process a batch of images sequentially on a single worker."""
    results = []
    for img_path in image_paths:
        result = process_image(worker, img_path, force, logger)
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description='Parallel OCR for book pages')
    parser.add_argument('--images-dir', default=str(Path(__file__).parent.parent / 'data' / 'images'), help='Directory with images')
    parser.add_argument('--output-dir', default=str(RAW_TEXT_DIR), help='Output directory for text files')
    parser.add_argument('--workers', type=int, default=3, help='Number of parallel workers (max 3)')
    parser.add_argument('--force', action='store_true', help='Re-process already done images')
    parser.add_argument('--pattern', default='*.jpeg', help='Image file pattern')
    parser.add_argument('--limit', type=int, default=0, help='Limit number of images (0 = all)')
    args = parser.parse_args()

    logger = setup_logging('ocr_batch', Path(__file__).parent.parent / 'logs' / 'ocr_batch.log')
    images_dir = Path(args.images_dir)

    if not images_dir.exists():
        logger.error(f"Images directory not found: {images_dir}")
        sys.exit(1)

    image_files = sorted(images_dir.glob(args.pattern))
    if not image_files:
        logger.error(f"No images found matching {args.pattern} in {images_dir}")
        sys.exit(1)

    if args.limit > 0:
        image_files = image_files[:args.limit]

    logger.info(f"Found {len(image_files)} images to process")
    logger.info(f"Output directory: {args.output_dir}")

    workers = [Worker(port) for port in OCR_WORKER_PORTS[:args.workers]]

    healthy_workers = []
    for w in workers:
        if w.check_health():
            healthy_workers.append(w)
            opts = w.get_options()
            logger.info(f"Worker on port {w.port} is healthy (ctx={opts['num_ctx']}, batch={opts['num_batch']}, predict={opts['num_predict']})")
        else:
            logger.error(f"Worker on port {w.port} is NOT responding!")

    if not healthy_workers:
        logger.error("No healthy workers available!")
        sys.exit(1)

    logger.info(f"Using {len(healthy_workers)} workers")

    results = []
    start_time = time.time()

    try:
        # Distribute images across workers
        worker_batches = [[] for _ in healthy_workers]
        for i, img_path in enumerate(image_files):
            worker_batches[i % len(healthy_workers)].append(img_path)

        # Process each worker's batch sequentially (but workers run in parallel)
        with ThreadPoolExecutor(max_workers=len(healthy_workers)) as executor:
            futures = []
            for i, worker in enumerate(healthy_workers):
                batch = worker_batches[i]
                if batch:
                    future = executor.submit(process_worker_batch, worker, batch, args.force, logger)
                    futures.append(future)

            # Collect results with proper error handling
            logger.info(f"Waiting for {len(futures)} worker batches to complete...")
            completed_count = 0
            for future in as_completed(futures):
                completed_count += 1
                try:
                    batch_results = future.result(timeout=OCR_REQUEST_TIMEOUT * len(image_files))
                    results.extend(batch_results)
                    logger.info(f"Worker batch {completed_count}/{len(futures)} completed ({len(batch_results)} images)")
                except Exception as e:
                    logger.error(f"Worker batch {completed_count}/{len(futures)} failed: {e}")
                    import traceback
                    traceback.print_exc()
            logger.info(f"All {len(futures)} worker batches completed, collected {len(results)} results")
            executor.shutdown(wait=True)
            logger.info("Executor shutdown complete")

    except Exception as e:
        logger.error(f"Fatal error in main: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    total_time = time.time() - start_time
    successful = sum(1 for r in results if r['success'] and r['text'] != '[SKIPPED - already exists]')
    skipped = sum(1 for r in results if r['text'] == '[SKIPPED - already exists]')
    failed = sum(1 for r in results if not r['success'])

    logger.info("=" * 50)
    logger.info(f"OCR BATCH COMPLETE")
    logger.info(f"Total images: {len(results)}")
    logger.info(f"Processed: {successful}")
    logger.info(f"Skipped: {skipped}")
    logger.info(f"Failed: {failed}")
    logger.info(f"Total time: {total_time:.1f}s")
    logger.info(f"Avg time/image: {total_time/len(results):.1f}s" if results else "N/A")

    if failed > 0:
        logger.error("Failed images:")
        for r in results:
            if not r['success']:
                logger.error(f"  {Path(r['image']).name}: {r['error']} (port {r['worker_port']})")
        sys.exit(1)


if __name__ == '__main__':
    main()