#!/usr/bin/env python3
"""
Phase 2: LLM Generation on All 3 GPUs
Loads pre-computed image embeddings and generates text using LLM.
Uses llama-cpp-python with 3 model instances across 3 GPUs.
"""

import sys
import time
import argparse
import logging
import base64
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image
from io import BytesIO
from llama_cpp import Llama

sys.path.insert(0, str(Path(__file__).parent.parent))
from shared.config import LLAMA_MODEL_PATH, EMBEDDINGS_DIR, OCR_MAX_IMAGE_DIM
from shared.utils import setup_logging, load_image_pil, image_to_base64

logger = setup_logging('phase2_generate', Path(__file__).parent.parent / 'logs' / 'phase2_generate.log')

OUTPUT_DIR = Path(__file__).parent.parent / 'data' / 'raw_text'  # Same as OCR output

# Per-GPU configuration for LLM-only inference
WORKER_CONFIG = {
    0: {"main_gpu": 0, "n_ctx": 8192, "n_batch": 256, "n_predict": 8192},   # RTX 3070
    1: {"main_gpu": 1, "n_ctx": 4096, "n_batch": 256, "n_predict": 6144},   # Quadro 1
    2: {"main_gpu": 2, "n_ctx": 4096, "n_batch": 256, "n_predict": 6144},   # Quadro 2
}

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
    gpu_id: int
    llm: Llama
    config: dict


def load_worker(gpu_id: int) -> Worker:
    """Load a Llama instance on the specified GPU."""
    config = WORKER_CONFIG[gpu_id]
    logger.info(f"Loading model on GPU {gpu_id} (main_gpu={config['main_gpu']})...")

    llm = Llama(
        model_path=LLAMA_MODEL_PATH,
        n_gpu_layers=-1,
        main_gpu=config['main_gpu'],
        n_ctx=config['n_ctx'],
        n_batch=config['n_batch'],
        verbose=False,
    )
    logger.info(f"Worker on GPU {gpu_id} loaded (ctx={config['n_ctx']})")
    return Worker(gpu_id=gpu_id, llm=llm, config=config)


def output_path_for(image_name: str) -> Path:
    """Return output path for text file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / f"{image_name}.txt"


def already_processed(image_name: str, force: bool) -> bool:
    if force:
        return False
    out_path = output_path_for(image_name)
    return out_path.exists() and out_path.stat().st_size > 0


def save_output(image_name: str, text: str):
    out_path = output_path_for(image_name)
    out_path.write_text(text, encoding='utf-8')


def process_image_direct(worker: Worker, image_path: Path, force: bool) -> dict:
    """Process a single image using direct vision + LLM on the worker's GPU."""
    image_name = image_path.stem
    result = {
        'image': image_name,
        'success': False,
        'text': '',
        'error': '',
        'worker_gpu': worker.gpu_id,
        'duration': 0.0,
    }

    if already_processed(image_name, force):
        result['success'] = True
        result['text'] = '[SKIPPED - already exists]'
        logger.info(f"SKIP {image_name} (output exists)")
        return result

    # Load and preprocess image
    img = load_image_pil(image_path, OCR_MAX_IMAGE_DIM)
    if img is None:
        result['error'] = 'Preprocessing failed'
        return result

    img_b64 = image_to_base64(img)

    # Generate with vision + LLM on this worker's GPU
    start = time.time()
    try:
        response = worker.llm.create_completion(
            prompt=FULL_PROMPT,
            images=[img_b64],
            temperature=0,
            max_tokens=worker.config['n_predict'],
        )
        elapsed = time.time() - start

        if response and 'choices' in response and response['choices']:
            text = response['choices'][0]['text'].strip()
            result['success'] = True
            result['text'] = text
            save_output(image_name, text)
            logger.info(f"OK {image_path.name} on GPU {worker.gpu_id} ({elapsed:.1f}s)")
        else:
            result['error'] = 'Empty response'

    except Exception as e:
        result['error'] = str(e)
        logger.error(f"Generation failed for {image_name} on GPU {worker.gpu_id}: {e}")

    result['duration'] = time.time() - start
    return result


def main():
    parser = argparse.ArgumentParser(description='Phase 2: LLM Generation on All 3 GPUs')
    parser.add_argument('--images-dir', default=str(Path(__file__).parent.parent / 'data' / 'images'), help='Directory with images')
    parser.add_argument('--output-dir', default=str(OUTPUT_DIR), help='Output directory')
    parser.add_argument('--force', action='store_true', help='Re-process existing')
    parser.add_argument('--pattern', default='*.jpeg', help='Image file pattern')
    parser.add_argument('--limit', type=int, default=0, help='Limit images (0 = all)')
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    if not images_dir.exists():
        logger.error(f"Images directory not found: {images_dir}")
        sys.exit(1)

    image_files = sorted(images_dir.glob(args.pattern))
    if not image_files:
        logger.error(f"No images found")
        sys.exit(1)

    if args.limit > 0:
        image_files = image_files[:args.limit]

    # Check embeddings exist
    missing = []
    for img_path in image_files:
        emb_path = EMBEDDINGS_DIR / f"{img_path.stem}.npy"
        if not emb_path.exists():
            missing.append(img_path.name)

    if missing:
        logger.warning(f"Missing embeddings for {len(missing)} images: {missing[:5]}...")
        logger.info("Run phase1_encode.py first")

    # Load workers on all 3 GPUs
    workers = []
    for gpu_id in [0, 1, 2]:
        try:
            workers.append(load_worker(gpu_id))
        except Exception as e:
            logger.error(f"Failed to load worker on GPU {gpu_id}: {e}")

    if not workers:
        logger.error("No workers loaded")
        sys.exit(1)

    logger.info(f"Loaded {len(workers)} workers, processing {len(image_files)} images")

    # Process in parallel
    results = []
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=len(workers)) as executor:
        future_to_image = {}
        for i, img_path in enumerate(image_files):
            worker = workers[i % len(workers)]
            future = executor.submit(process_image_direct, worker, img_path, args.force)
            future_to_image[future] = img_path

        for future in as_completed(future_to_image):
            result = future.result()
            results.append(result)

    # Summary
    total_time = time.time() - start_time
    successful = sum(1 for r in results if r['success'] and r['text'] != '[SKIPPED - already exists]')
    skipped = sum(1 for r in results if r['text'] == '[SKIPPED - already exists]')
    failed = sum(1 for r in results if not r['success'])

    logger.info("=" * 50)
    logger.info(f"Phase 2 Complete")
    logger.info(f"Total: {len(results)}, Processed: {successful}, Skipped: {skipped}, Failed: {failed}")
    logger.info(f"Total time: {total_time:.1f}s, Avg: {total_time/len(results):.1f}s/img" if results else "N/A")

    if failed > 0:
        for r in results:
            if not r['success']:
                logger.error(f"  {r['image']}: {r['error']} (GPU {r['worker_gpu']})")
        sys.exit(1)


if __name__ == '__main__':
    main()