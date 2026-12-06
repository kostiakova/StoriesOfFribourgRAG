#!/usr/bin/env python3
"""
Phase 1: Vision Encoding on RTX 3070
Extracts image embeddings (vision encoder + mmproj) from images.
Saves embeddings as .npy files for Phase 2.
"""

import sys
import time
import argparse
import logging
from pathlib import Path
from typing import List, Optional
import numpy as np
from PIL import Image
from llama_cpp import Llama

sys.path.insert(0, str(Path(__file__).parent.parent))
from shared.config import LLAMA_MODEL_PATH, PHASE1_BATCH_SIZE, EMBEDDINGS_DIR, OCR_MAX_IMAGE_DIM
from shared.utils import setup_logging, load_image_pil

logger = setup_logging('phase1_encode', Path(__file__).parent.parent / 'logs' / 'phase1_encode.log')
GPU_ID = 0  # RTX 3070


def encode_images_batch(llm: Llama, images: List[Image.Image]) -> List[np.ndarray]:
    """Encode a batch of images to embeddings using llama-cpp-python."""
    # Convert images to base64
    from shared.utils import image_to_base64
    images_b64 = [image_to_base64(img) for img in images]

    # Use llama-cpp-python's embed method for images
    embeddings = llm.embed(images_b64)
    return [np.array(e, dtype=np.float32) for e in embeddings]


def main():
    parser = argparse.ArgumentParser(description='Phase 1: Vision Encoding on RTX 3070')
    parser.add_argument('--images-dir', default=str(Path(__file__).parent.parent / 'data' / 'images'), help='Directory with images')
    parser.add_argument('--output-dir', default=str(EMBEDDINGS_DIR), help='Output directory for embeddings')
    parser.add_argument('--pattern', default='*.jpeg', help='Image file pattern')
    parser.add_argument('--limit', type=int, default=0, help='Limit number of images (0 = all)')
    parser.add_argument('--batch-size', type=int, default=PHASE1_BATCH_SIZE, help='Batch size for encoding')
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not images_dir.exists():
        logger.error(f"Images directory not found: {images_dir}")
        sys.exit(1)

    image_files = sorted(images_dir.glob(args.pattern))
    if not image_files:
        logger.error(f"No images found matching {args.pattern}")
        sys.exit(1)

    if args.limit > 0:
        image_files = image_files[:args.limit]

    logger.info(f"Found {len(image_files)} images to encode")
    logger.info(f"Loading model on GPU {GPU_ID} (RTX 3070)...")

    # Load model on RTX 3070 with vision support
    llm = Llama(
        model_path=LLAMA_MODEL_PATH,
        n_gpu_layers=-1,
        n_ctx=512,
        n_batch=256,
        verbose=False,
        main_gpu=GPU_ID,
        embedding=True,
    )
    logger.info("Model loaded successfully on RTX 3070")

    # Process images in batches
    total_start = time.time()
    processed = 0
    failed = 0

    for i in range(0, len(image_files), args.batch_size):
        batch_files = image_files[i:i + args.batch_size]
        batch_images = []

        for img_path in batch_files:
            out_path = output_dir / img_path.with_suffix('.npy').name
            if out_path.exists():
                logger.info(f"SKIP {img_path.name} (embedding exists)")
                processed += 1
                continue

            img = load_image_pil(img_path, OCR_MAX_IMAGE_DIM)
            if img is None:
                logger.error(f"Failed to preprocess {img_path}")
                failed += 1
                continue
            batch_images.append((img_path, img))

        if not batch_images:
            continue

        # Encode batch
        try:
            imgs = [img for _, img in batch_images]
            start = time.time()
            embeddings = encode_images_batch(llm, imgs)
            elapsed = time.time() - start

            for (img_path, _), emb in zip(batch_images, embeddings):
                out_path = output_dir / img_path.with_suffix('.npy').name
                np.save(out_path, emb)
                logger.info(f"OK {img_path.name} ({elapsed/len(batch_images):.1f}s/img)")

            processed += len(batch_images)

        except Exception as e:
            logger.error(f"Batch failed: {e}")
            failed += len(batch_images)

    total_time = time.time() - total_start
    logger.info(f"Phase 1 complete: {processed} processed, {failed} failed, {total_time:.1f}s total")


if __name__ == '__main__':
    main()