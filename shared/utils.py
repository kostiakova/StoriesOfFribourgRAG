"""Shared utilities for StoriesOfFribourg pipelines."""
import base64
import logging
import sys
from io import BytesIO
from pathlib import Path
from typing import Optional
from PIL import Image


def setup_logging(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """Configure logging with stdout and optional file handler."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


def preprocess_image(image_path: Path, max_dim: int = 1600) -> Optional[str]:
    """Load, EXIF-rotate, resize, convert to RGB, return base64 JPEG."""
    try:
        with Image.open(image_path) as img:
            # Auto-rotate based on EXIF
            try:
                exif = img._getexif()
                if exif:
                    orientation = exif.get(274)
                    if orientation == 3:
                        img = img.rotate(180, expand=True)
                    elif orientation == 6:
                        img = img.rotate(270, expand=True)
                    elif orientation == 8:
                        img = img.rotate(90, expand=True)
            except Exception:
                pass

            # Resize if too large
            cur_max = max(img.width, img.height)
            if cur_max > max_dim:
                scale = max_dim / cur_max
                new_size = (int(img.width * scale), int(img.height * scale))
                img = img.resize(new_size, Image.Resampling.LANCZOS)

            if img.mode in ('RGBA', 'LA', 'P'):
                img = img.convert('RGB')

            buffer = BytesIO()
            img.save(buffer, format='JPEG', quality=85, optimize=True)
            return base64.b64encode(buffer.getvalue()).decode('utf-8')
    except Exception as e:
        logging.error(f"Failed to preprocess {image_path}: {e}")
        return None


def load_image_pil(image_path: Path, max_dim: int = 1600) -> Optional[Image.Image]:
    """Load and preprocess image, return PIL Image."""
    try:
        with Image.open(image_path) as img:
            try:
                exif = img._getexif()
                if exif:
                    orientation = exif.get(274)
                    if orientation == 3:
                        img = img.rotate(180, expand=True)
                    elif orientation == 6:
                        img = img.rotate(270, expand=True)
                    elif orientation == 8:
                        img = img.rotate(90, expand=True)
            except Exception:
                pass

            cur_max = max(img.width, img.height)
            if cur_max > max_dim:
                scale = max_dim / cur_max
                new_size = (int(img.width * scale), int(img.height * scale))
                img = img.resize(new_size, Image.Resampling.LANCZOS)

            if img.mode in ('RGBA', 'LA', 'P'):
                img = img.convert('RGB')

            return img.copy()
    except Exception as e:
        logging.error(f"Failed to load {image_path}: {e}")
        return None


def image_to_base64(img: Image.Image) -> str:
    """Convert PIL Image to base64 JPEG string."""
    buffer = BytesIO()
    img.save(buffer, format='JPEG', quality=85, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def sha256(text: str) -> str:
    """Return SHA256 hex digest of text."""
    import hashlib
    return hashlib.sha256(text.strip().encode('utf-8')).hexdigest()