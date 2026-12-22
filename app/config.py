from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEMO_DIR = BASE_DIR / "demo_docs"

YOLO_REPO_ID = "Alifgala/signature-detection-yolo"
YOLO_FILENAME = "yolov11-signature-corporate.pt"
YOLO_MODEL_PATH = MODELS_DIR / "yolo_signature.pt"

SIAMESE_MODEL_PATH = MODELS_DIR / "siamese_signature.pth"

SUPPORTED_PDF_EXTENSIONS = {".pdf"}
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SUPPORTED_EXTENSIONS = SUPPORTED_PDF_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS

DEFAULT_PDF_DPI = 200
DEFAULT_YOLO_CONF = 0.25
DEFAULT_YOLO_IOU = 0.45
DEFAULT_MATCH_THRESHOLD = 70.0
DEFAULT_REVIEW_THRESHOLD = 52.0
SIAMESE_INPUT_SIZE = 224
MAX_UPLOAD_FILES = 10
MAX_FILE_SIZE_MB = 25

