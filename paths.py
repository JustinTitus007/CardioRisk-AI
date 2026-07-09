import tempfile
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def resolve_writable_dir(folder_name: str) -> Path:
    project_dir = BASE_DIR / folder_name

    try:
        project_dir.mkdir(exist_ok=True)
        test_path = project_dir / ".write_test"
        test_path.write_text("ok", encoding="utf-8")
        test_path.unlink(missing_ok=True)
        return project_dir
    except OSError:
        fallback_dir = Path(tempfile.gettempdir()) / "cardiovascular_risk_prediction" / folder_name
        fallback_dir.mkdir(parents=True, exist_ok=True)
        return fallback_dir

