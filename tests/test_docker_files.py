"""Keep the Docker files consistent with utils/config.yaml and the privacy rules.

These parse the files only; they do not need Docker installed or running.
"""

import re
from pathlib import Path, PurePosixPath

import yaml

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PurePosixPath("/app")  # WORKDIR in the Dockerfile


def _config():
    return yaml.safe_load((ROOT / "utils/config.yaml").read_text())


def _compose():
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text())


def _dockerfile():
    return (ROOT / "Dockerfile").read_text()


def _dockerignore():
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    return {ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")}


def test_prefetched_embedding_model_matches_config():
    m = re.search(r"^ARG EMBEDDING_MODEL=(\S+)$", _dockerfile(), re.MULTILINE)
    assert m, "Dockerfile must declare ARG EMBEDDING_MODEL=<model>"
    assert m.group(1) == _config()["retrieval"]["embedding_model"]


def test_workdir_is_app():
    assert re.search(r"^WORKDIR /app$", _dockerfile(), re.MULTILINE)


def test_single_uvicorn_worker():
    # Upload registry and schema caches are per process.
    assert "--workers" not in _dockerfile()
    assert "--workers" not in (ROOT / "docker-compose.yml").read_text()


def test_secrets_and_user_data_stay_out_of_the_image():
    ignored = _dockerignore()
    cfg = _config()
    assert ".env" in ignored
    assert cfg["uploads"]["dir"] in ignored
    assert str(PurePosixPath(cfg["checkpoint_db"]).parent) in ignored
    assert "db/*" in ignored  # users' local databases


def test_sample_database_is_in_the_image():
    default_db = _config()["default_db"]
    assert f"!{default_db}" in _dockerignore()
    assert (ROOT / default_db).exists()


def test_runtime_state_is_on_volumes():
    cfg = _config()
    api = _compose()["services"]["api"]
    targets = {PurePosixPath(v.split(":")[1]) for v in api["volumes"]}
    assert APP_DIR / cfg["uploads"]["dir"] in targets
    assert APP_DIR / PurePosixPath(cfg["checkpoint_db"]).parent in targets


def test_ports_bound_to_localhost_only():
    # The API has no auth; the UI sends data to Groq. Neither is public by default.
    for name, svc in _compose()["services"].items():
        for port in svc.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name}: {port}"


def test_ui_reaches_api_inside_the_network():
    services = _compose()["services"]
    assert services["ui"]["environment"]["API_BASE_URL"] == "http://api:8000"
    assert services["ui"]["depends_on"]["api"]["condition"] == "service_healthy"


def test_groq_key_is_runtime_only():
    assert "GROQ_API_KEY" not in _dockerfile()
    assert _compose()["services"]["api"]["env_file"] == ".env"
