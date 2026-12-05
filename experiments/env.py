"""실험 스크립트가 쓰는 API 키와 기본 모델을 읽는다.

  from experiments.env import load_env, model_for, effort
  load_env()                       # 스크립트 시작에서 한 번
  model_for("google")              # → "gemini-4-neon"

읽는 순서 (앞에서 정해진 값은 뒤에서 덮어쓰지 않는다. 빈 값은 없는 것으로 본다)
  1. 이미 있는 환경 변수
  2. 공용 파일: EXPERIMENT_ENV_FILE 이 가리키는 파일, 없으면 이 저장소에서 위로 올라가며 처음 만나는 .env.experiments
  3. 저장소 루트의 .env

공용 파일은 저장소 밖에 둔다. 작업 폴더를 새로 만들어도 키를 다시 넣지 않기 위해서다.
값은 출력하지 않는다. loaded() 는 어느 파일에서 어떤 이름을 읽었는지만 알려 준다.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SHARED_NAME = ".env.experiments"
FILE_ENV = "EXPERIMENT_ENV_FILE"
KEY_NAMES = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "google": "GEMINI_API_KEY"}
DEFAULT_MODELS = {"anthropic": "claude-opus-5-5", "openai": "gpt-6.2-sol", "google": "gemini-4-neon"}
DEFAULT_EFFORT = "medium"

_loaded: dict[str, list[str]] = {}


def parse(text: str) -> dict[str, str]:
    """KEY=값 줄만 읽는다. 따옴표는 벗기고, 따옴표 밖의 ' #' 뒤는 주석으로 본다."""
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.removeprefix("export ").strip(), value.strip()
        if value[:1] in ("\"", "'") and value.find(value[0], 1) > 0:
            value = value[1:value.find(value[0], 1)]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key and value:
            values[key] = value
    return values


def shared_file(start: Path = REPO) -> Path | None:
    if os.environ.get(FILE_ENV):
        return Path(os.environ[FILE_ENV])
    for folder in (start, *start.parents):
        if (folder / SHARED_NAME).is_file():
            return folder / SHARED_NAME
    return None


def load_env(repo: Path = REPO) -> dict[str, list[str]]:
    """공용 파일과 .env 를 환경 변수로 올린다. 돌려주는 값은 {파일 경로: [읽은 이름]} 이다."""
    _loaded.clear()
    for path in (shared_file(repo), repo / ".env"):
        if path is None or not path.is_file():
            continue
        names = []
        for key, value in parse(path.read_text(encoding="utf-8")).items():
            if not os.environ.get(key):
                os.environ[key] = value
                names.append(key)
        _loaded[str(path)] = names
    return dict(_loaded)


def loaded() -> dict[str, list[str]]:
    return dict(_loaded)


def model_for(provider: str) -> str:
    return os.environ.get(f"EXPERIMENT_{provider.upper()}_MODEL") or DEFAULT_MODELS[provider]


def effort() -> str:
    return os.environ.get("EXPERIMENT_LLM_EFFORT") or DEFAULT_EFFORT


def require_key(provider: str) -> str:
    """키가 없으면 어느 이름이 비었는지만 알려 준다."""
    name = KEY_NAMES[provider]
    if not os.environ.get(name):
        raise RuntimeError(f"{name} 가 없다. {SHARED_NAME} 또는 .env 에 넣는다")
    return os.environ[name]
