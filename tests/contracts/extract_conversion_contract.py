"""docs 저장소의 api/ai-openapi.yaml 에서 쪽 이미지 변환의 계약(경로 /conversions/pages 와 그것이 가리키는 스키마·응답·헤더 정의)만 JSON 으로 뽑는다.

  python tests/contracts/extract_conversion_contract.py [ai-openapi.yaml 경로]    # 같은 폴더의 ai-conversion-pages.json 을 다시 쓴다

CI 에는 PyYAML 도 docs 저장소도 없으므로 시험은 이 사본으로 돈다. 사본이 docs 의 yaml 과 같은지는 yaml 이 있을 때 test_conversion_contract.py 가 본다.
"""

import json
import sys
from pathlib import Path

PATH = "/conversions/pages"
HERE = Path(__file__).resolve().parent
COPY = HERE / "ai-conversion-pages.json"


def refs(node, found: set):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "$ref":
                found.add(v)
            else:
                refs(v, found)
    elif isinstance(node, list):
        for v in node:
            refs(v, found)


def extract(spec: dict) -> dict:
    out = {"paths": {PATH: spec["paths"][PATH]}, "components": {}}
    todo, seen = set(), set()
    refs(out["paths"], todo)
    while todo:
        ref = todo.pop()
        if ref in seen:
            continue
        seen.add(ref)
        _, _, section, name = ref.split("/")
        node = spec["components"][section][name]
        out["components"].setdefault(section, {})[name] = node
        refs(node, todo)
    for name, node in spec["components"]["schemas"].items():
        if name.startswith("AiConversion"):
            out["components"].setdefault("schemas", {})[name] = node
    return json.loads(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    import yaml
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1].parent / "docs/api/ai-openapi.yaml"
    COPY.write_text(json.dumps(extract(yaml.safe_load(source.read_text(encoding="utf-8"))), ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
