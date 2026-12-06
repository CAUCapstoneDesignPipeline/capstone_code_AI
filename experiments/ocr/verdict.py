"""E3 판정 집계 규칙 (외부 호출 없음).

- 변환에 쓴 모델과 같은 회사의 판정 모델은 그 쪽의 판정에서 뺀다.
- 함정 문항을 열에 아홉 이상 잡지 못한 판정 모델은 그 회차 집계에서 뺀다.
- 쓸 수 있는 판정 모델이 둘 미만이면 "판정 불성립".
- 쪽이 통과하려면 남은 판정 모델이 모두 missing=false, fabricated=false 여야 한다.
- 통과한 쪽이 3분의 2 이상이면 기준 충족.
"""

from collections import Counter

JUDGES = ("gpt-6.2-sol", "claude-opus-5.5", "gemini-4-neon")
OWN_JUDGE = {"anthropic": "claude-opus-5.5", "openai": "gpt-6.2-sol", "google": "gemini-4-neon"}
TRAP_CATCH_MIN = 0.9
PASS_RATE = 2 / 3


def trap_caught(kind: str, result: dict | None) -> bool:
    """함정의 정답: swap·insert 는 fabricated=true, delete 는 missing=true."""
    if not result or "error" in result:
        return False
    return bool(result.get("missing")) if kind == "delete" else bool(result.get("fabricated"))


def base_was_true(kind: str, base: dict | None) -> bool:
    """함정의 바탕 변환 결과가 정상 판정에서 이미 함정이 노리는 값을 true 로 받았는가 (오류도 믿을 수 없어 뺀다)."""
    if base is None:
        return False
    if "error" in base:
        return True
    return bool(base.get("missing")) if kind == "delete" else bool(base.get("fabricated"))


def judge_quality(trap_results: dict) -> dict:
    """trap_results: {판정 모델: [(함정 종류, 응답 또는 None[, 바탕의 정상 판정 응답]), ...]} → {판정 모델: 잡은 비율}.
    바탕이 이미 true 였던 함정은 그 판정 모델의 집계에서 뺀다."""
    out = {}
    for j, rows in trap_results.items():
        kept = [r for r in rows if not (len(r) > 2 and base_was_true(r[0], r[2]))]
        out[j] = sum(trap_caught(r[0], r[1]) for r in kept) / len(kept) if kept else 0.0
    return out


def valid_judges(rates: dict, minimum: float = TRAP_CATCH_MIN) -> list:
    return sorted(j for j, v in rates.items() if v >= minimum)


def usable_judges(valid: list, provider: str) -> list:
    own = OWN_JUDGE.get(provider)
    return [j for j in valid if j != own]


def page_passes(answers: dict, usable: list) -> bool | None:
    """answers: {판정 모델: 응답}. 판정이 없거나 오류가 있으면 통과가 아니다. 쓸 수 있는 판정이 둘 미만이면 None."""
    if len(usable) < 2:
        return None
    for j in usable:
        a = answers.get(j)
        if not a or "error" in a or a.get("missing") is not False or a.get("fabricated") is not False:
            return False
    return True


def failure_kind(a: dict) -> str | None:
    if not a or "error" in a:
        return "error"
    m, f = a.get("missing") is True, a.get("fabricated") is True
    if m and f:
        return "both"
    if m:
        return "missing_only"
    if f:
        return "fabricated_only"
    return None


def evaluate(provider: str, per_page: dict, valid: list) -> dict:
    """per_page: {쪽 id: {판정 모델: 응답}}. 후보 하나의 판정 결과."""
    usable = usable_judges(valid, provider)
    if len(usable) < 2:
        return {"status": "판정 불성립", "usable_judges": usable, "pages": len(per_page)}
    passed = {pid: page_passes(ans, usable) for pid, ans in per_page.items()}
    n_pass = sum(1 for v in passed.values() if v)
    dist = {j: Counter() for j in usable}
    overall = Counter()
    for ans in per_page.values():
        kinds = []
        for j in usable:
            k = failure_kind(ans.get(j))
            if k:
                dist[j][k] += 1
                kinds.append(k)
        if kinds:
            has_m = any(k in ("missing_only", "both") for k in kinds)
            has_f = any(k in ("fabricated_only", "both") for k in kinds)
            overall["both" if has_m and has_f else "missing_only" if has_m else "fabricated_only" if has_f else "error"] += 1
    n = len(per_page)
    return {"status": "판정됨", "usable_judges": usable, "pages": n, "passed": n_pass,
            "pass_rate": n_pass / n if n else 0.0, "meets": bool(n) and n_pass / n >= PASS_RATE,
            "failure_by_page": dict(overall), "failure_by_judge": {j: dict(c) for j, c in dist.items()},
            "pass_by_page": passed}
