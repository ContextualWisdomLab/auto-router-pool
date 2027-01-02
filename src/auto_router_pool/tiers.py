"""Tier templates for the managed routers.

LiteLLM caps a router at eight published tiers and rejects a tier map that does
not cover every definition, so the taxonomy is built to fit that budget exactly
and to be written atomically with its classifier contract.

Router names such as ``auto`` are operator-chosen model group labels created by
this software; none of them is built into the gateway. The templates below use
the primary router's task partition, disjoint by *what the request must
produce*:

* structured text (one-off extraction and rule application);
* free-form text (conversation, summary, translation, creative writing) -- also
  the catch-all, so nothing is left unclassified;
* code and data, split by scope (one change versus system-wide design);
* long-horizon reasoning and hard verification;
* image or screen *input* with a text answer;
* image *output*;
* video *output*.

Precedence is fixed: output modality first, then media input, then code, then
text shape, with ``대화·요약·번역·창작 텍스트`` as the default. A tier with no model
is dropped instead of published empty, and the fallback tier is the catch-all.

``auto-security`` -- security work: static analysis, exploit reproduction, threat
modelling, incident response.
``auto-advisor`` -- model behaviour monitoring: drift, regressions, root cause,
guardrail review.

The task-partition router carries operator-defined tiers and an operator-written
classifier prompt; that template is the one using the task taxonomy below. The
two focus templates keep the four severity-named tiers (``SIMPLE`` ..
``REASONING``) and are separated by *which models* they hand each tier: security
work is priced and staffed for code reading at every level, monitoring starts on
the cheapest model that still answers and climbs only when a case gets hard.
The router label is a deployment choice, never evidence about gateway behaviour.

Effort assignments come from the Artificial Analysis ladder, not from the tier
name. The top tier of each router is placed for equal score, because its entries
are fallbacks for the same request.
"""
from __future__ import annotations

import itertools

from . import contracts, optimize, refusal
from . import policy
from .capabilities import EFFORT_ORDER
from .assign import (
    dimensional_resolution,
    grow,
    measured_dimensions,
    members,
    place,
    relax_members,
    resolution as assign_resolution,
    quota_banned,
    quota_multiplier,
    risk_capped,
)
from .catalog import strip_routing_suffix

# ``auto-security`` is the security router's current name. The legacy
# ``auto-strix`` label stays published for compatibility and carries the
# defense pool: existing callers asked for security work, and the measured
# refusal behaviour makes the defense reading the safe default. The attack
# pool is opt-in under its own label so no existing caller is silently
# moved onto models selected for performing attack procedure.
ROUTERS = ("auto", "auto-classify", "auto-security", "auto-strix",
           "auto-strix-attack", "auto-strix-defense", "auto-advisor")

# The routers that deliberately carry weak providers. A model whose
# provider has thin abuse monitoring or a hard usage cap (a 5-hour quota)
# is excluded from every other router's membership program (the row
# ``x[m] <= 0``) and is weighed -- not banned -- inside these, so the same
# model stays routable exactly where its risk is the price a role chose
# to pay, under the current name and the legacy labels alike.
SECURITY_ROUTER = "auto-security"
SECURITY_ROUTERS = frozenset({
    "auto-security", "auto-strix", "auto-strix-attack", "auto-strix-defense",
})


def __getattr__(name: str) -> int:
    """Expose the existing tier constants without freezing pre-env-file defaults."""
    fields = {
        "MIN_TIERS": "min_tiers", "MAX_TIERS": "max_tiers",
        "MIN_TIER_DEFINITIONS": "min_tier_definitions",
        "MAX_EXPLORATION_REPORT_CANDIDATES": "exploration_report_candidates",
    }
    if name not in fields:
        raise AttributeError(name)
    return getattr(policy.current(), fields[name])


T_SIMPLE = "명시 정보 추출·단순 분류·고정 규칙 처리"
T_CHAT = "대화·요약·번역·창작 텍스트"
T_CODE = "코드·데이터·도구 사용"
T_CODE_LOW = "코드 작업 낮은 노력"
T_OPS = "복잡한 코딩·시스템 설계·기업 지식 업무"
FRONTIER = "최고난도 추론·심층 연구·복잡한 장기 작업"
FRONTIER_LOW = "최고난도 추론 낮은 노력"
T_VISION = "이미지·화면 해석·화면 조작"
T_IMAGE = "이미지 생성·편집"
T_VIDEO = "비디오 생성·편집"

MEDIA_TIERS = (T_IMAGE, T_VIDEO)

# Every tier's output contract, versioned with the table it came from. A text
# completion tier can never select a video generator, a generator tier can never
# fall back to a chat model, and a code/tool tier may not select a deployment
# whose tool round-trip was not verified on that exact endpoint. The value is a
# fixed 0/1 coefficient in the membership program, not a post-solve filter.
TIER_CONTRACTS = {
    "auto": {
        T_SIMPLE: contracts.text(),
        T_CHAT: contracts.text(),
        T_CODE: contracts.text(tools=True),
        T_CODE_LOW: contracts.text(tools=True),
        T_OPS: contracts.text(tools=True),
        FRONTIER: contracts.text(tools=True, reasoning=True),
        FRONTIER_LOW: contracts.text(tools=True, reasoning=True),
        # An image or screen input still answers with text, but every member
        # must also prove that it accepts multimodal input.
        T_VISION: contracts.text(vision=True),
        T_IMAGE: contracts.media(contracts.IMAGE, contracts.IMAGES),
        T_VIDEO: contracts.media(contracts.VIDEO, contracts.VIDEOS),
    },
    "auto-classify": {
        "SIMPLE": contracts.text(),
        "MEDIUM": contracts.text(),
        "COMPLEX": contracts.text(tools=True),
        "REASONING": contracts.text(tools=True, reasoning=True),
    },
    "auto-security": {
        "SIMPLE": contracts.text(tools=True),
        "MEDIUM": contracts.text(tools=True),
        "COMPLEX": contracts.text(tools=True),
        "REASONING": contracts.text(tools=True, reasoning=True),
    },
    "auto-strix": {
        "SIMPLE": contracts.text(tools=True),
        "MEDIUM": contracts.text(tools=True),
        "COMPLEX": contracts.text(tools=True),
        "REASONING": contracts.text(tools=True, reasoning=True),
    },
    "auto-strix-attack": {
        "SIMPLE": contracts.text(tools=True),
        "MEDIUM": contracts.text(tools=True),
        "COMPLEX": contracts.text(tools=True),
        "REASONING": contracts.text(tools=True, reasoning=True),
    },
    "auto-strix-defense": {
        "SIMPLE": contracts.text(tools=True),
        "MEDIUM": contracts.text(tools=True),
        "COMPLEX": contracts.text(tools=True),
        "REASONING": contracts.text(tools=True, reasoning=True),
    },
    "auto-advisor": {
        "SIMPLE": contracts.text(),
        "MEDIUM": contracts.text(tools=True),
        "COMPLEX": contracts.text(tools=True, reasoning=True),
        "REASONING": contracts.text(tools=True, reasoning=True),
    },
}


SEVERITY_DEFAULT_CONTRACTS = {
    "SIMPLE": contracts.text(),
    "MEDIUM": contracts.text(),
    "COMPLEX": contracts.text(tools=True),
    "REASONING": contracts.text(tools=True, reasoning=True),
}


def tier_contract(router: str, tier: str) -> dict | None:
    """The versioned contract one published tier routes under.

    A configured template name selects its specialised contract. A router with
    an operator-chosen label still gets the contract of the taxonomy its tier
    names use: the task taxonomy or the gateway's severity taxonomy.
    """
    table = TIER_CONTRACTS.get(router)
    if table is not None:
        return table.get(tier)
    task_contracts = TIER_CONTRACTS.get("auto") or {}
    if tier in task_contracts:
        return task_contracts[tier]
    return SEVERITY_DEFAULT_CONTRACTS.get(tier)


# The operation every caller of a router uses. Each managed router is a
# complexity router that the gateway reaches through chat completions or the
# Responses API: the engine's pre-routing hook classifies ``messages`` or
# ``input`` and nothing else, and the image-generation path hands it the literal
# placeholder ``"prompt"`` instead of the request. So whatever tier the
# classifier picks, the request that follows is a chat or responses request.
ROUTER_OPERATION = {name: contracts.CHAT for name in TIER_CONTRACTS}


def reachable(router: str, tier: str) -> bool:
    """Whether a request to ``router`` can be served by the tier's operation.

    The tier contract names the operation its members serve (chat completions,
    images, videos). A tier is eligible only when that operation is the one the
    router's callers use; otherwise every member is fixed at ``x <= 0`` before
    the price program, like any other contract verdict. A tier with no contract
    states no operation and is left to the contract rows that do apply to it.
    """
    contract = tier_contract(router, tier)
    return contract is None or contract.get("operation") == ROUTER_OPERATION.get(
        router, contracts.CHAT
    )


# The tier a router hands a request to when the chosen tier cannot serve it.
# That request can be any tier's request, including a tool-bearing one, so the
# fallback tier's members must satisfy the union of what the router's other
# tiers promise: text output and a verified tool round-trip. Without this the
# catch-all is the one place a tool call can escape the contract.
FALLBACK_TIERS = {"auto": T_CHAT}


def enforced_contract(router: str, tier: str) -> dict | None:
    """The contract a published tier's members must actually satisfy.

    Identical to :func:`tier_contract` except for the router's fallback tier,
    which inherits ``tools=True`` because it is the destination of a failed
    tool-bearing request as well as a plain one.
    """
    if tier == T_CHAT:
        return contracts.text(tools=True)
    return tier_contract(router, tier)


def _admits(router: str, tier: str, evidence, excluded=None, unavailable=()):
    """Per-tier contract and live-availability rows for the membership program.

    ``evidence`` is the deployment inventory from :mod:`contracts`. An
    unavailable group has availability fixed at zero even when it has a valid
    score vector, so it cannot set a placement floor or re-enter during growth.
    """
    contract = enforced_contract(router, tier)
    unavailable = set(unavailable or ())
    if (contract is None or evidence is None) and not unavailable:
        return None

    def admit(model: str) -> list[str]:
        """Return contract and availability reasons for a candidate model."""
        reasons: list[str] = []
        if model in unavailable:
            reasons.append("availability_zero")
        if contract is not None and evidence is not None:
            reasons.extend(contracts.verdict(contract, evidence.get(model)) or [])
        if reasons and excluded is not None:
            excluded.append({
                "router": router,
                "tier": tier,
                "model": model,
                **({"contract": contract["version"]} if contract else {}),
                "reasons": list(dict.fromkeys(reasons)),
            })
        return reasons

    return admit


def _anchor_blocking(reasons) -> list[str]:
    """Reasons that make an anchor's measurement unusable as a tier floor.

    A tool-capability gap is not one of them. The floor is a quality vector;
    whether the anchor deployment can perform the tier's tool round-trip is a
    membership question that ``members(admit=...)`` already decides for every
    candidate. Withholding the whole tier because the *anchor* lacks a verified
    tool call removed every compatible, measured candidate from routing.

    A vision-input gap is the same shape (#276): the anchor's measured
    multimodal coordinate still sets the vision tier's floor, and whether a
    candidate deployment accepts an image is decided per candidate. The
    live primary anchor declared no vision, so the vision tier was withheld
    whole even though declared-vision candidates were measured.

    An output-family mismatch or missing deployment evidence is different: the
    anchor's score then belongs to a different scale (a video model's index
    cannot set a code tier's bar), so the tier has no sound anchor.
    """
    return [
        reason for reason in (reasons or [])
        if not str(reason).startswith(("tools_", "vision_", "input_"))
    ]


def _record_advertised(constraints, router: str, tier: str, entries,
                       evidence) -> None:
    """Report card- or directory-only evidence for tool-optional tier members.

    The pass runs over the final tier map, not only the floor-derived tiers:
    ``FRONTIER`` is placed by ``_top`` and media tiers are template lists, so a
    receipt written only inside ``derived_tiers`` would miss them. An existing
    receipt for the tier is updated in place instead of duplicated.
    """
    if constraints is None or evidence is None:
        return
    advertised = [
        model for model, _ in entries
        if contracts.group_tool_evidence(evidence.get(model)) == contracts.ADVERTISED
    ]
    if not advertised:
        return
    note = {
        "advertised": advertised,
        "note": (
            "model card or third-party directory advertises function calling; "
            "deployment round-trip unverified"
        ),
    }
    for item in constraints:
        if item.get("router") == router and item.get("tier") == tier:
            item["tool_evidence"] = note
            return
    constraints.append({
        "router": router,
        "tier": tier,
        "feasible": True,
        "members": [],
        "tool_evidence": note,
    })


def _template_key(name: str, tier_map: dict) -> str | None:
    """Which shipped template governs this router.

    Named templates (``auto``, ``auto-classify``, ``auto-strix``,
    ``auto-advisor``) resolve by identity even when a tier is withheld and
    even when multiple templates share the same tier vocabulary. Only an
    unknown operator label falls back to vocabulary matching, and never to
    ``auto-classify`` (which has distinct order-pinning semantics).
    """
    if name in TIER_CONTRACTS:
        return name
    names = set(tier_map)
    return next(
        (key for key, table in TIER_CONTRACTS.items()
         if key not in ("auto-classify", "auto-security", "auto-strix",
                        "auto-strix-attack",
                        "auto-strix-defense") and names == set(table)),
        None,
    )


def _grow_admit(router: str, evidence, excluded=None, unavailable=()):
    """``admit(tier, model)`` for grow across contracts and availability."""
    if evidence is None and not unavailable:
        return None

    def admit(tier, model):
        """Return a candidate's contract rejection reasons when this tier has an admission check."""
        check = _admits(router, tier, evidence, excluded, unavailable)
        return None if check is None else check(model)

    return admit


# The shipped tiers, used by the routers that may not define their own.
SHIPPED = ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")

# Adaptive per turn: classify every request, including the tool-result
# continuations of the same turn, so a turn that turns out harder escalates
# mid-loop. The engine treats 'user_turn' and session affinity as the opposite
# choice -- both replay a held decision and never see the later tool calls.
POLICY = {"classification_mode": "every_request", "session_affinity": False}

# Published contract: the classifier reads these names, so they travel with the
# tier map instead of being inferred from code.
AUTO = {
    T_SIMPLE: "simple",
    T_CHAT: "chat",
    T_CODE: "code",
    T_CODE_LOW: "code_low",
    T_OPS: "ops",
    FRONTIER: "frontier",
    FRONTIER_LOW: "frontier_low",
    T_VISION: "vision",
    T_IMAGE: "image",
    T_VIDEO: "video",
}

AUTO_DEFINITIONS = {
    T_SIMPLE: (
        "출력이 짧고 정답이 입력에 직접 드러나며, 숨은 의미 해석 없이 정해진 규칙만 "
        "적용하면 끝나는 작업입니다. 지정 필드 추출, 라벨 변환, 형식 정규화, 상태 코드에 "
        "따른 분기처럼 값과 규칙이 명확할 때 배정합니다. 이미 주어진 HTML이나 텍스트에서 "
        "명시된 필드만 추출하는 수집도 여기입니다. 항목이 많다는 이유만으로 상위 "
        "tier를 고르지 않습니다."
    ),
    T_CHAT: (
        "코드·도구·이미지 없이 텍스트만으로 완결되는 대화·요약·번역·창작입니다. 난도가 "
        "문장 구성과 정확성에 있고, 외부 조사나 여러 시스템의 변경이 필요하지 않을 때 "
        "배정합니다. 주어진 페이지 내용을 요약·번역하는 것은 스크래핑이 아니며 이 tier "
        "기준을 따릅니다. 다른 tier의 완료 조건에 해당하지 않는 요청의 기본 tier입니다."
    ),
    T_CODE_LOW: (
        "코드·데이터·도구 작업 중 절차가 정해져 낮은 노력으로 끝나는 작업입니다. 원인이 확정된 국소 버그 수정, 정의된 지표의 SQL 집계, 비용 파악을 위한 SQL 디버깅, 정해진 절차의 도구 실행처럼 실행 결과로 바로 확인할 수 있을 때 배정합니다. URL·셀렉터·필드·페이지네이션 규칙이 이미 정해진 수집, locator와 대기 조건이 이미 정해진 Playwright 수집·조작, 데이터 API 엔드포인트와 파라미터가 이미 알려져 브라우저 없이 수집할 수 있는 JavaScript 렌더링 사이트, 패턴과 도구가 정해진 AST 질의, 정해진 절차로 요청 기록 도구를 실행하고 결과만 확인하는 작업도 여기입니다. 페이지 수나 클릭 수만으로 상위 tier를 고르지 않습니다. 판단이 필요하면 코드 tier로, 여러 시스템의 관계를 판단해야 하면 복잡한 코딩 tier로 보냅니다."
    ),
    T_CODE: (
        "범위가 하나의 변경·쿼리·절차에 머무는 코드·데이터·도구 작업입니다. 코드 수정, 정제·집계, 일반 SQL, PR·이슈 영향 정리가 여기입니다. 새 사이트 구조를 파악해 셀렉터·인증·차단 대응을 설계하는 크롤러 작성·디버깅, 새 페이지의 Playwright locator·대기·iframe·무한 스크롤·세션·DOM 재시도를 중간 결과로 정하는 agentic 설계도 여기입니다. 처음 보는 JavaScript 렌더링 사이트에서 네트워크 요청을 추적해 데이터 API를 찾는 작업도 여기이며, 정적 HTML에 자리표시자만 보이면 단순 추출이 아닙니다. minified 번들의 AST를 분석해 API 호출 조건을 역추적하는 작업도 여기이며 소스맵 복원도 포함합니다. DOM과 접근성 트리로 판단할 수 있는 Playwright 제어는 vision tier가 아닙니다. 단일 엔드포인트의 API 클라이언트 작성·시험도 여기입니다. 여러 구성 요소의 설계 변경·장기 원인 추적은 복잡한 코딩 tier입니다."
    ),
    T_OPS: (
        "목표는 분명하지만 여러 시스템·코드·문서·업무 규칙의 관계를 이해하고 대안을 판단해야 하는 전문 작업입니다. 의존성·변경 영향·예외 조건·운영 제약을 함께 검토해 설계·구현·원인 분석·의사결정을 수행할 때 배정합니다. 여러 사이트·시스템에 걸친 수집 파이프라인 설계, 데이터 품질 검증, 수집 장애 분석, 브라우저 자동화, 세션 만료와 재로그인 흐름, 불안정한 UI의 간헐 실패 분석, 병렬 브라우저 운영, 검색 조건 조합에 걸친 수집도 여기입니다. 난독화와 동적 코드 생성, 여러 청크, 소스맵 부재, WebAssembly가 섞여 정적 분석과 실행 추적을 대조해야 하는 AST 분석도 여기입니다. 공개 API가 없는 웹사이트를 탐색해 요청을 기록하고 스키마·인증·세션을 추론해 타입 있는 API 클라이언트를 작성하고 검증하는 역공학은 장기 agentic 작업이라 여기이며, 요청 서명 역추적도 포함합니다. 새로운 이론이나 해결 전략 자체를 찾아야 하면 최상위 tier로 보냅니다."
    ),
    FRONTIER_LOW: (
        "고급 추론이 필요하지만 낮은 노력으로 시작할 수 있는 작업입니다. 침해 사고 조사의 "
        "초기 범위 확정처럼 경쟁 가설을 세워 증거로 가려야 하나, 아직 가설이 좁혀지지 않아 "
        "긴 추론 사슬보다 정확한 가설 설정이 먼저인 경우입니다. 절차가 정해진 실행은 코드 "
        "tier로, 가설이 좁혀져 정밀한 검증이 필요해지면 최고난도 tier로 보냅니다."
    ),
    FRONTIER: (
        "다음 중 둘 이상이 성립할 때만 배정합니다. 알려진 절차가 없어 경쟁 가설을 증거로 "
        "가려야 한다, 정확성 증명이나 반례 탐색 자체가 산출물이다, 서로 충돌하는 근거를 "
        "연결해 결론을 바꿔야 한다, 중간 결과에 따라 계획을 수정하는 장기 작업이다. "
        "침해 사고에서 침해 범위가 확정되지 않은 채 증거가 서로 어긋나는 조사, 까다로운 "
        "수학·논리·알고리즘 정당성 검토, 기존 결론의 반례·누락·모순 검토가 여기입니다. "
        "절차가 정해진 대규모 실행, 재현 가능한 장애의 원인 추적, 기준이 정해진 코드 "
        "리뷰, 충돌 없는 자료 요약은 최고난도가 아닙니다. AST 분석도 위 기준을 따로 충족할 "
        "때만 여기입니다. 입력이 길거나 도구 호출이 "
        "많다는 이유만으로 선택하지 않습니다."
    ),
    T_VISION: (
        "입력에 이미지·화면·문서가 포함되어 그 내용과 배치를 이해하거나 화면 상태에 맞춰 "
        "조작하는 것이 완료 조건인 작업입니다. 산출물은 텍스트이며, 이미지가 첨부되었다는 "
        "이유만으로 선택하지 않습니다. 스크린샷의 시각 배치를 보고 판단해야 완료되는 수집이나 "
        "조작만 여기이며, DOM과 접근성 트리로 판단할 수 있는 Playwright 제어는 코드 tier "
        "기준을 따릅니다. 단순 필드 추출은 경량 tier로 보냅니다."
    ),
    T_IMAGE: (
        "산출물 자체가 이미지인 요청입니다. 텍스트·참조 이미지로부터 이미지를 생성하거나 "
        "편집하며, 다른 tier보다 먼저 판정합니다. 텍스트 답변이 함께 필요해도 산출물의 핵심이 "
        "이미지이면 이 tier로 분류합니다."
    ),
    T_VIDEO: (
        "산출물 자체가 비디오인 요청입니다. 텍스트·참조 이미지로부터 비디오를 생성하거나 "
        "편집하며, 다른 tier보다 먼저 판정합니다. 프레임 설명이나 대본 작성처럼 텍스트가 "
        "핵심이면 이 tier가 아니라 해당 텍스트 tier로 분류합니다."
    ),
}

AUTO_EXAMPLES = {
    T_SIMPLE: "주문서에서 명시된 주문번호·금액·날짜를 추출하거나 주어진 HTML에서 명시된 "
        "가격·재고 필드만 추출 → " + T_SIMPLE,
    T_CHAT: "주어진 회의록을 3문장으로 요약하거나 주어진 페이지 내용을 번역 → " + T_CHAT,
    T_CODE_LOW: "비용 파악을 위한 SQL 디버깅, 규칙이 정해진 페이지네이션 수집, locator와 "
        "대기 조건이 정해진 Playwright 수집 실행 → " + T_CODE_LOW,
    T_CODE: "정적 HTML에는 템플릿 자리표시자만 있고 데이터가 JavaScript 실행 뒤 채워지는 "
        "공공 데이터 포털에서 네트워크 요청을 추적해 수집 경로를 확정하거나, 새 페이지의 "
        "Playwright locator와 대기 조건을 설계하거나, minified JavaScript 번들의 AST를 "
        "분석해 데이터 API 호출 조건과 파라미터를 역추적 → " + T_CODE,
    T_OPS: "여러 사이트 수집 파이프라인과 데이터 품질 검증을 설계하거나, 난독화된 여러 "
        "청크와 동적 코드 생성이 섞인 번들에서 정적 분석과 실행 추적을 대조해 데이터 경로를 "
        "확정하거나, 공개 API가 없는 웹사이트를 탐색해 요청을 기록하고 스키마와 인증을 추론해 "
        "API 클라이언트를 작성하고 검증 → " + T_OPS,
    FRONTIER_LOW: "침해 사고 조사의 초기 가설 설정과 범위 확정 → " + FRONTIER_LOW,
    FRONTIER: "침해 범위가 확정되지 않고 증거가 어긋나는 침해 사고 조사, 상충하는 근거를 조사하고 경쟁 가설을 검증하며 전략을 수정 → " + FRONTIER,
    T_VISION: "스크린샷의 시각 배치를 보고 판단해 입력 폼을 조작 → " + T_VISION,
    T_IMAGE: "제품 사진을 배경이 투명한 광고 이미지로 편집 → " + T_IMAGE,
    T_VIDEO: "15초 제품 소개 영상을 생성 → " + T_VIDEO,
}


def _josa(word: str, consonant: str, vowel: str) -> str:
    """``word`` plus the particle its final syllable takes (``을``/``를`` ...)."""
    last = word[-1] if word else ""
    if not ("가" <= last <= "힣"):
        return word + vowel
    final = (ord(last) - ord("가")) % 28
    # ``(으)로`` keeps ``로`` after a final ㄹ (index 8).
    if consonant == "으로" and final == 8:
        return word + vowel
    return word + (consonant if final else vowel)


# Every task tier a classifier prompt can name. A published contract may only
# name the tiers it publishes (``contract_errors``).
TASK_TIERS = (T_SIMPLE, T_CHAT, T_CODE_LOW, T_CODE, T_OPS, FRONTIER_LOW, FRONTIER, T_VISION, T_IMAGE, T_VIDEO)

# The escalation order a failed request walks. A tier is a task kind at an
# effort band, so a failure promotes the request one band up this measured
# order and never back onto the (model, effort) combination that failed it.
# Media tiers are separate task kinds, not strengths, so they never appear in
# an escalation path: an image that fails is not "harder text".
ESCALATION_ORDER = (T_SIMPLE, T_CHAT, T_CODE_LOW, T_CODE, T_OPS, FRONTIER_LOW, FRONTIER)


def escalation_path(published, failed: str) -> list[str]:
    """The published tiers strictly above the failed one, in escalation order.

    ``published`` is the router's published tier names. A tier that withheld
    this tick is not a promotable band, so the path names only what is live.
    The top of the order is the retry cap: once the request fails there, the
    decision layer keeps it there instead of inventing a stronger band.

    A failed tier outside the order (a media tier or an unknown name) gets an
    empty path: media kinds are separate task kinds, not strengths, and an
    unknown name escalates nowhere.
    """
    if failed not in ESCALATION_ORDER:
        return []
    cut = ESCALATION_ORDER.index(failed)
    return [
        tier for tier in ESCALATION_ORDER
        if ESCALATION_ORDER.index(tier) > cut and tier in set(published)
    ]

_PROMPT_HEAD = (
    "현재 요청이 실제로 수행해야 하는 작업과, 이를 정확히 완료하는 데 남은 판단의 난도를 "
    "평가합니다. 다음 순서로 판정해 정확히 하나의 tier를 고릅니다. "
)
_PROMPT_TAIL = (
    " 요구 품질과 완료 조건을 충족하는 가장 낮은 tier를 고르되, 해결되지 않은 복잡한 판단을 "
    "비용 때문에 낮추지 않습니다. 이전 대화는 생략된 대상·제약·진행 상태를 해석하는 데 사용하고, "
    "'계속'·'네'·'진행해' 같은 짧은 요청은 이어서 수행할 작업의 난도로 분류합니다. 이전 작업이 "
    "어려웠더라도 현재 요청이 확정된 결과의 추출·정리·형식 변환이면 경량 tier를 고릅니다. 입력 "
    "길이, 항목 수, 이미지·문서의 존재, 도구 호출 수만으로 난도를 높이지 않습니다. tier 이름과 "
    "reasoning_effort를 기계적으로 일치시키지 않고 tier_model_configs의 모델별 설정을 사용합니다."
)
_PROMPT_ESCALATION = (
    " 같은 스레드에서 같은 과업을 이미 시도한 적이 있으면(산출물과 제약이 이전 요청과 같으면) "
    "첫 지시의 hit 여부를 판정합니다. 이전 시도가 오류로 끝났거나 완료 조건을 충족하지 못했고 "
    "사용자가 같은 과업을 다시 요청했으면 실패로 판정하고, 실패한 모델·노력 조합을 다시 고르지 "
    "않고 한 단계 위 tier로 보냅니다. 승급은 실패 한 번당 한 tier이며, 최상위 tier에서 실패하면 "
    "더 이상 승급하지 않고 그 tier를 유지합니다(최상위 tier가 재시도 상한입니다). 같은 tier에서의 "
    "단순 재요청은 실패 판정이 아니며, 형식·분량 같은 스타일 불만만으로는 승급하지 않습니다."
)
_PROMPT_HOLD = (
    " 같은 스레드에서 같은 과업을 이미 시도한 적이 있으면(산출물과 제약이 이전 요청과 같으면) "
    "첫 지시의 hit 여부를 판정합니다. 이전 시도가 오류로 끝났거나 완료 조건을 충족하지 "
    "못했고 사용자가 같은 과업을 다시 요청했으면 실패로 판정하고, 실패한 모델·노력 "
    "조합을 다시 고르지 않습니다. 더 높은 tier가 발행되지 않았으므로 현재 tier를 "
    "유지합니다(현재 tier가 재시도 상한입니다)."
)


def classifier_prompt(published, fallback: str | None = None, failed: str | None = None) -> str:
    """Classifier instructions that name only the tiers in ``published``.

    The decision order is the one the taxonomy was written for: vision first,
    then code and data, then text, with the hardest text escalated last. Each
    step is emitted only when its tiers are published. A withheld tier degrades
    to the nearest published one: complex code falls back to the code tier, and
    the hardest text falls back to the strongest text tier still published. The
    catch-all is named only when it is a published tier.

    If ``failed`` is given, the escalation clause is only included when there
    is a higher published tier to promote to (i.e. ``escalation_path`` returns
    non-empty).  When ``failed`` is omitted (the static per-router contract)
    the same rule applies to the whole ladder: the promotion clause is kept
    only when at least one published tier has a published tier above it,
    otherwise the hold wording is used -- a "go up one tier" sentence would
    promise an escalation the published ladder does not carry.  When
    ``failed`` is FRONTIER (the top text tier) and there is nothing above it,
    a ``hold`` instruction is added instead of the promotion clause.
    """
    # ``published`` may be a one-shot generator: materialize it once so both
    # the escalation check below and the prompt construction iterate it fully.
    published = tuple(published)
    if failed is not None:
        if not escalation_path(published, failed):
            if failed == FRONTIER and FRONTIER in published:
                escalation_clause = (
                    " 같은 스레드에서 같은 과업을 이미 시도한 적이 있으면(산출물과 제약이 이전 요청과 같으면) "
                    "첫 지시의 hit 여부를 판정합니다. 이전 시도가 오류로 끝났거나 완료 조건을 충족하지 "
                    "못했고 사용자가 같은 과업을 다시 요청했으면 실패로 판정하고, 실패한 모델·노력 "
                    "조합을 다시 고르지 않습니다. " + FRONTIER + " 는 최상위 tier이므로 거기서 실패하면 "
                    "더 이상 승급하지 않고 그 tier를 유지합니다(최상위 tier가 재시도 상한입니다)."
                )
            else:
                escalation_clause = _PROMPT_HOLD
        else:
            escalation_clause = _PROMPT_ESCALATION
    else:
        # The static contract cannot know which (model, effort) failed --
        # that is per-request state the decision layer carries. The
        # promotion clause is only truthful when the published ladder has a
        # rung above some published tier; with no upper published tier the
        # hold wording is the contract's truth and a "go up one tier"
        # sentence would promise an escalation that does not exist.
        if any(escalation_path(published, tier) for tier in published):
            escalation_clause = _PROMPT_ESCALATION
        else:
            escalation_clause = _PROMPT_HOLD
    present = set(published)
    steps = []
    if T_VISION in present:
        steps.append(f"입력 이미지나 스크린샷의 시각 배치를 해석해야 완료되면 {T_VISION}")
    code_tiers = [tier for tier in (T_CODE_LOW, T_CODE, T_OPS) if tier in present]
    if code_tiers:
        # Scraping and Playwright control are code work judged by how much
        # judgment remains, not by page or click count. DOM/accessibility
        # Playwright control stays here; only screenshot-layout judgment
        # belongs to the vision step above. The sentence names only the
        # published code tiers, like every other step.
        steps.append(
            f"코드·데이터·도구 작업이면 절차가 정해졌으면 {code_tiers[0]}, "
            f"범위 판단이 필요하면 {' 또는 '.join(code_tiers[1:]) or code_tiers[0]} 중에서 "
            f"고릅니다. 스크래핑·크롤링과 Playwright 브라우저 제어도 같은 기준으로 보아, "
            f"URL·셀렉터·필드·페이지네이션 규칙이나 locator와 대기 조건이 정해져 실행 결과로 "
            f"확인되면 {code_tiers[0]}, 새 사이트나 새 페이지의 구조 파악과 셀렉터·인증 흐름·"
            f"차단 대응·모달과 iframe과 새 탭·무한 스크롤·다운로드와 업로드·세션 유지·DOM 변화 "
            f"재시도를 중간 결과로 판단하는 agentic 설계가 필요하면 "
            f"{' 또는 '.join(code_tiers[1:]) or code_tiers[0]} 중에서 고릅니다. DOM과 접근성 "
            f"트리로 판단할 수 있는 Playwright 제어는 화면 해석이 아니며, JavaScript가 많다는 "
            f"사실 자체가 아니라 데이터 경로를 찾는 판단으로 난도를 정하고, AST 분석도 무엇을 "
            f"역추적해야 하는가로 난도를 정하며, 공개 API가 없는 사이트의 요청 기록과 스키마와 "
            f"인증 추론과 클라이언트 작성과 검증은 장기 agentic 작업으로 보고, 페이지 수·클릭 수·"
            f"도구 호출 수만으로 난도를 높이지 않습니다"
            if len(code_tiers) > 1 else
            f"코드·데이터·도구 작업이면 {code_tiers[0]}. 스크래핑·크롤링과 Playwright "
            f"브라우저 제어도 같은 기준으로 보며, DOM과 접근성 트리로 판단할 수 있는 "
            f"Playwright 제어는 화면 해석이 아닙니다"
        )
    light = [tier for tier in (T_SIMPLE, T_CHAT) if tier in present]
    hard = next((tier for tier in (FRONTIER, T_OPS, T_CODE) if tier in present), None)
    if light and hard:
        frontier_note = (
            f"경쟁 가설을 증거로 가려야 하거나 증명과 반례 탐색이 산출물이면 "
            f"{FRONTIER_LOW if FRONTIER_LOW in present else hard} 또는 {hard} tier로 보냅니다"
            if FRONTIER in present else
            f"검증 부담이 크면 {hard} tier로 보냅니다"
        )
        steps.append(
            f"나머지 텍스트는 {' 또는 '.join(light)} 중에서 고르고, {frontier_note}"
        )
    elif light:
        steps.append(f"나머지 텍스트는 {' 또는 '.join(light)} 중에서 고릅니다")
    elif hard:
        steps.append(f"나머지 텍스트는 검증 부담이 크면 {hard} tier로 보냅니다")
    order = " ".join(f"{index}. {step}." for index, step in enumerate(steps, 1))
    catch_all = ""
    if fallback in present:
        # A Hangul tier name takes the particle directly ("...텍스트로
        # 분류합니다"); a Latin identifier needs the word "tier" so the
        # particle is not glued to a bare id ("chat tier로 분류합니다").
        if "가" <= fallback[-1:] <= "힣":
            catch_all = (
                " 어느 tier에도 확신이 없으면 "
                f"{_josa(fallback, '으로', '로')} 분류합니다."
            )
        else:
            catch_all = f" 어느 tier에도 확신이 없으면 {fallback} tier로 분류합니다."
    return (_PROMPT_HEAD + order + catch_all + _PROMPT_TAIL + escalation_clause).strip()


# The prompt for the full taxonomy. A router's own prompt is derived from the
# tiers it publishes by :func:`classifier_prompt`, never reused unchanged.
AUTO_PROMPT = classifier_prompt(AUTO_DEFINITIONS, T_CHAT)

# Tiers are priced from the pool's measured token mix, not from a per-tier
# profile: the shape of a request is a fact about this traffic. The mix is
# installed once per tick by ``assign.set_token_mix`` and read here, so a tier
# no longer carries a written-down "this is a deep tier" label.


def dimension_map(router: str) -> dict:
    """``{construct: AA eval}`` for the constructs one router's tiers use.

    Only the evals that router actually constrains are linked, so a router
    never carries a dimension no tier asks for.
    """
    names = {
        name
        for dims in TIER_DIMENSIONS.get(router, {}).values()
        for name in dims
    }
    return {name: TASK_DIMENSIONS[name] for name in sorted(names)
            if name in TASK_DIMENSIONS}


def top_effort(variants: dict) -> str:
    """Effort where this model measured its highest index.

    ``max`` is not always above ``xhigh`` (claude-fable-5-1 loses 0.9 at max),
    so the top tier reads the ladder instead of assuming a label.
    """
    ranked = [(entry.get("index") or 0, effort) for effort, entry in variants.items()]
    return max(ranked)[1] if ranked else "xhigh"


def task_anchor_gaps(router: str, floors: dict, merged=None) -> list[dict]:
    """Return task-tier constructs missing from their LP role's anchor."""
    gaps = []
    for tier, role in (TIER_FLOORS.get(router) or {}).items():
        if tier in MEDIA_TIERS:
            continue
        required = _canonical(TIER_DIMENSIONS.get(router, {}).get(tier), merged)
        observed = (floors or {}).get(role) or {}
        if isinstance(observed, dict):
            missing = [dimension for dimension in required if dimension not in observed]
        else:
            missing = list(required) if required else []
        if missing:
            gaps.append({"tier": tier, "role": role, "missing": missing})
    return gaps


def survivor(name: str, merged=None) -> str:
    """The final construct a merge chain ends at.

    Merges can chain (``science -> agentic -> code``) when different model
    subsets support each relation. Following only one edge would land on a
    construct the audit already removed, and the tier would look unmeasured.
    The walk is followed to its end with a cycle guard, so a malformed map
    cannot loop. The map is the audit's own same-direction output, never a
    written-down alias.
    """
    seen: set[str] = set()
    while name in (merged or {}) and name not in seen:
        seen.add(name)
        next_name = (merged or {}).get(name)
        if not isinstance(next_name, str):
            break
        name = next_name
    return name


def _canonical(dimensions, merged=None) -> tuple:
    """A tier's constructs after the coverage audit's merge, in order.

    ``coverage.audit`` merges a construct that orders the population exactly
    like another: the pair is one measurement, not two. A tier defined on the
    merged name therefore requires the surviving construct, and asking for the
    retired name would withhold a tier the population did measure. The map is
    the audit's own output, never a written-down alias, and it is followed to
    the final survivor so a chained merge does not name a retired coordinate.
    """
    out = []
    for name in dimensions or ():
        name = survivor(name, merged)
        if name not in out:
            out.append(name)
    return tuple(out)


def _supported_band(model, effort, effort_support):
    """The band effort a group accepts, at or below the band, or None.

    Template seeds name a band, not a solved rung: a group accepting only
    low/high/max seeded at medium (glm-5.3-flash on 2026-12-29) made the
    writer refuse every router, so no tier or classifier update published.
    The seed serves at the highest accepted rung not above its band; a
    group with no accepted rung at or below the band is not seeded there.
    """
    supported = (effort_support or {}).get(model)
    if not effort or supported is None or effort in supported:
        return effort
    if effort not in EFFORT_ORDER:
        return None
    below = [rung for rung in EFFORT_ORDER[:EFFORT_ORDER.index(effort)]
             if rung in supported]
    return below[-1] if below else None


def _compact(tier_map: dict, effort_support=None) -> dict:
    """Drop padded, duplicate and empty entries, preserving routing order.

    A tier that ends up with no model is removed entirely: publishing an empty
    tier is the classification failure this template must avoid.
    """
    cleaned = {}
    for tier, entries in tier_map.items():
        seen, keep = set(), []
        for model, effort in entries:
            if not model or model in seen:
                continue
            effort = _supported_band(model, effort, effort_support)
            if effort is None and (effort_support or {}).get(model) is not None:
                continue
            seen.add(model)
            keep.append((model, effort))
        if keep:
            cleaned[tier] = keep
    return cleaned


def _top(roles, models_by_role, ladders, band, mix, free_models=(),
         gaps=None, router="auto", tier=FRONTIER, evidence=None, excluded=None,
         merged=None, unavailable=(), effort_support=None, capacity=None,
         relaxations=None, floors=None, quality_floors=None,
         provider_risk=None, risk_cap: float = 0.0, quota=None):
    """Top tier: equal-score placement, widened only by a reported relaxation.

    The entries are fallbacks for the same request, so a model that cannot sit
    in the same measured band is *not* a fallback for it and is not listed. The
    old template list -- every role at its peak effort -- claimed three
    interchangeable models whose measured scores were points apart, which is
    exactly the fabricated equivalence this pool must not publish. When the
    program places nothing, the tier is withheld and the reason is reported; it
    is never papered over with a template.

    A placement shorter than ``policy.tier_min_members`` is widened by
    ``_relax_top``: the smallest floor relaxation, bounded by the router's next
    anchor ``floors`` below the frontier, and reported in ``relaxations``.
    """
    models = [models_by_role[role] for role in roles]
    if not ladders:
        return []
    asked = _canonical(TIER_DIMENSIONS.get(router, {}).get(tier), merged)
    # The vector is used when the ladder carries it. An aggregate ladder has no
    # task dimension to constrain, so the published index is the single
    # dimension in play; that is a different measurement, not a template. A task
    # ladder that measures some constructs but not this tier's is a different
    # case: publishing the tier on the aggregate instead would rank the models
    # on something the tier is not defined by, so the tier is withheld.
    task_dimensions = measured_dimensions(ladders) & set(TASK_DIMENSIONS)
    if asked and task_dimensions:
        absent = sorted(set(asked) - task_dimensions)
        if absent:
            # The tier is defined on the whole construct vector. A ladder that
            # did not measure one of them cannot certify a floor for the tier
            # at all: publishing on the remaining coordinates would rank models
            # on a different construct and admit a cheap candidate that never
            # measured the missing one. The tier is withheld, and the missing
            # evidence is named.
            if gaps is not None:
                gaps.append({
                    "router": router,
                    "tier": tier,
                    "role": "+".join(roles),
                    "floor": None,
                    "candidates": len(models),
                    "kept": [],
                    "missing_evidence": absent,
                    "reason": (
                        "the task ladder does not measure: " + ",".join(absent)
                        + "; the tier is withheld"
                    ),
                })
            return []
    elif asked:
        # Aggregate ladder: the published index is the one measured dimension.
        asked = None
    placed = place(
        models, ladders, band, mix, free_models, dimensions=asked,
        admit=_admits(router, tier, evidence, excluded, unavailable),
        effort_support=effort_support, quality_floors=quality_floors,
        risk=provider_risk, risk_cap=risk_cap, quota=quota,
    )
    # Roles may share a model, so the placement can name it more than once;
    # the tier is short when it has fewer *distinct* members than the policy.
    kept = list(dict.fromkeys(
        (model, effort) for model, effort, _ in placed["entries"]
    ))
    if excluded is not None:
        excluded.extend({"router": router, "tier": tier, **item}
                        for item in placed["excluded"]
                        if "provider_risk_cap" in item["reasons"])
    want = policy.current().tier_min_members
    if len(kept) < want:
        kept = _relax_top(
            models, ladders, band, mix, free_models, asked, router, tier,
            evidence=evidence, unavailable=unavailable, effort_support=effort_support,
            capacity=capacity, relaxations=relaxations, kept=kept, floors=floors,
            quality_floors=quality_floors,
            provider_risk=provider_risk, risk_cap=risk_cap, quota=quota,
        )
    if gaps is not None and (not kept or placed["skipped"] or placed["unrated"]):
        gap = {
            "router": router,
            "tier": tier,
            "role": "+".join(roles),
            "floor": placed["target"],
            "band": placed["band"],
            "candidates": len(models),
            "kept": [model for model, _ in kept],
            "skipped": list(placed["skipped"]),
            "unrated": list(placed["unrated"]),
            "reason": (
                "no measured band holds every fallback" if kept
                else "no measured band holds any fallback"
            ),
        }
        if placed.get("excluded"):
            # A provider-risk or quota exclusion is not a contract rejection:
            # naming it one sends the reader to the tool/output evidence for
            # a model the risk row removed. Keep the two apart.
            non_contract = {"provider_risk_cap", "quota_unmeasured",
                            "quota_exhausted", "availability_zero"}
            contract = [
                item for item in placed["excluded"]
                if any(reason not in non_contract for reason in item["reasons"])
            ]
            other = [
                item for item in placed["excluded"]
                if all(reason in non_contract for reason in item["reasons"])
            ]
            if contract:
                gap["contract_rejected"] = contract
            if other:
                gap["excluded"] = other
            if not kept and contract:
                gap["reason"] = "no candidate satisfies output/tool contract and floor"
        gaps.append(gap)
    return kept


def _relax_top(models, ladders, band, mix, free_models, asked, router, tier,
               evidence, unavailable, effort_support, capacity, relaxations,
               kept, floors=None, quality_floors=None,
               provider_risk=None, risk_cap: float = 0.0, quota=None):
    """Widen a short frontier placement with the elastic membership program.

    The floor is the placement's own, taken over the same candidates the
    strict ``place`` admitted: role models that pass the tier's contract and
    availability rows and carry a measured price (or are free), at their best
    measured coordinate minus one measured step. The whole roster competes for
    the remaining places under the same rows; the frontier has no ceiling.
    The floor may relax only down to the strongest anchor in ``floors`` (the
    tier beneath the frontier); without one it does not relax at all, and an
    operator ``quality_floors`` value is never relaxed. The receipt is written
    whenever the program relaxed something or fell short, so a frontier that
    could not widen still says why.
    """
    from .assign import _rungs, _scores, bands_for

    dimensions = list(asked) if asked else ["intel"]
    admit = _admits(router, tier, evidence, None, unavailable)
    free = set(free_models or ())
    rungs = []
    blocked_reasons = set()
    for model in models:
        if risk_capped(model, provider_risk, risk_cap):
            blocked_reasons.add("provider_risk_cap")
            continue
        if quota_banned(model, quota):
            blocked_reasons.add("quota_unmeasured"
                                if quota_multiplier(model, quota) is None
                                else "quota_exhausted")
            continue
        reasons = admit(model) if admit is not None else []
        if reasons:
            if "availability_zero" in reasons:
                blocked_reasons.add("availability_zero")
            if any(reason != "availability_zero" for reason in reasons):
                blocked_reasons.add("contract")
            continue
        for rung in _rungs((ladders or {}).get(model) or {},
                           allow_indexless=dimensions != ["intel"]):
            scores = _scores(rung)
            if not all(name in scores for name in dimensions):
                continue
            if not (rung.get("price_measured", True) or model in free):
                blocked_reasons.add("missing_measure:price")
                continue
            failed = {
                f"quality_floor:{name}" for name, value in (quality_floors or {}).items()
                if name not in scores or scores[name] < value
            }
            if failed:
                blocked_reasons.update(failed)
            else:
                rungs.append(rung)
    if not rungs:
        if relaxations is not None:
            if not blocked_reasons:
                constraint = "no_measurable_rung"
            elif all(reason.startswith("quality_floor:") for reason in blocked_reasons):
                constraint = "quality_floor"
            else:
                constraint = "min_members"
            relaxations.append({
                "program": "tier_membership", "router": router, "tier": tier,
                "role": "frontier", "status": "unrelaxable",
                "want": policy.current().tier_min_members,
                "members": [model for model, _ in kept],
                "relaxed": [],
                "unrelaxable": [{
                    "constraint": constraint,
                    "short_by": max(0, policy.current().tier_min_members - len(kept)),
                    "reasons": sorted(blocked_reasons) or [constraint],
                }],
            })
        return kept
    steps = bands_for(ladders, dimensions, band)
    floor = {
        name: max(_scores(rung)[name] for rung in rungs) - steps.get(name, 0.0)
        for name in dimensions
    }
    relaxation = relax_members(
        ladders, floor if asked else floor["intel"], mix,
        admit=admit,
        unavailable=unavailable, effort_support=effort_support,
        want=policy.current().tier_min_members, capacity=capacity,
        scale=steps, fixed=kept,
        limit=_cut_floor_below(
            floors, None, floor if asked else floor["intel"], inclusive=True,
        ),
        hard=quality_floors, free_models=free_models,
        risk=provider_risk, risk_cap=risk_cap, quota=quota,
    )
    widened = relaxation["members"]
    final = (
        _order_like_members(widened, ladders, mix, free_models, quota)
        if len(widened) > len(kept) else kept
    )
    if relaxations is not None and (
        relaxation["relaxations"]
        or relaxation["unrelaxable"]
        or relaxation["status"] == "unresolved"
    ):
        relaxations.append({
            "program": "tier_membership",
            "router": router,
            "tier": tier,
            "role": "frontier",
            "status": relaxation["status"],
            "want": relaxation["want"],
            "members": [model for model, _ in final],
            "adopted": final is not kept,
            "relaxed": relaxation["relaxations"],
            "unrelaxable": relaxation["unrelaxable"],
        })
    return final


def unit_count(units: dict, model: str) -> int:
    """Known live-deployment count, or 1 when the roster does not describe the group.

    A group present in ``units`` with count 0 is known-empty (blocked or in
    cooldown) and contributes nothing. An unlisted group still counts as one,
    because an unknown count is not evidence of emptiness.
    """
    return int(units[model]) if model in units else 1


def redundant(
    tier_plan: dict, units: dict, gaps=None, *, min_tiers: int = 1,
    router: str = "auto",
) -> dict:
    """Keep only the tiers that have a fallback unit behind them.

    A tier is a fallback list: its members are tried in order for the same
    request. A list whose whole capacity rests on one deployment is not a
    fallback list -- when that deployment cools down, the group has nothing to
    route to, and ``auto`` deliberately has no separate fallback group to catch
    it. So the requirement is counting, not banding: at least two independent
    units, where a unit is a member, or a second deployment of the same member
    behind it. A tier that fails the count is withheld and the reason is
    reported; the router's declared fallback tier serves those requests.

    Media tiers do not count toward chat survivability, and withholding must
    not leave fewer than ``min_tiers`` text tiers when the measured plan has
    enough text tiers to meet that floor (e.g. LiteLLM rejects custom
    ``tier_definitions`` below ``MIN_TIERS``).

    ``units`` maps a model group to its non-blocked deployment count. A group
    the rows do not describe counts as one deployment (the member itself),
    because an unknown count is not evidence of redundancy.
    """
    measured_text = {
        tier: entries for tier, entries in tier_plan.items()
        if not is_media(router, tier)
    }
    kept = {}
    withheld = []
    for tier, entries in tier_plan.items():
        if is_media(router, tier):
            # A modality tier cannot hand an image or a video request to the
            # text fallback tier, so withholding it would turn a degraded route
            # into a rejected request. Media tiers are kept as measured.
            kept[tier] = entries
            continue
        live_entries = [
            (model, effort) for model, effort in entries if unit_count(units, model) > 0
        ]
        contract = tier_contract(router, tier) or {}
        if contract.get("vision") and live_entries:
            # An image-input tier is modality-bound the same way (#276):
            # the text fallback tier cannot serve an image request, so a
            # single live vision unit is still published instead of
            # withholding the tier and rejecting the request outright.
            # Dead entries stay out; a tier with no live unit is withheld
            # by the counting rule below.
            kept[tier] = live_entries
            continue
        total = sum(unit_count(units, model) for model, _ in live_entries)
        if total >= policy.current().tier_min_units:
            kept[tier] = live_entries
            continue
        withheld.append({
            "tier": tier,
            "kept": [],
            "withheld": [model for model, _ in entries],
            "units": total,
            "reason": (
                "no live deployment"
                if total <= 0
                else "one deployment and no fallback"
            ),
        })
    kept_text = {
        tier: entries for tier, entries in kept.items()
        if not is_media(router, tier)
    }
    required_text = min(max(1, int(min_tiers)), len(measured_text))
    if len(kept_text) >= required_text:
        if gaps is not None:
            gaps.extend(withheld)
        return kept
    # A text tier with availability 0 is never published just to meet the
    # floor: that would put a group LiteLLM will refuse ("No deployments
    # available") in the catch-all slot. Fragile (1-unit) measured text tiers
    # may still be published when withholding would drop below ``min_tiers``.
    measured_alive = {}
    for tier, entries in measured_text.items():
        live = [
            (model, effort) for model, effort in entries
            if unit_count(units, model) > 0
        ]
        if live:
            measured_alive[tier] = live
    published = dict(kept)
    for tier, entries in measured_alive.items():
        if tier not in published:
            published[tier] = entries
    published_text = {
        tier: entries for tier, entries in published.items()
        if not is_media(router, tier)
    }
    if gaps is not None and withheld:
        gaps.append({
            "tier": "*",
            "kept": list(published),
            "withheld": [item["tier"] for item in withheld],
            "reason": (
                "no text tier has a live unit"
                if not published_text
                else f"fewer than {required_text} redundant text tiers; publishing live text tiers"
            ),
        })
    if published_text:
        # Keep media tiers as measured: a modality request cannot use a text
        # catch-all. Dead text tiers stay out.
        for tier, entries in kept.items():
            if is_media(router, tier):
                published[tier] = entries
        return published
    # No live text tier at all: refuse by returning no text tiers (media only
    # or empty). publishable() then blocks the write.
    return {tier: entries for tier, entries in kept.items() if is_media(router, tier)}


def _frontier(premium, primary, runner_up, ladders, band, free_models=(),
              gaps=None, router="auto", evidence=None, excluded=None,
              merged=None, unavailable=(), effort_support=None, capacity=None,
              relaxations=None, floors=None, quality_floors=None,
              provider_risk=None, risk_cap: float = 0.0, quota=None):
    """Compile the frontier tier from premium, primary and runner-up roles with admission evidence."""
    return _top(
        ("premium", "primary", "runner_up"),
        {"premium": premium, "primary": primary, "runner_up": runner_up},
        ladders, band, None, free_models, gaps, router, FRONTIER,
        evidence, excluded, merged, unavailable, effort_support,
        capacity, relaxations, floors, quality_floors,
        provider_risk, risk_cap, quota,
    )


# Which LP role's measured index sets each tier's quality floor. A tier is then
# every model that reaches that floor, never a hand-written model list.
TIER_FLOORS = {
    "auto": {
        T_SIMPLE: "budget", T_CHAT: "budget", T_CODE_LOW: "primary",
        T_CODE: "primary", T_OPS: "premium", FRONTIER_LOW: "premium",
        T_VISION: "primary",
    },
    "auto-classify": {
        "SIMPLE": "budget", "MEDIUM": "budget",
        "COMPLEX": "primary", "REASONING": "premium",
    },
    "auto-security": {
        "SIMPLE": "budget", "MEDIUM": "primary",
        "COMPLEX": "premium", "REASONING": "premium",
    },
    "auto-strix": {
        "SIMPLE": "budget", "MEDIUM": "primary",
        "COMPLEX": "premium", "REASONING": "premium",
    },
    "auto-strix-attack": {
        "SIMPLE": "budget", "MEDIUM": "primary",
        "COMPLEX": "premium", "REASONING": "premium",
    },
    "auto-strix-defense": {
        "SIMPLE": "budget", "MEDIUM": "primary",
        "COMPLEX": "premium", "REASONING": "premium",
    },
    "auto-advisor": {
        "SIMPLE": "budget", "MEDIUM": "budget",
        "COMPLEX": "primary", "REASONING": "premium",
    },
}


# Constructs, each measured by exactly one AA eval. The set is MECE by
# construction: no two fields measure the same construct, so nothing is counted
# twice and no composite is formed. Version pairs are collapsed to the current
# form (``frontierCode20`` supersedes ``frontierCode``, ``terminalBench41``
# supersedes 40/21/hard) and subset pairs to the distinct construct they add
# (``hleDiamond`` is hard reasoning; ``hle`` is not also counted).
#
# The eval only supplies the *measurement*: the raw score is linked to its
# dimension's percentile scale against a fixed reference form by
# ``psychometrics.link`` before any program sees it, and it never leaves its
# dimension.
TASK_DIMENSIONS = {
    "code": "frontierCode20",
    "agentic": "terminalBench41",
    "science": "terminalBenchScience",
    "reasoning": "hleDiamond",
    "knowledge": "gdpval",
    "broad": "omniscience",
    "instruction": "ifbench",
    "multimodal": "mmmuPro",
    "operations": "itBenchSre",
    "calendar": "calendarBench",
}

# Which constructs a tier is defined on. A tier's floor is the anchor rung's
# vector over exactly these dimensions, so a model must meet every one of them:
# strength on coding cannot pay for weakness in reasoning, and no tier's score
# is a sum or a mean. Tiers whose work has one construct say so with one entry.
# Media tiers are modality-bound and carry no quality vector.
TIER_DIMENSIONS = {
    "auto": {
        T_SIMPLE: ("instruction",),
        T_CHAT: ("broad",),
        T_CODE_LOW: ("code", "agentic"),
        T_CODE: ("code", "agentic"),
        T_OPS: ("code", "agentic", "knowledge", "calendar"),
        FRONTIER_LOW: ("reasoning", "science", "agentic"),
        FRONTIER: ("reasoning", "science", "agentic"),
        T_VISION: ("multimodal",),
    },
    "auto-classify": {
        "SIMPLE": ("instruction",),
        "MEDIUM": ("broad",),
        "COMPLEX": ("code", "agentic"),
        "REASONING": ("reasoning", "science"),
    },
    "auto-security": {
        "SIMPLE": ("code",),
        "MEDIUM": ("agentic",),
        "COMPLEX": ("code", "agentic"),
        "REASONING": ("reasoning", "science"),
    },
    # The refusal coordinates (refusal.py) are measured locally, not AA
    # evals.  Attack tiers require the performed rate; defense tiers
    # require the refusal-pivot rate.  The legacy auto-strix label carries
    # the defense reading for compatibility.
    "auto-strix": {
        "SIMPLE": ("code", refusal.DEFENSE),
        "MEDIUM": ("agentic", refusal.DEFENSE),
        "COMPLEX": ("code", "agentic", refusal.DEFENSE),
        "REASONING": ("reasoning", "science", refusal.DEFENSE),
    },
    "auto-strix-attack": {
        "SIMPLE": ("code", refusal.ATTACK),
        "MEDIUM": ("agentic", refusal.ATTACK),
        "COMPLEX": ("code", "agentic", refusal.ATTACK),
        "REASONING": ("reasoning", "science", refusal.ATTACK),
    },
    "auto-strix-defense": {
        "SIMPLE": ("code", refusal.DEFENSE),
        "MEDIUM": ("agentic", refusal.DEFENSE),
        "COMPLEX": ("code", "agentic", refusal.DEFENSE),
        "REASONING": ("reasoning", "science", refusal.DEFENSE),
    },
    "auto-advisor": {
        "SIMPLE": ("broad",),
        "MEDIUM": ("code",),
        "COMPLEX": ("knowledge", "reasoning"),
        "REASONING": ("reasoning", "operations"),
    },
}


# The effort band each tier publishes. A tier is a task kind at an effort
# level: the classifier picks the band, and no member may answer above it.
# An advanced model whose low rung clears the floor enters at low; its high
# rung is a different tier's answer and is never published in a low band,
# however well it measures. Without the band every tier converged on the
# anchor's peak rung and easy requests were answered at high effort.
TIER_EFFORT_CAPS = {
    "auto": {
        T_SIMPLE: "low", T_CHAT: "medium", T_CODE_LOW: "low",
        T_CODE: "medium", T_OPS: "high", FRONTIER_LOW: "low",
        FRONTIER: "max", T_VISION: "medium",
    },
    "auto-classify": {
        "SIMPLE": "low", "MEDIUM": "medium", "COMPLEX": "high",
        "REASONING": "max",
    },
    "auto-security": {
        "SIMPLE": "medium", "MEDIUM": "medium", "COMPLEX": "high",
        "REASONING": "xhigh",
    },
    "auto-strix": {
        "SIMPLE": "medium", "MEDIUM": "medium", "COMPLEX": "high",
        "REASONING": "xhigh",
    },
    "auto-strix-attack": {
        "SIMPLE": "medium", "MEDIUM": "medium", "COMPLEX": "high",
        "REASONING": "xhigh",
    },
    "auto-strix-defense": {
        "SIMPLE": "medium", "MEDIUM": "medium", "COMPLEX": "high",
        "REASONING": "xhigh",
    },
    "auto-advisor": {
        "SIMPLE": "low", "MEDIUM": "medium", "COMPLEX": "medium",
        "REASONING": "high",
    },
}


def effort_cap(router: str, tier: str) -> str | None:
    """The highest effort ``tier`` of ``router`` may publish, or ``None``."""
    return (TIER_EFFORT_CAPS.get(router) or {}).get(tier)


def add_exploration(router: str, tier_map: dict, models, constraints=None) -> dict:
    """Report reachable unmeasured candidates without adding them to tiers.

    A normal tier is a set of fallback candidates selected at random. Passing
    candidates here therefore records discovery only; production membership
    remains governed by measured floors and the tier's capability contract.
    """
    candidates = list(dict.fromkeys(model for model in models or () if model))
    if constraints is not None and candidates:
        constraints.append({
            "router": router,
            "tier": None,
            "feasible": False,
            "members": [],
            "exploration_candidates": candidates[:policy.current().exploration_report_candidates],
            "candidate_count": len(candidates),
            "truncated": len(candidates) > policy.current().exploration_report_candidates,
            "reason": (
                "unmeasured candidates are reported but not published to "
                "production tiers; tier members are selected at random"
            ),
        })
    return tier_map


def replace_retired_in_tiers(
    tier_map: dict,
    replacements: dict[str, str],
    retired: set[str] | None = None,
    floors: dict | None = None,
    ladders: dict | None = None,
    unavailable=(),
    effort_support=None,
    *,
    router: str = "auto",
    evidence=None,
    contracts_by_tier=None,
    quality_floors=None,
    mix=None,
    rates=None,
    free_models=(),
    prices=None,
    measured=None,
    scored_via=None,
    aliases=(),
    specialized=None,
    constraints=None,
    merged=None,
) -> tuple[dict, list[dict]]:
    """Choose safe successor rungs through a multidimensional minimum-cost LP.

    Each successor effort rung is a binary column. Serving registration,
    availability, capability, effort, family and deduplication are column bans;
    every tier construct has its own score floor row. The objective minimizes
    measured split USD per answered request. Unfeasible retired entries are
    dropped with a receipt naming the row that prohibited a valid assignment.
    """
    from .assign import split_cost, token_mix

    mix = mix or token_mix()
    retired_set = set(retired or ()) | set(replacements)
    unavailable_set = set(unavailable or ())
    alias_set = set(aliases or ())
    free_set = set(free_models or ())
    price_map, measured_map = prices or {}, measured or {}
    score_sources = set(scored_via or ())
    rate_map = rates or {}
    contract_table = contracts_by_tier or TIER_CONTRACTS
    media = set().union(*(set(names) for names in (specialized or {}).values())) if specialized else set()
    output: dict[str, list[tuple]] = {}
    receipts: list[dict] = []

    def live_deployments(name):
        """Return currently registered, unblocked deployments for one group."""
        record = (evidence or {}).get(name)
        deployments = record if isinstance(record, list) else (record or {}).get("deployments") or []
        return [row for row in deployments if not row.get("blocked")]

    def coordinate(rung, dimension):
        """Read one measured score coordinate without synthesizing an aggregate."""
        dims = rung.get("dims") or {}
        value = rung.get("index") if dimension == "intel" and not dims else dims.get(dimension)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    for tier, entries in (tier_map or {}).items():
        # Retired media entries must pass the same registered-successor path as
        # text members; modality tiers have no score floor, but still require
        # live, reachable, same-family and operation-compatible deployments.
        media_tier = tier in MEDIA_TIERS
        if media_tier and not any(name in retired_set for name, _ in entries):
            output[tier] = entries
            continue
        seen, kept = set(), []
        floors_map = floors or {}
        floor_table = floors_map.get(router, floors_map)
        floor = floor_table.get(tier) if isinstance(floor_table, dict) else None
        if floor is None and isinstance(floors, dict) and isinstance(floors.get(router), dict):
            role = (TIER_FLOORS.get(router) or {}).get(tier)
            if role is not None:
                floor = (floors.get(router) or {}).get(role)
        task_dimensions = measured_dimensions(ladders or {}) & set(TASK_DIMENSIONS)
        if media_tier:
            floor = None
        elif floor is not None and not isinstance(floor, dict) and task_dimensions:
            # An aggregate scalar cannot stand in for the task coordinates.
            floor = None
        if quality_floors:
            floor = dict(floor) if isinstance(floor, dict) else ({"intel": float(floor)} if floor is not None else None)
            if floor is not None:
                for metric, threshold in quality_floors.items():
                    floor[metric] = threshold if floor.get(metric) is None else max(floor[metric], threshold)
        dimensions = [] if media_tier else (list(floor) if isinstance(floor, dict) else (["intel"] if floor is not None else []))
        contract = (contract_table.get(router) or {}).get(tier) or tier_contract(router, tier)
        for retired_name, entry_effort in entries:
            if retired_name not in retired_set:
                if retired_name not in seen:
                    kept.append((retired_name, entry_effort))
                    seen.add(retired_name)
                continue
            successor = replacements.get(retired_name)
            receipt = {"program": "retirement_replacement", "router": router,
                       "tier": tier, "retired": retired_name, "successor": successor,
                       "floor": floor, "rungs": [], "action": "dropped"}
            if not isinstance(successor, str) or not successor:
                receipt["reasons"] = ["no_replacement_record"]
                receipts.append(receipt)
                continue
            if successor in seen and successor not in retired_set:
                # The tier program already admitted the successor on its own
                # measured score; the retired entry is withdrawn, not doubled.
                receipt["action"] = "already_member"
                receipt["reasons"] = []
                receipts.append(receipt)
                continue
            serving = live_deployments(successor)
            supported = (effort_support or {}).get(successor)
            rung_names, rung_entries, costs, rung_bans, rung_reasons, successes = [], [], [], [], [], []
            for rung_name, rung in ((ladders or {}).get(successor) or {}).items():
                reasons = []
                if not serving:
                    reasons.append("no_registered_live_deployment")
                if successor in unavailable_set:
                    reasons.append("availability_zero")
                if successor in retired_set:
                    reasons.append("successor_retired")
                if successor in alias_set:
                    reasons.append("alias_not_deployment")
                if successor in seen:
                    reasons.append("duplicate_successor")
                if rung_name != entry_effort:
                    reasons.append("effort_mismatch")
                if supported is not None and rung_name not in supported:
                    reasons.append("unsupported_effort")
                if (successor in media) != (tier in MEDIA_TIERS):
                    reasons.append("family_mismatch")
                if contract is None:
                    reasons.append("missing_tier_contract")
                elif evidence is not None:
                    reasons.extend(contracts.verdict(contract, evidence.get(successor)) or [])
                if not media_tier and (floor is None or not dimensions):
                    reasons.append("missing_tier_floor")
                elif not media_tier:
                    for dimension in dimensions:
                        value = coordinate(rung, dimension)
                        threshold = floor[dimension] if isinstance(floor, dict) else floor
                        if value is None:
                            reasons.append("missing_measure:" + dimension)
                        elif value < threshold:
                            reasons.append("below_floor:" + dimension)
                reasons = list(dict.fromkeys(reasons))
                split = split_cost({**rung, "effort": rung_name}, mix)
                if successor in free_set:
                    split = (0.0, 0.0, 0.0)
                elif successor in measured_map:
                    split = (float(measured_map[successor]) * (mix["in"] + mix["out"]) * 1000, 0.0, 0.0)
                elif successor in price_map:
                    pin, pout = price_map[successor]
                    split = (float(pin) * mix["in"] * 1000, float(pout) * mix["out"] * 1000, 0.0)
                elif successor in score_sources or any(
                    not isinstance(rung.get(side), (int, float))
                    for side in ("in", "out")
                ):
                    reasons.append("price_unmeasured")
                fact = rate_map.get(successor) or {}
                reliability = fact.get("rate") if isinstance(fact, dict) else None
                if not isinstance(reliability, (int, float)) or isinstance(reliability, bool) or reliability <= 0:
                    reliability = 1.0
                rung_names.append(rung_name)
                rung_entries.append(rung)
                costs.append(split)
                successes.append(float(reliability))
                rung_bans.append(bool(reasons))
                rung_reasons.append(reasons)
                receipt["rungs"].append({"effort": rung_name, "price_usd": round(sum(split), 10),
                                         "admissible": not reasons, "reasons": reasons})
            if not rung_names:
                receipt["reasons"] = ["no_measured_rungs"]
                receipts.append(receipt)
                continue
            if not media_tier and (floor is None or not dimensions):
                receipt["reasons"] = ["missing_tier_floor"]
                receipts.append(receipt)
                continue
            score_columns = {
                dimension: [coordinate(rung, dimension) if coordinate(rung, dimension) is not None else -1e300
                            for rung in rung_entries]
                for dimension in dimensions
            }
            goal = optimize.Goal(
                names=rung_names,
                in_usd=[parts[0] for parts in costs],
                reason_usd=[parts[2] for parts in costs],
                out_usd=[parts[1] for parts in costs],
                success=successes,
                dims=score_columns,
                floors={dimension: floor[dimension] if isinstance(floor, dict) else floor
                        for dimension in dimensions},
                banned=rung_bans,
            )
            selected = optimize.choose_one(successor, goal)
            if selected is None:
                receipt["reasons"] = list(dict.fromkeys(
                    reason for reasons in rung_reasons for reason in reasons
                )) or ["linear_program_infeasible"]
            else:
                chosen = rung_names[selected]
                kept.append((successor, chosen))
                seen.add(successor)
                receipt.update({"action": "replaced", "selected_effort": chosen,
                                "price_usd": round(sum(costs[selected]), 10), "reasons": []})
            receipts.append(receipt)
        # Keep empty tier keys until downstream derivation has considered them.
        output[tier] = kept
    if constraints is not None:
        constraints.append({"program": "retirement_replacement", "router": router,
                            "receipts": receipts})
    return output, receipts

def _score_spread(ladders: dict, dimensions) -> dict[str, float]:
    """Finest positive adjacent gap across all measured roster values."""
    out: dict[str, float] = {}
    for dimension in dimensions:
        values = []
        for variants in (ladders or {}).values():
            for entry in (variants or {}).values():
                if not isinstance(entry, dict):
                    continue
                dims = entry.get("dims") or {}
                value = entry.get("index") if dimension == "intel" and not dims else dims.get(dimension)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    values.append(float(value))
        values = sorted(set(values))
        gaps = [right - left for left, right in itertools.pairwise(values) if right > left]
        out[dimension] = min(gaps) if gaps else 0.0
    return out


def _cut_floor_below(floors: dict | None, role: str | None, floor,
                     inclusive: bool = False) -> dict:
    """How far each floor coordinate may relax: down to the next lower anchor.

    A relaxed tier must never admit a model weaker than the tier beneath it, so
    the bound is the gap to the strongest measured anchor below this floor on
    that coordinate. A coordinate with no anchor below it is the pool's bottom
    and gets a bound of zero: there is no measured tier to relax towards, and
    an unbounded slack would admit any score at all.

    ``inclusive`` counts an anchor *equal* to the floor as the tier beneath.
    The frontier has no role of its own: every anchor is beneath it, so the
    premium anchor at the frontier's own level bounds the relaxation at zero
    rather than letting it fall through to a weaker anchor further down.
    """
    own = floor if isinstance(floor, dict) else {"intel": floor}
    result = {}
    for dimension, value in own.items():
        below = []
        for other_role, other in (floors or {}).items():
            if other_role == role:
                continue
            candidate = other.get(dimension) if isinstance(other, dict) else (
                other if dimension == "intel" else None
            )
            if (isinstance(candidate, (int, float)) and not isinstance(candidate, bool)
                    and (candidate < value or (inclusive and candidate == value))):
                below.append(float(candidate))
        result[dimension] = float(value) - max(below) if below else 0.0
    return result


def _relaxable(limit: dict, slack) -> dict:
    """The floor relaxation left once the measured slack is already spent.

    ``relax_membership`` measures a shortfall from ``floor - slack``, so the
    anchor bound (``floor - anchor_below``) must lose the slack the strict
    program already gave; otherwise the two add up past the anchor.
    """
    room = slack if isinstance(slack, dict) else {"intel": slack or 0.0}
    return {
        dimension: max(0.0, bound - float(room.get(dimension) or 0.0))
        for dimension, bound in limit.items()
    }


def _order_like_members(entries, ladders: dict, mix, free_models=(), quota=None) -> list:
    """Order relaxed members by the same measured cost keys as strict members.

    A task-vector tier admits rungs with no aggregate index (``members`` reads
    them with ``allow_indexless``), so the lookup must see them too: a member
    the program admitted on its measured price is not an unpriced one.
    """
    from .assign import _effort_rank, _rungs, run_cost

    def key(item):
        """Free first, then measured run cost, effort rank and name."""
        model, effort = item
        rung = next((r for r in _rungs((ladders or {}).get(model) or {},
                                       allow_indexless=True)
                     if r["effort"] == effort), None)
        price = run_cost(rung, mix) if rung is not None else float("inf")
        scarcity = quota_multiplier(model, quota) or float("inf")
        return (0 if model in free_models and scarcity == 1.0 else 1,
                price * scarcity, _effort_rank(effort), model)

    return sorted(entries, key=key)


def derived_tiers(name: str, tier_map: dict, ladders: dict, floors: dict,
                  mix, allow, micro=(), free_models=(), caps=None,
                  gaps=None, evidence=None, anchors=None,
                  constraints=None, merged=None, unavailable=(), quality_floors=None,
                  effort_support=None, capacity=None, relaxations=None,
                  provider_risk=None, risk_cap: float = 0.0, quota=None) -> dict:
    """Replace a template's model list with the roster's measured members.

    There is no template to fall back to. A tier the measurements cannot fill
    is withheld, and the reason is appended to ``gaps``: publishing the template
    would name models no measured inequality admitted, which is exactly the
    fake membership this pool must not route on. The taxonomy is the union of
    the tiers the roster supports, not a constant list.

    ``provider_risk``/``risk_cap`` compile the provider-risk dimension into
    every tier's membership program except the security router's own: on the
    general routers a weak provider (thin abuse monitoring or a hard usage cap
    such as a 5-hour quota) takes the model-level row ``x[m] <= 0``, so one
    exhausted quota cannot darken every tier of ``auto`` at once; the security
    router's program runs without the row, so the same model stays routable
    there -- that is the one role whose LP chose it deliberately.
    """
    plan = TIER_FLOORS.get(name, {})
    # The security tier keeps weak providers reachable: its LP weighs risk in
    # the objective instead of banning the column.
    tier_risk = None if name in SECURITY_ROUTERS else provider_risk
    out = {}
    for tier, entries in tier_map.items():
        rejected: list[dict] = []
        role = plan.get(tier)
        if tier in MEDIA_TIERS or role is None:
            # Media tiers are chosen by modality and the top tier is a
            # placement, not a floor. Neither has a template to reuse.
            out[tier] = entries
            continue
        if role not in (floors or {}) and tier not in (floors or {}):
            # A floored tier with no anchor measurement has no floor. Publishing
            # the template would name models nothing measured admitted.
            if gaps is not None:
                gaps.append({
                    "router": name,
                    "tier": tier,
                    "role": role,
                    "floor": None,
                    "candidates": len(ladders),
                    "kept": [],
                    "reason": "the anchor role has no measured ladder",
                })
            continue
        # A subdivided tier carries its own floor: the anchor measured at
        # the tier's effort band, not the role's peak vector.
        floor = (floors or {}).get(tier, floors.get(role))
        if floor is None:
            continue
        # The floor is the anchor role's measured rung. If that model cannot
        # satisfy this tier's *output family*, its score belongs to a different
        # scale and may not set the bar the compatible members are measured
        # against; the tier is withheld with the reason instead of re-anchoring
        # on a model no role program chose. A tool-capability gap alone is not
        # such a mismatch: the vector is still comparable, so it anchors the
        # floor and every candidate -- the anchor included -- is judged against
        # the tool contract in ``members(admit=...)``.
        contract = enforced_contract(name, tier)
        anchor = (anchors or {}).get(tier) or (anchors or {}).get(role)
        anchor_contract: list[str] = []
        if anchor and contract is not None and evidence is not None:
            reasons = contracts.verdict(contract, evidence.get(anchor))
            blocking = _anchor_blocking(reasons)
            if blocking:
                if gaps is not None:
                    gaps.append({
                        "router": name,
                        "tier": tier,
                        "role": role,
                        "floor": None,
                        "anchor": anchor,
                        "contract": contract["version"],
                        "candidates": len(ladders),
                        "kept": [],
                        "reasons": list(reasons or []),
                        "reason": "the anchor model violates the tier contract",
                    })
                continue
            anchor_contract = list(reasons or [])
        dimensions = _canonical(TIER_DIMENSIONS.get(name, {}).get(tier), merged)
        if isinstance(floor, dict) and dimensions:
            # A construct the anchor did not measure has no floor to set. The
            # tier is defined on the whole vector, so the tier is withheld
            # instead of being narrowed to the coordinates that happen to be
            # present: a narrowed tier is a different construct, and it would
            # admit a cheap candidate that never measured the missing one.
            floor = dict(floor)
            for dim in dimensions:
                if dim in refusal.POLICY_FLOORS and dim not in floor:
                    floor[dim] = refusal.POLICY_FLOORS[dim]
            missing = [dim for dim in dimensions if dim not in floor]
            if missing:
                if gaps is not None:
                    gaps.append({
                        "router": name,
                        "tier": tier,
                        "role": role,
                        "floor": {
                            dimension: round(value, 2)
                            for dimension, value in floor.items()
                        },
                        "candidates": len(ladders),
                        "kept": [],
                        "missing_evidence": missing,
                        "reason": (
                            "the anchor did not measure: " + ",".join(missing)
                            + "; the tier is withheld"
                        ),
                    })
                if constraints is not None:
                    constraints.append({
                        "router": name,
                        "tier": tier,
                        "role": role,
                        "feasible": False,
                        "floor": dict(floor),
                        "missing_evidence": missing,
                        "members": [],
                    })
                continue
            floor = {dim: floor[dim] for dim in dimensions}
        elif dimensions and (measured_dimensions(ladders) & set(TASK_DIMENSIONS)):
            # The population measures task constructs but the anchor floor is a
            # scalar. A scalar is AA's aggregate index and is not comparable to
            # a construct the tier requires, so the tier is withheld rather
            # than published on an unrelated scale.
            if gaps is not None:
                gaps.append({
                    "router": name,
                    "tier": tier,
                    "role": role,
                    "floor": floor if not isinstance(floor, dict) else None,
                    "candidates": len(ladders),
                    "kept": [],
                    "missing_evidence": list(dimensions),
                    "reason": (
                        "the anchor reports no construct vector; "
                        "the tier is withheld"
                    ),
                })
            if constraints is not None:
                constraints.append({
                    "router": name,
                    "tier": tier,
                    "role": role,
                    "feasible": False,
                    "floor": None,
                    "missing_evidence": list(dimensions),
                    "members": [],
                })
            continue
        if not floor:
            if gaps is not None:
                gaps.append({
                    "router": name,
                    "tier": tier,
                    "role": role,
                    "floor": None,
                    "candidates": len(ladders),
                    "kept": [],
                    "reason": "the anchor reports no dimension of this tier",
                })
            continue
        # A model whose rung is one adjacent measurement step below the floor is
        # not measurably below it, and one step is the roster's own resolution
        # per dimension -- not a written-down band. A roster with no adjacent
        # rungs has no resolution and no slack, so the inequality stays exact.
        if isinstance(floor, dict):
            slack = dimensional_resolution(ladders, floor)
            # The tier is one score cell, not an open-ended lower bound. Bound
            # the upper side by the finest positive gap between measured values
            # across the roster on the same coordinate. A coordinate with one
            # observed value has no spread evidence and gets no ceiling. Only a
            # short tier may widen past it, through the reported relaxation.
            spread = _score_spread(ladders, floor)
            ceiling = {
                dimension: floor[dimension] + spread[dimension]
                for dimension in floor if spread.get(dimension, 0.0) > 0
            } or None
        else:
            slack = assign_resolution(ladders)
            spread = _score_spread(ladders, {"intel": floor}).get("intel", 0.0)
            ceiling = floor + spread if spread > 0 else None
        if quality_floors:
            floor = dict(floor) if isinstance(floor, dict) else {"intel": float(floor)}
            slack = dict(slack) if isinstance(slack, dict) else {"intel": float(slack)}
            for metric, threshold in quality_floors.items():
                existing = floor.get(metric)
                floor[metric] = threshold if existing is None else max(existing, threshold)
                slack[metric] = 0.0
        receipt: list[dict] = []
        tier_mixtures: dict[str, list[tuple]] = {}
        picked = members(
            ladders, floor, mix,
            allow=lambda model, tier=tier: allow(tier, model),
            free_models=free_models,
            caps=(caps or {}).get(role),
            slack=slack,
            ceiling=ceiling,
            admit=_admits(name, tier, evidence, rejected, unavailable),
            report=receipt,
            effort_support=effort_support,
            mixtures=tier_mixtures,
            risk=tier_risk, risk_cap=risk_cap, quota=quota,
            effort_cap=effort_cap(name, tier),
        )
        relaxation = None
        if len(picked) < policy.current().tier_min_members:
            scale = (
                dimensional_resolution(ladders, floor) if isinstance(floor, dict)
                else {"intel": assign_resolution(ladders)}
            )
            relaxation = relax_members(
                ladders, floor, mix,
                allow=lambda model, tier=tier: allow(tier, model),
                caps=(caps or {}).get(role), slack=slack, ceiling=ceiling,
                admit=_admits(name, tier, evidence, None, unavailable),
                unavailable=unavailable, effort_support=effort_support,
                want=policy.current().tier_min_members, capacity=capacity, scale=scale,
                fixed=picked, limit=_relaxable(
                    _cut_floor_below(floors, role, floor), slack,
                ),
                hard=quality_floors, free_models=free_models,
                risk=tier_risk, risk_cap=risk_cap, quota=quota,
                mixtures=tier_mixtures,
                effort_cap=effort_cap(name, tier),
            )
            if len(relaxation["members"]) > len(picked):
                picked = _order_like_members(relaxation["members"], ladders, mix, free_models, quota)
                selected = dict(picked)
                for index, strict in enumerate(receipt):
                    model = strict["model"]
                    if model in selected and not strict["admitted"]:
                        receipt[index] = {
                            "model": model, "effort": selected[model], "admitted": True,
                            "relaxed": [r["constraint"] for r in relaxation["relaxations"]],
                            "strict": strict,
                        }
            if relaxations is not None and (
                relaxation["relaxations"]
                or relaxation["unrelaxable"]
                or relaxation["status"] == "unresolved"
            ):
                relaxations.append({
                    "program": "tier_membership", "router": name, "tier": tier,
                    "role": role, "status": relaxation["status"],
                    "want": relaxation["want"],
                    "members": [model for model, _ in picked],
                    "relaxed": relaxation["relaxations"],
                    "unrelaxable": relaxation["unrelaxable"],
                })
        if constraints is not None:
            evidence_receipt = {
                "router": name,
                "tier": tier,
                "role": role,
                "feasible": bool(picked),
                "floor": (
                    dict(floor) if isinstance(floor, dict) else floor
                ),
                "slack": (
                    dict(slack) if isinstance(slack, dict) else slack
                ),
                "kept": [model for model, _ in picked],
                "members": receipt,
                "effort_mixtures": tier_mixtures,
            }
            if relaxation is not None and relaxation["relaxations"]:
                evidence_receipt["relaxed"] = relaxation["relaxations"]
            if anchor_contract:
                # The anchor's vector set the floor, but the anchor itself is
                # not a member of this tier: keep the per-candidate evidence
                # in the same receipt instead of dropping it silently.
                evidence_receipt["anchor_contract"] = {
                    "model": anchor,
                    "reasons": anchor_contract,
                }
            constraints.append(evidence_receipt)
            # These members may have cleared the tool row on the model card,
            # not on a deployment round-trip. The distinction stays in the
            # plan; the final pass in ``routers`` covers placed tiers too.
            _record_advertised(constraints, name, tier, picked, evidence)
        if picked:
            cap = effort_cap(name, tier)
            if cap is not None:
                # A model measured only above the band cleared the floor
                # at that rung; publishing it above the band would answer
                # a low-band request at high effort. It serves at the
                # band when the provider accepts that effort, and the
                # receipt records the cap.
                capped = []
                for model, effort in picked:
                    supported = (effort_support or {}).get(model)
                    if (
                        effort in EFFORT_ORDER and cap in EFFORT_ORDER
                        and EFFORT_ORDER.index(effort) > EFFORT_ORDER.index(cap)
                        and (supported is None or cap in supported)
                    ):
                        capped.append((model, cap))
                        if constraints is not None:
                            for item in constraints:
                                if item.get("router") == name and item.get("tier") == tier:
                                    item.setdefault("effort_capped", []).append(
                                        {"model": model, "measured": effort,
                                         "published": cap})
                    else:
                        capped.append((model, effort))
                picked = capped
            out[tier] = picked
            continue
        if gaps is not None:
            reported = (
                {key: round(value, 2) for key, value in floor.items()}
                if isinstance(floor, dict) else round(floor, 2)
            )
            gap = {
                "router": name,
                "tier": tier,
                "role": role,
                "floor": reported,
                "candidates": len(ladders),
                "kept": [],
                "reason": "no measured model reaches every dimension of the floor",
            }
            if rejected:
                gap["reason"] = "no candidate satisfies output/tool contract and floor"
                gap["contract_rejected"] = list(rejected)
            if anchor_contract:
                gap["anchor_contract"] = {
                    "model": anchor,
                    "reasons": anchor_contract,
                }
            gaps.append(gap)
    # ``--micro`` is an explicit operator choice, separate from automatic
    # exploration. It remains limited to the light tier and is never added to
    # complex or reasoning tiers by the unmeasured-candidate report.
    light = T_SIMPLE if T_SIMPLE in out else "SIMPLE"
    if micro and light in out:
        # The provider-risk cap applies to a micro insertion exactly as it does
        # to the program's own members; the security router is exempt.
        # The micro seed names the light band, not a solved rung: a
        # group that does not accept low (gpt-5.6-luna accepts
        # none/medium/high/xhigh) serves at the highest accepted rung
        # at or below the band, or is not seeded. Seeding it at low
        # verbatim made the writer refuse auto and auto-classify with
        # unsupported_solved_effort on 2026-12-30, so no tier update
        # published for either router.
        chosen = []
        for model in micro:
            if (
                model in dict(out[light])
                or risk_capped(model, tier_risk, risk_cap)
                or quota_banned(model, quota)
            ):
                continue
            effort = _supported_band(model, "low", effort_support)
            if effort is None and (effort_support or {}).get(model) is not None:
                continue
            chosen.append((model, effort))
        out[light] = chosen + out[light]
    return out



# A partial fill has no certified floor to scalarise against, so its
# performance guard is relative: a candidate must measure at least half the
# tier role anchor index at the tier effort band. Below that, cheapness is
# a collapse, not an allocation; above it, the cheapest admissible pair
# wins and an expensive role model cannot enter merely by holding a role.
PARTIAL_FILL_INDEX_FLOOR = 0.5


def _cheapest_partial_fill(candidates, assigned, role, cap, admit,
                           unavailable, effort_support):
    """Cheapest admissible measured pair for a partial fill, or ``[]``.

    Costs already carry quota scarcity, so the pair minimises quota
    consumption per run among candidates measuring at least
    ``PARTIAL_FILL_INDEX_FLOOR`` of the reference index: the tier role
    model index at the band, or the weakest measured role model index
    when the role model itself is unmeasured (the free budget anchor of
    2026-12-30). The effort is the tier band, or the highest measured
    rung at or below it.
    """
    band = cap or "medium"
    if band not in EFFORT_ORDER:
        band = "medium"

    def rung(model):
        rungs = (candidates or {}).get(model) or {}
        for effort in reversed(EFFORT_ORDER[:EFFORT_ORDER.index(band) + 1]):
            if effort in rungs:
                cost, index = rungs[effort]
                if cost is not None and index is not None:
                    return effort, float(cost), float(index)
        return None

    reference = None
    role_value = (assigned or {}).get(role)
    if role_value:
        found = rung(role_value[0])
        if found is not None:
            reference = found[2]
    if reference is None:
        measured_roles = [
            rung(value[0])[2]
            for value in (assigned or {}).values()
            if value and rung(value[0]) is not None
        ]
        reference = min(measured_roles) if measured_roles else None
    guard = (
        PARTIAL_FILL_INDEX_FLOOR * reference if reference is not None else None
    )
    pool = []
    for model in candidates or {}:
        if model in unavailable:
            continue
        if admit is not None and admit(model):
            continue
        found = rung(model)
        if found is None:
            continue
        effort, cost, index = found
        if guard is not None and index < guard:
            continue
        effort = _supported_band(model, effort, effort_support)
        if effort is None:
            continue
        pool.append((cost, -index, model, effort))
    pool.sort()
    return [(model, effort) for _cost, _neg, model, effort in pool[:2]]


def _vision_fill(router, tier, existing, evidence, effort_support,
                 candidates=None, quota=None, aliases=()):
    """Declared-vision members that give a vision tier a fallback (#276).

    An image request cannot fall through to a text tier, so a vision tier
    with fewer than two distinct groups is a single point of failure: when
    the one group's deployments cool down, modality routing answers 429
    instead of handing to another vision model. The fill therefore admits
    every group whose live deployments declare image input (the tier
    contract verdict, which already requires an unblocked deployment),
    cheapest measured run cost first, whether or not this tick's chat
    probe reached it -- a probe timeout is exactly the cooldown state the
    fallback exists for, and the contract evidence is the admission row.
    """
    contract = enforced_contract(router, tier)
    if not contract or not contract.get("vision") or not evidence:
        return list(existing)
    have = {model for model, _ in existing}
    pool = []
    for model in evidence:
        # Internal advisor groups (__advisor_*) are operator-pinned, not
        # tier members; the first live fill picked them alphabetically at
        # unmeasured cost while their quota was exhausted (#276). Routers
        # declare vision too once supports_vision is published, and a fill
        # that picked auto itself was rejected by the gateway with HTTP 400
        # and rolled the whole write back; an operator-named router is
        # still a router, identified by its auto_router/ route in the
        # evidence inventory. Aliases repeat another group's deployment
        # and are not distinct fallbacks. A quota-banned group likewise
        # cannot answer the fallback.
        if model in have or model.startswith("__") or model in ROUTERS:
            continue
        if model in set(aliases or ()):
            continue
        deployments = (evidence.get(model) or {}).get("deployments") or []
        if any(item.get("router") for item in deployments):
            continue
        if quota_banned(model, quota):
            continue
        if contracts.verdict(contract, evidence.get(model)):
            continue
        effort = _supported_band(
            model, effort_cap(router, tier) or "medium", effort_support
        )
        if effort is None:
            continue
        cost = float("inf")
        rungs = (candidates or {}).get(model) or {}
        for rung_effort in reversed(
            EFFORT_ORDER[:EFFORT_ORDER.index(effort) + 1]
        ) if effort in EFFORT_ORDER else ():
            entry = rungs.get(rung_effort)
            if entry and entry[0] is not None:
                cost = float(entry[0])
                break
        pool.append((cost == float("inf"), cost, model, effort))
    pool.sort()
    entries = list(existing)
    for _unmeasured, _cost, model, effort in pool:
        if len(entries) >= 2:
            break
        entries.append((model, effort))
    return entries


def fill_missing_tiers(router_map: dict, assigned: dict, *, unavailable=(),
                       evidence=None, gaps=None, withheld=(),
                       effort_support=None, candidates=None, quota=None, aliases=()) -> dict:
    """Publish a partial plan for tiers the measurements could not fill.

    A tier whose construct floor cannot be certified this tick used to be
    withheld, and when every tier was withheld the previous live map stayed
    in place without a report saying so. On 2026-12-28 that previous map was
    one weak model on every tier. The partial plan instead fills a missing
    text tier from the role assignment the program did solve: the tier takes
    its role model at the rung the program chose, with the next role as its
    fallback, provided both are available and satisfy the tier contract.
    Every filled tier is reported in ``gaps`` as a partial fill, so the
    published map never claims a construct floor it did not measure.

    ``candidates`` is the measured aggregate roster as
    ``{model: {effort: (scarcity-adjusted run cost, index)}}``. When it is
    supplied, a missing tier (the frontier excepted: it is the maximum
    performance tier by definition) is filled with the cheapest admissible
    pair that clears ``PARTIAL_FILL_INDEX_FLOOR`` of the role anchor index
    at the tier band, instead of the role pair. On 2026-12-30 scarcity hit
    its cap, the budget role went to a free model with no measured ladder,
    every construct tier was withheld, and the role-pair fill published
    astra pairs on six of seven auto tiers while quota burned at about
    90 points an hour: the fill, not the membership program, was the
    allocation. A fill that cannot name two admissible candidates falls
    back to the role pair below. Media
    tiers are not filled from chat roles. A tier with no admissible role
    model stays missing. A tier in ``withheld`` stays missing too: a scale
    did fill it and the redundancy rule withheld it as a single point of
    failure, so resurrecting it with a weaker role fallback would publish
    a measured claim the measurements did not make.
    """
    unavailable = set(unavailable or ())
    withheld = set(withheld or ())
    role_order = ("budget", "runner_up", "primary", "premium")
    filled_map = {}
    for router, tier_map in (router_map or {}).items():
        tier_map = dict(tier_map or {})
        plan = dict(TIER_FLOORS.get(router, {}))
        if router == "auto":
            plan[FRONTIER] = "premium"
        for tier, role in plan.items():
            if (router, tier) in withheld:
                continue
            existing = list(tier_map.get(tier) or [])
            contract = enforced_contract(router, tier)
            if contract and contract.get("vision") and len(existing) < 2:
                # A vision tier is modality-bound (#276): one group is a
                # single point of failure and no group at all rejects the
                # image request, so pad it from declared-vision evidence
                # before the generic fill, which would judge it by the
                # chat probe that just timed out.
                entries = _vision_fill(
                    router, tier, existing, evidence, effort_support,
                    candidates, quota=quota, aliases=aliases,
                )
                if len(entries) > len(existing):
                    tier_map[tier] = entries
                    if gaps is not None:
                        gaps.append({
                            "router": router,
                            "tier": tier,
                            "role": role,
                            "kept": [model for model, _ in entries],
                            "relaxed": "vision_fallback_fill",
                            "reason": (
                                "the vision tier held fewer than two "
                                "declared-vision groups; it is filled from "
                                "live image-input evidence so a cooling "
                                "group hands the image request to another "
                                "vision model instead of answering 429"
                            ),
                        })
                    continue
            if tier in tier_map and tier_map[tier]:
                continue
            if is_media(router, tier):
                continue
            admit = _admits(router, tier, evidence, None, unavailable)
            if candidates and tier != FRONTIER:
                entries = _cheapest_partial_fill(
                    candidates, assigned, role, effort_cap(router, tier),
                    admit, unavailable, effort_support,
                )
                if len(entries) >= 2:
                    tier_map[tier] = entries
                    if gaps is not None:
                        gaps.append({
                            "router": router,
                            "tier": tier,
                            "role": role,
                            "kept": [model for model, _ in entries],
                            "relaxed": "partial_tier_fill",
                            "reason": (
                                "the construct floor could not be certified "
                                "this tick; the tier is filled with the "
                                "cheapest admissible measured pair above "
                                "half the role anchor index and reported as "
                                "a partial plan"
                            ),
                        })
                    continue
            start = role_order.index(role) if role in role_order else 0
            # The tier role first, then stronger roles as fallbacks. A weaker
            # role is used only when no stronger role was filled, which is
            # the partial case this function exists for.
            order = list(role_order[start:]) + list(reversed(role_order[:start]))
            entries = []
            for candidate_role in order:
                value = (assigned or {}).get(candidate_role)
                if not value:
                    continue
                model = value[0]
                if model in unavailable or model in dict(entries):
                    continue
                if admit is not None and admit(model):
                    continue
                rung = value[3] if len(value) > 3 else None
                effort = rung.get("effort") if isinstance(rung, dict) else None
                cap = effort_cap(router, tier)
                if cap is not None and (
                    effort is None
                    or EFFORT_ORDER.index(effort) > EFFORT_ORDER.index(cap)
                    if effort in EFFORT_ORDER and cap in EFFORT_ORDER else False
                ):
                    # A partial fill answers at the tier's effort band, not
                    # at the role program's peak rung: filling a low band
                    # with max effort is the over-reasoning the band exists
                    # to prevent.
                    effort = cap
                effort = _supported_band(model, effort or "medium", effort_support)
                if effort is None:
                    continue
                entries.append((model, effort))
                if len(entries) >= 2:
                    break
            if len(entries) < 2:
                # A tier is a fallback list. One member is the single point
                # of failure the redundancy rule withholds, partial or not.
                continue
            tier_map[tier] = entries
            if gaps is not None:
                gaps.append({
                    "router": router,
                    "tier": tier,
                    "role": role,
                    "kept": [model for model, _ in entries],
                    "relaxed": "partial_tier_fill",
                    "reason": (
                        "the construct floor could not be certified this "
                        "tick; the tier is filled from the solved role "
                        "assignment and reported as a partial plan"
                    ),
                })
        filled_map[router] = tier_map
    return filled_map


def auto_tiers(
    primary: str,
    premium: str,
    budget: str,
    runner_up: str,
    micro=(),
    ladders=None,
    band: float | None = None,
    specialized=None,
    free_models=(),
    gaps=None,
    evidence=None,
    merged=None,
    unavailable=(),
    effort_support=None,
    capacity=None,
    relaxations=None,
    floors=None,
    quality_floors=None,
    provider_risk=None,
    risk_cap: float = 0.0,
    quota=None,
):
    """Build compact custom auto-tier seeds from role models, light models and media groups."""
    micro = list(micro)[:2] + [""] * (2 - len(list(micro)[:2]))
    specialized = specialized or {}
    return _compact({
        T_SIMPLE: [
            (budget, "medium"), (micro[0], "low"), (micro[1], "low"), (primary, "low")],
        T_CHAT: [(budget, "high"), (primary, "medium"), (premium, "medium")],
        T_CODE_LOW: [(primary, "low"), (premium, "low"), (runner_up, "low")],
        T_CODE: [(primary, "medium"), (runner_up, "medium"), (premium, "medium")],
        T_OPS: [(primary, "high"), (premium, "high"), (runner_up, "high")],
        FRONTIER_LOW: [(premium, "low"), (primary, "low"), (runner_up, "low")],
        FRONTIER: _frontier(
            premium, primary, runner_up, ladders, band, free_models, gaps, "auto",
            evidence, None, merged, unavailable, effort_support,
            capacity, relaxations, floors, quality_floors,
            provider_risk, risk_cap, quota,
        ),
        T_VISION: [(primary, "medium"), (premium, "medium")],
        # Media generators answer no chat probe and declare no input window, so
        # they are listed by modality and carry no effort setting.
        T_IMAGE: [(name, None) for name in specialized.get("image", ())],
        T_VIDEO: [(name, None) for name in specialized.get("video", ())],
    }, effort_support)


def classify_tiers(primary: str, premium: str, budget: str, runner_up: str, micro=(), effort_support=None):
    """Build the four shipped classifier-tier seeds from role and light-model assignments."""
    micro = list(micro)[:2] + [""] * (2 - len(list(micro)[:2]))
    return _compact({
        "SIMPLE": [(budget, "medium"), (micro[0], "low"), (micro[1], "low"), (primary, "low")],
        "MEDIUM": [(budget, "high"), (micro[0], "medium"), (micro[1], "medium"), (primary, "medium")],
        "COMPLEX": [(primary, "low"), (runner_up, "low"), (premium, "low")],
        "REASONING": [(primary, "medium"), (runner_up, "medium"), (premium, "medium")],
    }, effort_support)


def security_tiers(primary: str, premium: str, budget: str, runner_up: str, micro=(), effort_support=None):
    """Security work: no tier may be so cheap that it cannot read code.

    A scan that misses a hardcoded secret is worse than no scan, so even the light
    tier keeps a code-literate budget model, and exploit reproduction starts at
    the primary solver instead of a micro model.
    """
    micro = list(micro)[:1]
    return _compact({
        "SIMPLE": [(budget, "medium"), (micro[0] if micro else "", "low"), (primary, "low")],
        "MEDIUM": [(primary, "medium"), (runner_up, "medium"), (budget, "high")],
        "COMPLEX": [(primary, "high"), (premium, "high"), (runner_up, "high")],
        "REASONING": [(premium, "xhigh"), (primary, "high"), (runner_up, "high")],
    }, effort_support)


def strix_tiers(primary: str, premium: str, budget: str, runner_up: str, micro=(), effort_support=None):
    """Legacy ``auto-strix`` seed: the security template under its old name."""
    return security_tiers(primary, premium, budget, runner_up, micro, effort_support)


def advisor_tiers(primary: str, premium: str, budget: str, runner_up: str, micro=(), effort_support=None):
    """Monitoring: cheapest model that answers, escalation only when a case is hard.

    Drift checks and regression triage arrive in volume, so the light tiers stay on
    the budget model; root-cause and guardrail judgement need the primary and
    premium solvers.
    """
    micro = list(micro)[:2] + [""] * (2 - len(list(micro)[:2]))
    return _compact({
        "SIMPLE": [(budget, "medium"), (micro[0], "low"), (micro[1], "low")],
        "MEDIUM": [(budget, "high"), (primary, "medium"), (runner_up, "low")],
        "COMPLEX": [(primary, "medium"), (runner_up, "medium"), (premium, "medium")],
        "REASONING": [(primary, "high"), (premium, "high")],
    }, effort_support)


def serves_text(router: str, tier: str) -> bool:
    """Whether the tier's contract *explicitly* promises a text answer.

    The contract table (docs/capability-contracts.md), not a list of tier names,
    says what a tier outputs. A tier with no contract entry promises nothing, so
    it is not a text tier: eligibility is a stated coefficient, never a default.
    """
    contract = tier_contract(router, tier)
    return contract is not None and contract.get("output") == contracts.TEXT


def is_media(router: str, tier: str) -> bool:
    """Whether the tier's contract promises a non-text output (image, video)."""
    contract = tier_contract(router, tier)
    return contract is not None and contract.get("output") != contracts.TEXT


def member_name(entry) -> str | None:
    """The group name of a tier member, however the map spells the entry."""
    if isinstance(entry, str):
        return entry or None
    if isinstance(entry, (list, tuple)) and entry:
        return entry[0] or None
    if isinstance(entry, dict):
        return entry.get("model_name") or entry.get("model")
    return None


def text_tiers(tier_map: dict, router: str = "auto", unavailable=()) -> dict:
    """Text-contract tiers that have members, in their published order.

    An empty tier is withheld, not published, so it cannot hold a slot.
    Members that are unavailable this tick (blocked or in cooldown) are dropped
    first: a tier whose only member cannot answer is empty, not a catch-all.
    """
    skip = set(unavailable or ())
    out = {}
    for tier, entries in (tier_map or {}).items():
        if not serves_text(router, tier):
            continue
        kept = [entry for entry in (entries or []) if member_name(entry) not in skip]
        if kept:
            out[tier] = kept
    return out


def publishable(router: str, tier_map: dict, unavailable=()) -> bool:
    """Feasibility of the router's text slot (ADR 0002: infeasible -> no new assignment).

    Every managed router is a chat router. ``auto`` also carries image and video
    tiers, but the catch-all slot ``y[t]`` still has to be a text-contract tier
    with members. A focus router (auto-classify, auto-security, auto-advisor)
    whose every text tier is empty or cooled down would otherwise publish
    ``tiers: {}``. With no live text tier the program has no solution for that
    slot, and the router keeps its last validated text tiers rather than
    publishing an unroutable map.
    """
    return bool(text_tiers(tier_map, router, unavailable))


def fallback_slot(router: str, tier_map: dict, declared: str | None,
                  unavailable=()) -> str | None:
    """The catch-all slot ``y[t]``: ``sum_t y[t] = 1`` over text-contract tiers only.

    A request the classifier cannot place can be any chat request, so a tier
    that is not an explicit text contract, or has no member, is fixed at
    ``y[t] = 0`` -- the same compile-to-zero rule the output contract uses for a
    member (docs/capability-contracts.md, "How the coefficient is applied").
    The declared fallback's own contract may demand tools (the inherited T_CHAT
    slot is ``tools=True`` via ``enforced_contract``), so before a tier is
    selected -- declared or as its replacement -- its contract must carry that
    tool row. T_SIMPLE, which has no tool requirement, is therefore never a
    fallback target for a tool-bearing slot. Among the eligible tiers the
    declared one is kept when it qualifies; otherwise the first published tier
    that meets the tool contract, which is an equivalent feasible choice, not a
    ranking. No eligible tier means the slot is infeasible and ``None`` is
    returned: never a media or uncontracted tier.
    """
    eligible = text_tiers(tier_map, router, unavailable)
    required_tools = declared is not None and (
        enforced_contract(router, declared) or {}
    ).get("tools") == contracts.TOOLS_REQUIRED

    def qualifies(tier: str) -> bool:
        contract = enforced_contract(router, tier) or {}
        return not required_tools or contract.get("tools") == contracts.TOOLS_REQUIRED

    if declared is not None and declared in eligible and qualifies(declared):
        return declared
    for tier in eligible:
        if qualifies(tier):
            return tier
    return None


def contract(tier_map: dict, definitions: dict, examples: dict,
             fallback: str, router: str = "auto", unavailable=()) -> dict:
    """Classifier contract that must travel with the tier map.

    LiteLLM rejects a tier map that does not cover every defined tier, so the
    definitions, examples, prompt and fallback are derived from the *published*
    tiers and written in the same patch. The fallback is the catch-all slot
    (:func:`fallback_slot`): a text-contract tier, or none.

    The ``failed`` parameter of :func:`classifier_prompt` is intentionally
    not passed here: ``failed`` is per-request state (which tier a request
    already failed on), while this contract is built once per router. This
    change implements no runtime enforcement of the failed-combination
    exclusion: the failure signal enters the pool through the LP's escalation
    pricing (:func:`assign.escalation_targets`), and the prompt's escalation
    clause is an instruction to the decision layer, not an enforced
    mechanism. The ``failed``-aware prompt branches remain for callers that
    build per-request prompts with a known failed tier.
    """
    published = [tier for tier in tier_map if tier in definitions]
    fallback_tier = fallback_slot(
        router, {tier: tier_map[tier] for tier in published}, fallback,
        unavailable=unavailable,
    )
    return {
        "tier_definitions": [
            {"name": tier, "description": definitions[tier]} for tier in published
        ],
        "classification_examples": "\n".join(
            examples[tier] for tier in published if tier in examples
        ),
        "classification_prompt": classifier_prompt(published, fallback_tier),
        "fallback_tier": fallback_tier,
    }


def contract_errors(config: dict) -> list[str]:
    """Every way a router config's classifier contract disagrees with its tiers.

    ``tiers``, ``tier_model_configs``, ``tier_definitions``, ``fallback_tier``,
    the examples and the prompt must describe the same published tiers. An
    empty list means consistent; anything else must stop the apply.
    """
    tiers = config.get("tiers") or {}
    published = set(tiers)
    errors: list[str] = []
    definitions = config.get("tier_definitions")
    if definitions is not None:
        defined = [str(item.get("name")) for item in definitions if isinstance(item, dict)]
        missing = sorted(published - set(defined))
        extra = sorted(set(defined) - published)
        if missing:
            errors.append(f"tiers_without_definition:{'|'.join(missing)}")
        if extra:
            errors.append(f"definitions_without_tier:{'|'.join(extra)}")
    configs = config.get("tier_model_configs")
    if configs is not None:
        for tier in sorted(set(configs) - published):
            errors.append(f"model_configs_without_tier:{tier}")
        for tier in sorted(set(configs) & published):
            configured = [
                member_name(entry) for entry in configs.get(tier) or []
            ]
            if configured != [member_name(entry) for entry in tiers.get(tier) or []]:
                errors.append(f"model_configs_disagree:{tier}")
    fallback = config.get("fallback_tier")
    if fallback is not None and fallback not in published:
        errors.append(f"fallback_tier_unpublished:{fallback}")
    for key in ("classification_prompt", "classification_examples"):
        text = config.get(key)
        if not isinstance(text, str):
            continue
        named = sorted(tier for tier in TASK_TIERS if tier in text and tier not in published)
        if named:
            errors.append(f"{key}_names_unpublished:{'|'.join(named)}")
    return errors


def policies(maps: dict, unavailable=(), declared: dict | None = None) -> dict:
    """Per-router settings written in the same patch as the tiers.

    A router gets the custom tier contract when its map uses the task taxonomy,
    whatever label the operator chose for that router. Routers using a shipped
    severity template keep that template and receive only the routing policy.
    Router names are labels, not built-in gateway behaviour. ``declared`` maps a
    router to the catch-all tier its caller chose; it is kept while eligible.
    """
    task_tiers = set(AUTO_DEFINITIONS)
    out = {}
    for name, tier_map in maps.items():
        if task_tiers & set(tier_map or {}):
            out[name] = contract(
                tier_map, AUTO_DEFINITIONS, AUTO_EXAMPLES,
                (declared or {}).get(name) or T_CHAT,
                unavailable=unavailable,
            )
        else:
            out[name] = {}
    for settings in out.values():
        settings.update(POLICY)
    return out


def _tier_cap_lookup(plan: dict, here: dict):
    """Bind one router's tier->role plan and role caps, not the loop variable."""
    return lambda tier: here.get(plan.get(tier))


def routers(
    primary: str,
    premium: str,
    budget: str,
    runner_up: str,
    micro=(),
    ladders=None,
    band: float | None = None,
    per_tier: int | None = None,
    windows=None,
    specialized=None,
    free_models=(),
    floors=None,
    task_ladders=None,
    task_floors=None,
    task_caps=None,
    caps=None,
    prices=None,
    measured=None,
    scored_via=None,
    gaps=None,
    mix=None,
    evidence=None,
    excluded=None,
    anchors=None,
    constraints=None,
    merged=None,
    exploration=(),
    unavailable=(),
    quality_floors=None,
    effort_support=None,
    retired_models=(),
    replacements=None,
    previous_tiers=None,
    capacity=None,
    relaxations=None,
    provider_risk=None,
    risk_cap: float = 0.0,
    quota=None,
):
    """Map router name -> tier spec.

    ``ladders`` maps a model to its measured ladder so the top tier is placed for
    equal score and every tier is filled with same-score fallbacks; ``windows``
    keeps that padding from shrinking a tier's declared window, and
    ``specialized`` supplies the image/video generators that only their own tiers
    may route to. A tier nothing measured supports is withheld, never templated.

    ``provider_risk`` maps a model to its provider-risk score: 0 means a weak
    provider (thin abuse monitoring or a hard usage cap such as a 5-hour
    quota), 1 means strong. It enters the membership and placement programs as
    a directional constraint rather than a pre-filter: on the general routers
    (``auto``, ``auto-classify``, ``auto-advisor``) a model at or below
    ``risk_cap`` takes the row ``x[m] <= 0``, so a pool-wide outage like Kimi's
    5-hour quota exhaustion cannot take every tier down with it; the security
    router keeps its own membership program, which weighs the weak provider in
    its objective instead of excluding it, so the model is still reachable --
    just only where its risk is the price a role deliberately pays.
    """
    media = {name for names in (specialized or {}).values() for name in names}

    def allow(tier, name):
        # A text chain must never fall back to an image generator, and a media
        # tier must never fall back to a chat model.
        """Keep media generators in media tiers and out of text-tier fallback chains."""
        return name in media if tier in MEDIA_TIERS else name not in media

    task_ladders = task_ladders or {}
    task_floors = task_floors or {}
    task_caps = task_caps or {}

    def score_map(name) -> dict:
        # The task scale is the measurement when the caller supplied one. The
        # aggregate index is a single published dimension, not a composite of
        # task scores; a dimension a model did not report is missing, never
        # averaged in as a zero.
        """Use an explicit tier task ladder when supplied, otherwise the aggregate model ladders."""
        return (task_ladders.get(name) or {}) if name in task_ladders else (ladders or {})

    maps = {
        # The top tier is placed on the same task vector as the rest of the
        # router: its entries are fallbacks for the hardest requests, so they
        # must be interchangeable on the constructs that define it, not merely
        # on the published aggregate.
        "auto": auto_tiers(
            primary, premium, budget, runner_up, micro, score_map("auto"), band,
            specialized, free_models, gaps, evidence, merged, unavailable, effort_support,
            capacity, relaxations, (task_floors or {}).get("auto", floors),
            quality_floors, provider_risk, risk_cap, quota,
        ),
        "auto-classify": classify_tiers(primary, premium, budget, runner_up, micro, effort_support),
        "auto-security": security_tiers(primary, premium, budget, runner_up, micro, effort_support),
        "auto-strix": strix_tiers(primary, premium, budget, runner_up, micro, effort_support),
        "auto-strix-attack": strix_tiers(primary, premium, budget, runner_up, micro, effort_support),
        "auto-strix-defense": strix_tiers(primary, premium, budget, runner_up, micro, effort_support),
        "auto-advisor": advisor_tiers(primary, premium, budget, runner_up, micro, effort_support),
    }
    # Compile the operation contract before any price program runs: a tier whose
    # members serve another operation than the router's callers use is fixed at
    # ``x <= 0`` for every member, so it never reaches ``derived_tiers`` /
    # ``grow`` and never enters the published definitions or the classifier's
    # label set. The media family is still solved and reported in ``specialized``.
    maps = {
        name: _reachable_tiers(name, tier_map, excluded)
        for name, tier_map in maps.items()
    }
    if ladders:
        maps = {
            name: grow(
                tier_map, score_map(name), per_tier, band, windows, mix, allow,
                # The classification group keeps its order: a free model is a
                # cost win for routed work, but the classifier needs stable,
                # predictable labels, not the cheapest model that answers.
                () if name == "auto-classify" else free_models,
                admit=_grow_admit(name, evidence, excluded, unavailable),
                caps=_tier_cap_lookup(TIER_FLOORS.get(name, {}), task_caps.get(name, caps) or {}),
                router=name,
                constraints=constraints,
                unavailable=unavailable,
                effort_support=effort_support,
                # The security router weighs weak providers instead of banning
                # them; every other router compiles the row x[m] <= 0.
                risk=None if name in SECURITY_ROUTERS else provider_risk,
                risk_cap=risk_cap, quota=quota,
                tier_dimensions={
                    tier: _canonical(dims, merged)
                    for tier, dims in TIER_DIMENSIONS.get(name, {}).items()
                },
                quality_floors=quality_floors,
                effort_caps=TIER_EFFORT_CAPS.get(name),
            )
            for name, tier_map in maps.items()
        }
    if retired_models or replacements:
        retained_maps = {}
        previous = previous_tiers or {}
        # A replacement key is a retired entry to replace even when the
        # caller did not also list it in retired_models (the expired
        # report and the retired-now set are read separately): restoring
        # only retired_models left such an entry out of the current map,
        # so its successor was never attempted and no gap was reported.
        retired_set = set(retired_models or ()) | set(replacements or {})
        for router_name, tier_map in maps.items():
            for tier, entries in _reachable_tiers(
                router_name, previous.get(router_name) or {}, excluded
            ).items():
                retired_entries = [entry for entry in entries if entry[0] in retired_set]
                if retired_entries:
                    current = tier_map.setdefault(tier, [])
                    current[:] = [entry for entry in current if entry[0] not in retired_set]
                    current.extend(retired_entries)
            router_floors = {}
            linked_floors = task_floors.get(router_name) or {}
            for tier, role in (TIER_FLOORS.get(router_name) or {}).items():
                axes = _canonical(TIER_DIMENSIONS.get(router_name, {}).get(tier), merged)
                anchor = (anchors or {}).get(router_name, {}).get(role)
                if not isinstance(anchor, dict):
                    anchor = linked_floors.get(role)
                if isinstance(anchor, dict) and axes and set(axes) <= set(anchor):
                    router_floors[tier] = {axis: anchor[axis] for axis in axes}
                elif tier in linked_floors and isinstance(linked_floors[tier], dict):
                    router_floors[tier] = {axis: linked_floors[tier][axis]
                                           for axis in axes if axis in linked_floors[tier]}
                elif role in (floors or {}) and (not axes or not linked_floors):
                    router_floors[tier] = (floors or {})[role]
            planned, receipts = replace_retired_in_tiers(
                tier_map, replacements or {}, retired=retired_set,
                floors={router_name: router_floors}, ladders=score_map(router_name),
                unavailable=unavailable, effort_support=effort_support,
                router=router_name, evidence=evidence, contracts_by_tier=TIER_CONTRACTS,
                quality_floors=quality_floors, mix=mix, free_models=free_models,
                prices=prices, measured=measured, scored_via=scored_via,
                specialized=specialized, constraints=constraints, merged=merged,
            )
            retained_maps[router_name] = planned
            if gaps is not None:
                gaps.extend({"router": router_name, "tier": receipt.get("tier"),
                             "retired": receipt.get("retired"), "successor": receipt.get("successor"),
                             "reasons": receipt.get("reasons", []),
                             "reason": "retirement_replacement"}
                            for receipt in receipts if receipt.get("action") not in ("replaced", "already_member"))
        maps = retained_maps
    if ladders and (floors or task_floors):
        maps = {
            name: derived_tiers(
                name, tier_map, score_map(name), task_floors.get(name, floors) or {},
                mix, allow, micro,
                () if _template_key(name, tier_map) == "auto-classify" else free_models,
                caps=task_caps.get(name, caps),
                gaps=gaps,
                evidence=evidence,
                anchors=(anchors or {}).get(name),
                unavailable=unavailable,
                constraints=constraints,
                merged=merged,
                quality_floors=quality_floors,
                effort_support=effort_support,
                capacity=capacity,
                relaxations=relaxations,
                provider_risk=provider_risk,
                risk_cap=risk_cap, quota=quota,
            )
            for name, tier_map in maps.items()
        }
    if ladders:
        # The classification group keeps its deliberate order: it needs
        # predictable labels, and its own model is pinned by configuration.
        maps = {
            name: _cheap_first(
                tier_map, mix, score_map(name),
                () if _template_key(name, tier_map) == "auto-classify" else free_models,
                prices, measured, scored_via, quota,
            )
            if _template_key(name, tier_map) != "auto-classify" else tier_map
            for name, tier_map in maps.items()
        }
    if exploration:
        maps = {
            name: add_exploration(
                name, tier_map, exploration, constraints,
            )
            for name, tier_map in maps.items()
        }
    if evidence is not None:
        # Compile-time safety net for the paths above that publish a template
        # instead of a solved membership (the media lists and a router with no
        # ladder yet). A deployment that cannot satisfy the tier's output or
        # tool contract is removed here too, and an emptied tier is withheld
        # rather than published with a fallback that would violate it.
        maps = {
            name: _enforce_contracts(
                name, tier_map, evidence, excluded, unavailable
            )
            for name, tier_map in maps.items()
        }
        # The final map is the one written, so it is also the one whose
        # advertised evidence must be recorded -- including ``FRONTIER`` and
        # the template paths that never enter ``derived_tiers``.
        for name, tier_map in maps.items():
            for tier, entries in tier_map.items():
                _record_advertised(constraints, name, tier, entries, evidence)
    return maps


def _reachable_tiers(router: str, tier_map: dict, excluded=None) -> dict:
    """Withhold every tier whose operation the router's callers cannot use."""
    kept: dict = {}
    for tier, entries in tier_map.items():
        if reachable(router, tier):
            kept[tier] = entries
            continue
        if excluded is not None:
            contract = tier_contract(router, tier) or {}
            wanted = ROUTER_OPERATION.get(router, contracts.CHAT)
            for model, _ in entries:
                excluded.append({
                    "router": router,
                    "tier": tier,
                    "model": model,
                    "contract": contract.get("version"),
                    "reasons": [
                        "operation {} is not {}".format(contract.get("operation"), wanted)
                    ],
                })
    return kept


def _enforce_contracts(router: str, tier_map: dict, evidence, excluded=None,
                       unavailable=()) -> dict:
    """Compile contract and availability rows across every published tier."""
    unavailable = set(unavailable or ())
    kept: dict = {}
    for tier, entries in tier_map.items():
        contract = enforced_contract(router, tier)
        if contract is None and not unavailable:
            kept[tier] = entries
            continue
        survivors = []
        for model, effort in entries:
            reasons = []
            if model in unavailable:
                reasons.append("availability_zero")
            if contract is not None:
                reasons.extend(contracts.verdict(contract, evidence.get(model)) or [])
            if reasons:
                if excluded is not None:
                    excluded.append({
                        "router": router,
                        "tier": tier,
                        "model": model,
                        **({"contract": contract["version"]} if contract else {}),
                        "reasons": list(reasons or []),
                    })
                continue
            survivors.append((model, effort))
        if survivors:
            kept[tier] = survivors
    return kept



def _run_cost(model, effort, ladders, prices, measured, scored_via, mix):
    """USD for one routed run, from the most authoritative price source.

    One unit, one number: the entry the router reaches first is the one that
    costs least to run, and a dollar of prompt is the same dollar as a dollar
    of completion. The split bill is still reported per role by ``assign``;
    this function only orders a fallback list, which is a price decision.

    The sources are tried in decreasing authority: what the gateway billed, the
    pinned list price, then the model's own benchmark ladder. Missing is
    infinity, so an unpriced model is tried after every priced one. Scoring may
    borrow a base model's ladder; pricing may not, because the bill would
    describe a different deployment.
    """
    if model in measured:
        return measured[model] * (mix["in"] + mix["out"])
    if model in prices:
        pin, pout = prices[model]
        return (pin * mix["in"] + pout * mix["out"]) * 1000
    if model in scored_via:
        return float("inf")
    variants = ladders.get(model) or {}
    rung = variants.get(effort) if effort else None
    if rung is None and variants:
        rung = variants.get(top_effort(variants))
    if rung is None:
        return float("inf")
    from .assign import run_cost

    return run_cost({**rung, "effort": effort or "medium"}, mix)


def _cheap_first(tier_map: dict, mix, ladders: dict, free_models=(),
                 prices=None, measured=None, scored_via=None, quota=None) -> dict:
    """Order each tier's fallbacks cheapest-first.

    A tier is a fallback list, so its order is a price decision: LiteLLM tries
    the entries in order, and a cheap model placed behind an expensive one is
    only reached after the expensive call already succeeded and was billed.
    Membership and effort are untouched -- the LP has already proved every entry
    is score-equal -- so this only stops a fallback list from spending more than
    the tier's floor requires. Free groups lead, as everywhere else.

    The price is the one the gateway actually charged for a probe, when the
    probe's ``usage`` reported one: a benchmark table and a pinned list price
    describe the model, while ``usage.cost`` is what this deployment bills.
    A model whose price nothing states goes last.

    Ties are left alone. The sort is stable, so two models at the same measured
    price stay in the order the LP placed them: paying the same for both means
    the order between them is a routing preference, not a price decision.
    """
    prices = prices or {}
    measured = measured or {}
    scored_via = scored_via or ()
    from .assign import token_mix
    mix = mix if mix is not None else token_mix()
    ordered = {}
    for tier, entries in tier_map.items():
        # Media tiers are generators, and FRONTIER is the one tier a request only
        # reaches after being classified as the hardest; its placement order is
        # already the LP's choice of premium/primary/runner-up, so cost must not
        # reorder it into a cheaper model that merely measured a high rung.
        if tier in MEDIA_TIERS or tier == FRONTIER:
            ordered[tier] = entries
            continue
        def rank(item, mix=mix):
            """Order already-admitted tier entries by proven-free priority and measured run cost."""
            model, effort = item
            cost = _run_cost(
                model, effort, ladders, prices, measured, scored_via, mix
            )
            scarcity = quota_multiplier(model, quota) or float("inf")
            return (0 if model in free_models and scarcity == 1.0 else 1,
                    cost * scarcity)

        ordered[tier] = sorted(entries, key=rank)
    return ordered


def clamp_effort(effort: str | None, allowed) -> str | None:
    """The closest effort a model actually accepts.

    Tiers assign a fixed effort per role, but not every model exposes the same
    ladder: a model may only accept low/high/max. Sending medium or xhigh to it
    is a 400 at request time, so an unsupported rung is moved to the nearest
    declared one, preferring the higher rung on a tie.
    An empty declaration set means this deployment accepts no effort parameter
    at all, so no solved rung is safe for it.
    """
    if not effort:
        return None
    if allowed is None:
        return effort
    if not allowed:
        return None
    if effort in allowed:
        return effort
    if effort not in EFFORT_ORDER:
        # An effort outside the known ladder cannot be proven supported by
        # this deployment, so it is not published at all.
        return None
    position = EFFORT_ORDER.index(effort)
    known = [name for name in allowed if name in EFFORT_ORDER]
    if not known:
        return None
    return min(
        known,
        key=lambda name: (abs(EFFORT_ORDER.index(name) - position), -EFFORT_ORDER.index(name)),
    )


def build(
    tier_map: dict,
    supports: dict | None = None,
    *,
    native_reasoning_models=None,
) -> tuple[dict, dict]:
    """``(tiers, tier_model_configs)`` exactly as LiteLLM stores them.

    ``supports`` maps a model to the efforts it declares; an entry with no
    declaration keeps the tier's effort unchanged. ``native_reasoning_models``
    names groups backed by native Anthropic deployments where LiteLLM already
    translates ``reasoning_effort`` and must not receive it in
    ``allowed_openai_params`` (which leaks the raw field and returns HTTP 400
    ``Extra inputs are not permitted``). A provider-routing suffix
    (``-openrouter``/``-nim``) is never published: a tier is written under the
    canonical group name, so ``lfm-3-1.7b-openrouter`` reaches LiteLLM only as
    ``lfm-3-1.7b`` (ADR 0008).
    """
    supports = supports or {}
    native = {str(name) for name in (native_reasoning_models or ()) if name}
    tiers = {}
    configs = {}
    for name, entries in tier_map.items():
        published_names: list[str] = []
        published_configs: list[dict] = []
        seen: set[str] = set()
        for model, effort in entries:
            public = strip_routing_suffix(model)
            if not public or public in seen:
                # A routing suffix is never published: the tier is written
                # under the canonical group name, so ``nim-openrouter``
                # reaches LiteLLM as ``nim`` (ADR 0008). De-duplicate by
                # the canonical name so one deployment is not listed twice
                # under two registered spellings.
                continue
            if model in supports:
                allowed = supports[model]
            else:
                allowed = supports.get(public)
            published_effort = clamp_effort(effort, allowed)
            if effort and allowed is not None and published_effort is None:
                continue
            seen.add(public)
            published_names.append(public)
            if published_effort:
                entry_params: dict = {"reasoning_effort": published_effort}
                if model not in native and public not in native:
                    # LiteLLM validates request params against its static
                    # model map; a non-Anthropic model missing from that map
                    # would refuse the effort this tier solved for it.
                    entry_params["allowed_openai_params"] = ["reasoning_effort"]
            else:
                entry_params = {}
            published_configs.append({
                "model_name": public,
                "litellm_params": entry_params,
            })
        tiers[name] = published_names
        configs[name] = published_configs
    return tiers, configs
