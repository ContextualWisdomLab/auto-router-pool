# ADR 0039 — 실패 승급(escalation) 설계: 런타임 경로와 풀 갱신 경로

- 상태: 제안 및 부분 구현 (코드·문서·테스트만, 운영 설정 변경 없음)
- 날짜: 2026-12-31 (KST)
- 범위: 라우터 배정(LP) 로직, 티어 세분화, 분류기 지시문, 승급 판정 기준

## 배경

오너 지시(2026-12-31, Slack #C0CQL2MJLV7)는 (1) model × reasoning effort 조합을
다차원 LP로 배정하는 구조를 유지·강화하면서 과업 실패 시 더 고급 조합(model
상위 런지 + 더 높은 effort)으로 승급되는 설계를 추가하고, (2) 티어를 측정된
품질 런지 기준으로 더 잘게 나누고, (3) complexity classifier의 decision model
instructions를 실제 구현 수준으로 쓰고, (4) 승급 판단 기준을 문서와 코드 양쪽에
명시하라고 했다. 외부 배포·운영 설정 변경은 금지한다.

## 결정 1 — 승급은 두 경로를 구분해 설계한다

### 런타임 경로 (router 호출 쪽)

실패한 요청은 이 풀이 게시한 fallback graph 안에서만 승급한다:

1. 1차 실패 → 같은 tier의 fallback list 다음 항목으로 이동 (LiteLLM 기본 동작).
2. tier 고갈 → `apply.ensure_tier_fallbacks`가 게시한 tier handoff로 다음
   tier로 이동. 승급 방향은 품질 오름차순 taxonomy를 따른다:
   `명시 정보 추출·단순 분류·고정 규칙 처리 < 대화·요약·번역·창작 텍스트 <
   코드 작업 낮은 노력 < 코드·데이터·도구 사용 < 복잡한 코딩·시스템 설계·
   기업 지식 업무 < 최고난도 추론 낮은 노력 < 최고난도 추론·심층 연구·복잡한
   장기 작업`. media tier는 승급 대상이 아니다 — 이미지/비디오 요청은 텍스트
   rung으로 갈 수 없다.
3. 배포 설정(reasoning_effort, rpm/tpm, fallbacks)은 승급을 위해 런타임에
   변경하지 않는다. 배포가 게시한 것만 사용한다 — `escalation.runtime_escalation_ladder`
   는 게시된 tier map에서 각 tier의 승급 체인을 읽기 전용으로 파생하고,
   표현 불가능한 승급(`terminal`: 더 강한 게시 tier가 없음, `empty_tier`:
   게시 멤버가 없음, `no_higher_rung`: 다음 tier의 가장 강한 rung이 자기
   tier의 최강 rung보다 세지 않음)을 보고한다.

### 풀 갱신 경로 (cron run)

실패 이력은 다음 solve의 입력으로 들어간다 — post-filter가 아니다:

- `escalation-failures.json` (HOME 디렉터리, `escalation.load_history`)의
  (group@effort) 실패 횟수를 solve 입력으로 컴파일한다 (`escalation.solve_inputs`):
  - QUALITY_MISS 횟수만큼 해당 tier의 품질 floor를 측정된 resolution step 만큼
    올린다 (`assign.resolution`). resolution을 모르면 floor를 올리지 않는다 —
    측정 없는 밴드는 만들지 않는다. 같은 (group, effort)가 여러 tier에서
    기록되면 tier별 횟수가 보존되고(`misses_by_tier`) 각 tier의 floor는 자기
    횟수만큼 오른다.
  - 승급 대상(escalation-worthy) 실패 횟수만큼 기대 비용에 승수를 건가한다
    (reliability rate와 같은 취급). 429·4xx는 비용 승수에 넣지 않는다 —
    cooldown과 수리의 대상이다.
  - 승급 대상 실패가 2회 이상이면 그 조합(group@effort)을 다음 solve의
    unavailable로 넘긴다 — group 전체가 아니라 실패를 기록한 조합만이다.
    성공 증거가 없는 조합은 unmeasured로만 보고하고 명시적 제외 판단은
    caller(measured-rate 경로)에 남긴다.
- 이 파일은 additive evidence다. 손상되거나 없으면 빈 history로 읽는다 —
  구조적으로 깨진 항목 하나는 증거가 없으므로 버려지고, 유효한 형제 항목은
  살아 남는다.

## 결정 2 — 승급 판정 기준 (hit/miss 정의)

### 응답은 hit와 miss로만 나뉜다

- hit: 응답이 완료 조건을 만족하고(비빈 응답), 도구를 요구하는 요청에는 도구
  호출이 있고, 품질 기준(있을 때)을 넘는 응답.
- miss: 아래 유형 중 하나.

| 유형 | 판정 | 승급 대상? | 처리 |
|---|---|---|---|
| `http_4xx` | 4xx 응답 (구조적 요청 오류) | 아니오 | 수리(요청·파라미터 점검) |
| `http_429` | rate limit | 아니오 | LiteLLM cooldown이 처리 |
| `http_5xx` | 5xx·upstream 오류 | 예 | in-place 재시도 후 승급 |
| `timeout` | 예산 내 무응답 | 예 | in-place 재시도 후 승급 |
| `empty_response` | 200이지만 사용 불가 콘텐츠 | 예 | in-place 재시도 후 승급 |
| `quality_miss` | 응답은 있으나 품질 기준 미달 | 예 | judge 판정 후 승급 |

### "이 tier에 hit인지" 판단 규칙

1. failure type이 ESCALATING이어야 한다 (4xx/429 제외).
2. LiteLLM의 in-place 재시도가 소진돼야 한다 (`retry_count >= 2`).
3. cooldown 중인 deployment는 in-place 재시도를 건너뛰고 handoff로 넘어가되,
   cooldown은 품질 판정이 아니므로 승급을 막지 않는다.
4. 상위 tier가 있어야 승급한다. 없으면(terminal tier) 같은 tier에서 실패
   처리한다.
5. 승급은 한 rung씩이다: 더 높은 effort, 또는 다음 tier의 가장 약한 측정
   멤버. 한 번에 두 rung을 뛰지 않는다.
6. 재시도 횟수와 cooldown은 LiteLLM 설정(해당 run의 `tier_model_configs`,
   `router_settings.fallbacks`)의 범위를 벗어나지 않는다. 이 문서는 그 설정을
   바꾸는 것을 요구하지 않는다.

### 품질 miss 판정

품질 miss는 judge(또는 결정론적 검사)가 `accept`하지 않은 경우를 success와
구분하기 위한 판정이다. judge가 없으면 QUALITY_MISS는 기록되지 않고, 그
부재는 unmeasured로 남는다 — 추정으로 채우지 않는다.

## 결정 3 — 티어 세분화는 측정된 런지에서만

- `tiers.subdivide_tiers`는 게시된 tier map과 ladder에서 sub-cell을
  파생한다. 구별되는 측정 rung 값마다 sub-cell 하나이고, sub-cell의 floor는
  다음 측정 anchor(직전 sub-cell의 값)다. anchor가 없으면 자기 값 자체 —
  아래로 내려갈 측정 anchor가 없는 floor를 만들지 않는다.
- 고정 상수 밴드(1/2/6점 등)는 어디에도 없다. `assign.resolution`
  (모델 내 런지 간 최소 간격)은 anchor 하강에만 쓰이고, 실측이 없으면
  floor는 움직이지 않는다.
- LiteLLM은 tier를 최대 8개 게시한다. subdivision은 게시용이 아니라
  `tier_refinement` 리포트로 남는 계획 증거다. 실제 게시 tier 수를 늘리는
  것은 cron run의 LP(`assign.schedule`)가 측정된 level 수에 따라 결정한다.
- 역할 LP(premium/primary/runner_up/budget)는 그대로다. sub-cell은 그
  역할 안에서 실패 cost를 배정하는 근거다: 같은 역할 내에서 승급 체인은
  sub-cell 순서(약한 쪽 → 강한 쪽)를 따른다.

## 결정 4 — 분류기 지시문 전체 재작성

`tiers.classifier_instructions`가 decision model에게 주는 지시문 전체를
만든다. 포함 내용:

1. 작업 정의: "요청을 정확히 하나의 tier로 분류하는 것이 이 작업의 전부".
2. 입력 신호 순서: 산출물의 완료 조건(텍스트/코드/이미지/비디오) → 정답이
   입력에 드러나는지 → 여러 근거의 해석·가설 검증이 필요한지 → 여러
   시스템·문서 관계인지 → 도구 호출 필요성과 절차의 확정 여부 → 문맥 길이와
   "계속"류 후속 요청의 난도. 문맥 길이·항목 수·이미지 첨부 수 자체는
   난도 근거가 아니라 완료 조건의 근거로만 쓴다.
3. 게시된 tier별 정의 (`AUTO_DEFINITIONS`에서, 정의 없는 tier는 이름만 나열
   — 의역하지 않는다).
4. 출력 형식: 게시된 tier 이름 하나만, 이유·점수·조합·새 이름 금지.
5. 경계 사례: 완료 조건이 코드 도구 없이 끝나는 단순 작업은 CODE가 아니다.
   미확정 기술 선택·구조 변경은 OPS로 올린다. 출시 범위 판단은 FRONTIER.
   분류가 겹치는 경우에만 정의의 "낮은 effort"를 가진 tier를 고른다.
6. 확신이 없으면 fallback tier로 분류한다.

`tiers.contract()`는 이 지시문을 `classification_prompt`로 게시한다.

## 남은 일 / 한계

- `escalation-failures.json`을 실제로 채우는 계측 hook은 이 PR에 없다.
  LiteLLM spend log에서 실패 유형을 컴파일하는 단계(`spend_logs`와 유사한
  scanner)가 필요하다. 지금은 파일 형식과 solve_inputs만 고정했다.
  `load_history`·`solve_inputs`·`subdivide_tiers`는 계획용 helper다 — 아직
  cron 갱신 경로에서 호출되지 않고, solve 입력 연결과 run report의
  `tier_refinement` 연결도 남은 작업이다.
- 품질 miss judge의 실행 로그 수집도 별도 작업이다.
- subdivide_tiers는 게시하지 않는다. 게시하려면 tier 수·LiteLLM 계약·
  `contract_errors` 검증이 함께 갱신돼야 한다.
