# ADR 0021 — Automate EOL model replacement

- Status: accepted
- Date: 2026-12-26

## Context

EOL(EOL, End-of-Life) 모델이 라우팅 풀이 제거되지 않고 계속 등록·풀·폴백 후보에 남아 있으면, 가용하지 않은 모델로 트래픽이 전달되어 실패가 누적된다. 은퇴 공지는 날짜(`retires_at`)와 대체 모델(`replacement`)을 함께 들고 있으나, 이 정보가 풀이 구성되는 시점의 프로그램 제약으로 연결되지 않는다.

기존 코드는 은퇴 모델을 풀이에서 제외하는 경로가 부분적으로만 존재했다:

1. `retirements.retired_now()`가 만료 모델 이름을 반환하고, `cli.run()`이 `retired_models`를 discovery 후보에서 제외하는 경로는 있다. 그러나 이는 발견 단계에서만 작동하며, 이미 tiers에 등록된 은퇴 모델의 라우팅 할당까지 교체하지는 않는다.
2. `retirements.sync()`는 `--retirements` 플래그로 수동 실행 시 만료 배포를 삭제하고 별칭으로 리다이렉트한다. 하지만 이는 주기적 새로고침 흐름과 분리되어 있어, 은퇴된 모델이 tiers에 계속 남아 실효된 라우팅을 내보낼 수 있다.
3. `blocked_reason` 필드가 없어, 404/400/503 공급자-계정 구조적 실패를 감지해 배포 행에 사유를 채우고 등록·풀·폴백에서 배제하는 경로가 없다.
4. 후계자 교체 시 `TIER_FLOORS`/`TIER_DIMENSIONS`를 통해 후계자가 floor를 clearing하는지 확인하는 로직이 없다.

## Decision

1. **400(모델 블록 조건 제외)/404/503 구조적 실패 시 `blocked_reason` 채움.**
   - `quarantine.py`에 `BLOCKED_REASON_FIELD = "blocked_reason"`과 `MODEL_BLOCK_400_MARKERS`를 추가한다.
   - `structure_error()`는 계정에서 모델이 철회됐다는 명시적 응답(`no longer available for your account`)을 구조적 실패로 본다. 인증 오류(`auth_unavailable`, `no auth available`)만으로는 차단하지 않는다.
   - LiteLLM 자체 모델 블록 400(`model is blocked` 등)은 `_is_model_block_400()`로 제외해, `blocked_reason`을 채우지 않고 기존 동작을 유지한다(SOUL #2 예외).
   - `verify_deployments()`는 구조적 실패 시 `blocked_reason`을 `model_info`에 쓰고, 회복 시 필드를 제거한다.

2. **제거-등록 모델이 pool 등록·풀·폴백 후보에서 배제됨.**
   - `removed_models`(제거 원장)를 `unavailable` 집합에 추가해, LP 역할 할당과 tiers 계산에서 배제한다.
   - `retired_models`는 이미 `unavailable`에 포함되어 있었으며, 두 집합이 합쳐진다.

3. **EOL 모델의 기존 라우팅 할당을 floor-clearing 후계자로 교체함.**
   - `retirements.retirement_replacements()`가 은퇴 공지의 `replacement` 또는 `suggested_replacement`로부터 `은퇴 모델 → 후계자` 맵을 구성한다.
   - `cli.run()`의 tiers 완성 이후, 은퇴 모델이 포함된 각 tier 입력을 후계자로 교체한다. 후계자가 해당 역할의 floor 인덱스를 clearing하는지(`candidates`의 `index` 측정값 >= floor) 확인한다.
   - 별칭(alias)과 롤백/readback 안전성은 기존 `retirements.redirect_plan`/`apply_redirects`와 `apply.apply`의 멀티 replica readback 재시도를 보존한다.

4. **테스트와 ADR, 커밋·푸시·PR.**
   - 변경 파일 각각에 회귀 테스트와 속성 테스트 추가 (`tests/test_structure_quarantine.py`, `tests/test_retirements.py`, `tests/test_tiers.py`).
   - `docs/adr/0021.md`에 ADR 작성.
   - docstring 커버리지 100% 유지 (모든 신규 함수에 docstring).

## Consequences

- 은퇴 모델의 라우팅 할당이 증거-자격 후계자로 교체되어, 품질 바닥을 떨어뜨리지 않으면서 EOL 모델로의 트래픽을 멈춘다.
- `blocked_reason`이 채워진 배포는 등록·풀·폴백 후보에서 배제되므로, 구조적 실패 모델이 풀에 스며드는 것을 방지한다.
- 후계자가 floor를 clearing하지 못하면 교체를 건너뛰고 gap을 보고하므로, 품질 하락을 묵인하는 교체는 발생하지 않는다.
- `--watch` 지문에서 은퇴 모델 상태가 반영되므로, 은퇴 공지 발생 시 다음 tick에서 재계획이 trigger된다.

## Alternatives Considered

- **은퇴 모델을 tiers에서 무조건 삭제만 하고 교체하지 않음:** 품질 하락과 폴백 비어를 초래하므로 채택하지 않음.
- **후계자를 floor 확인 없이 교체함:** 저품질 모델이 프리미엄 티어로 승격될 수 있어 채택하지 않음.
- **수동 `--retirements` 경로에만 의존함:** 주기적 새로고침이 은퇴를 감지하지 못해 EOL 모델이 무기한 잔류할 수 있어 채택하지 않음.
