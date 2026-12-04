"""AI 용의자 심문실 사건 시나리오 정의 및 AI 랜덤 사건 생성 모듈."""

from __future__ import annotations

import os
import uuid
from typing import Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from models import CaseDefinition, CaseSummary, EvidenceItem, SuspectProfile

DEFAULT_LLM_MODEL = os.getenv("GOOGLE_LLM_MODEL", "gemini-2.5-flash")


PRESET_CASES: Dict[str, CaseDefinition] = {
    "gallery_heist": CaseDefinition(
        id="gallery_heist",
        title="한밤의 루나 갤러리 다이아몬드 도난 사건",
        subtitle="정전 3분 사이 사라진 12억 원 블루 문 다이아몬드",
        location="서울 청담동 루나 갤러리 VIP 전시실",
        incident_time="밤 10시 12분 ~ 10시 15분",
        synopsis=(
            "밤 10시 12분, 루나 갤러리의 비상 전력이 갑자기 차단되며 3분간 완전 정전이 발생했다. "
            "불이 다시 켜졌을 때 VIP 전시실 중앙 진열장에 있던 12억 원 상당의 '블루 문 다이아몬드'가 감쪽같이 사라졌다. "
            "외부 침입 흔적은 전혀 없으며, 사건 당시 건물 내부에 남아 있던 인원은 단 3명뿐이다."
        ),
        difficulty="보통",
        max_turns=12,
        evidences=[
            EvidenceItem(
                id="EV-1",
                title="비상 발전기실 출입 로그",
                detail="밤 10시 12분 정각, 비상 발전기실 문이 '관리자 카드키 #04'로 열리고 10초 뒤 전체 정전이 발생했다.",
                source="보안 서버 기록",
            ),
            EvidenceItem(
                id="EV-2",
                title="진열장 감식 보고서 & 민트향 손수건",
                detail="진열장 유리는 깨지지 않았고 내부 잠금장치가 마스터키로 해제되었다. 진열장 바로 옆 바닥에서 고급 민트향 손수건이 떨어져 있었다.",
                source="과학수사 감식반",
            ),
            EvidenceItem(
                id="EV-3",
                title="2층 복도 CCTV 기록",
                detail="10시 11분, 2층 창고 쪽에서 인물이 나와 복도를 지나갔다. 정전 직전 화면이 흔들려 얼굴은 식별 불가.",
                source="CCTV 관제",
            ),
        ],
        suspects=[
            SuspectProfile(
                id="han_seoyeon",
                name="한서연",
                role="수석 큐레이터",
                age=34,
                personality="도도하고 침착하지만 개인 채무 이야기가 나오면 예민하게 반응한다.",
                public_bio="전시 기획 총괄. 갤러리 마스터키 정품을 보관 중이며 최근 개인적으로 금전난을 겪고 있다는 소문이 있다.",
                alibi_claim="10시 10분부터 10시 18분까지 2층 휴게 공간에서 전시 자료를 정리하고 있었습니다.",
                is_culprit=False,
                true_story=(
                    "사실 2층 휴게 공간이 아니라 2층 옥상 연결 테라스에서 사채업자와 급하게 통화하고 있었다. "
                    "갤러리 적자 때문이 아니라 개인 투자 실패 때문이라 부끄러워서 처음엔 숨겼다. "
                    "10시 12분 직전 테라스 유리창 너머로 박진우 보안팀장이 민트 캔디를 입에 털어 넣으며 "
                    "비상 발전기실 쪽으로 급히 걸어가는 모습을 분명히 목격했다."
                ),
                secret="개인 투자 실패로 사채업자와 몰래 통화 중이었으며, 그 와중에 박진우가 10시 12분 직전 발전기실 쪽으로 가는 것을 봤다.",
                weak_points=["10시 10분~18분 정확한 위치", "통화 내역", "복도에서 본 사람", "마스터키 행방"],
            ),
            SuspectProfile(
                id="park_jinwoo",
                name="박진우",
                role="보안팀장",
                age=41,
                personality="겉으로는 노련하고 태연한 척하지만, 카드키·민트 손수건·1층 보안실 부재에 대해 추궁당하면 방어적으로 변하고 말이 빨라진다.",
                public_bio="10년 차 보안팀장. 건물 비상 발전기실 접근 권한(관리자 카드키 #04)을 보유하고 있다.",
                alibi_claim="10시 05분부터 정전이 끝난 10시 20분까지 1층 보안실 모니터 앞 의자에서 단 한 발자국도 움직이지 않았습니다.",
                is_culprit=True,
                true_story=(
                    "거액의 도박 빚 때문에 범행을 저질렀다. 미리 큐레이터의 마스터키를 복제해 두었고, "
                    "10시 11분경 1층 보안실을 비운 뒤 자신의 관리자 카드키 #04로 10시 12분에 발전기실에 들어가 전력을 차단했다. "
                    "그 3분 사이 VIP 전시실 진열장을 열고 다이아몬드를 훔치다 평소 들고 다니던 민트향 손수건을 떨어뜨렸다. "
                    "추궁받으면 '카드키 #04는 9시에 잃어버렸다', '나는 민트 알레르기가 있어서 민트를 절대 못 쓴다'고 거짓말한다."
                ),
                secret="진짜 범인. 카드키 #04 분실 주장과 민트 알레르기 주장은 모두 거짓이며 10시 11분에 1층 보안실을 비웠다.",
                weak_points=["관리자 카드키 #04", "민트향 손수건", "10시 11분 1층 보안실 부재", "한서연/이도윤의 목격 증언"],
            ),
            SuspectProfile(
                id="lee_doyoon",
                name="이도윤",
                role="보안 시스템 개발자",
                age=27,
                personality="조금 소심하고 눈치를 많이 보며, 근무 태만을 들킬까 봐 초반엔 말을 돌리지만 선량하고 진실을 말하면 협조적이다.",
                public_bio="갤러리 CCTV 및 도어록 유지보수 담당 외부 파견 개발자.",
                alibi_claim="10시 10분부터 계속 2층 창고 서버랙 앞에서 CCTV 패치 작업을 하고 있었습니다.",
                is_culprit=False,
                true_story=(
                    "사실 패치 작업은 10시 전에 끝났고, 10시 11분에 박진우 팀장에게 야식 캔커피를 건네주려고 1층 보안실에 내려갔었다. "
                    "그런데 1층 보안실 의자가 완전히 텅 비어 있어서 커피만 책상에 올려두고 다시 2층 창고로 돌아와 몰래 모바일 게임을 했다. "
                    "2층 복도 CCTV(10:11)에 찍힌 사람은 커피를 두고 올라오던 자신이다."
                ),
                secret="근무 중 몰래 게임을 해서 숨겼지만, 10시 11분에 1층 보안실이 텅 비어 있었다는 결정적 목격 사실을 알고 있다.",
                weak_points=["2층 복도 CCTV 10:11", "1층 보안실 방문 여부", "박진우의 알리바이 확인"],
            ),
        ],
        truth_summary=(
            "진짜 범인은 보안팀장 박진우다. 박진우는 10시 05분~20분 내내 1층 보안실에 있었다고 주장했지만, "
            "이도윤이 10시 11분에 1층 보안실을 찾았을 때 자리는 텅 비어 있었고, 한서연은 10시 12분 직전 "
            "박진우가 민트 캔디를 먹으며 발전기실로 향하는 모습을 목격했다. 박진우는 자신의 카드키 #04로 정전을 일으키고 "
            "복제 마스터키로 다이아몬드를 훔치다 민트향 손수건을 현장에 남겼다."
        ),
        key_contradiction="박진우는 10:05~10:20 내내 1층 보안실에 있었고 민트를 싫어한다고 거짓말했으나, 10:11 보안실 부재(이도윤 증언) + 10:12 발전기실 이동 및 민트 목격(한서연 증언) + 카드키 #04·민트 손수건 증거와 정면 모순됨.",
    ),
    "lab_poison": CaseDefinition(
        id="lab_poison",
        title="네오AI 연구소 수석 소장 수면제 테러 사건",
        subtitle="신모델 발표 30분 전, 소장 텀블러에 숨겨진 치밀한 방해 공작",
        location="판교 네오AI 연구소 8층 소장실",
        incident_time="오후 3시 05분 ~ 3시 25분",
        synopsis=(
            "오후 3시 30분 차세대 AI 모델 공개 발표를 앞두고 김태호 소장이 자신의 텀블러 속 아이스 아메리카노를 마신 뒤 "
            "그 자리에서 쓰러졌다(다행히 생명엔 지장 없는 고용량 액체 수면제). "
            "오후 3시~3시 25분 사이 소장실에 출입한 인물은 단 3명뿐이다."
        ),
        difficulty="어려움",
        max_turns=12,
        evidences=[
            EvidenceItem(
                id="EV-1",
                title="텀블러 정밀 감식 결과",
                detail="아이스 아메리카노에서 무색·무취 액체 수면제가 검출되었으며, 텀블러 뚜껑 테두리에서 미세한 라텍스 장갑 가루가 발견되었다.",
                source="독극물 감식반",
            ),
            EvidenceItem(
                id="EV-2",
                title="8층 휴게실 무인 자판기 결제 로그",
                detail="오후 3시 05분, 사원증 끝자리 '77' 사용자가 음료 없이 '얼음컵'만 단독 결제했다.",
                source="사내 결제 시스템",
            ),
            EvidenceItem(
                id="EV-3",
                title="소장실 스마트 도어록 출입 기록",
                detail="3시 10분 신지훈 출입(체류 2분), 3시 18분 최유리 출입(체류 3분), 3시 22분 강민수 출입(체류 1분).",
                source="보안 출입 로그",
            ),
        ],
        suspects=[
            SuspectProfile(
                id="shin_jihun",
                name="신지훈",
                role="선임 연구원",
                age=32,
                personality="자존심이 강하고 직설적이며, 연구 공적 이야기가 나오면 흥분하지만 거짓말은 잘 못한다.",
                public_bio="신모델 핵심 아키텍처 개발자. 소장과 논문 제1저자 문제로 오전에도 크게 다퉜다.",
                alibi_claim="3시 10분에 소장실에 들어가 논문 공동저자 요청 메모만 책상에 두고 2분 만에 나왔습니다. 텀블러는 손도 안 댔어요.",
                is_culprit=False,
                true_story=(
                    "소장과의 갈등 때문에 언성이 높았던 건 사실이지만 해칠 생각은 없었다. "
                    "3시 12분에 소장실에서 나와 복도를 걸을 때, 최유리 팀장이 하얀 라텍스 장갑을 재킷 주머니에 황급히 구겨 넣으며 "
                    "휴게실 쪽에서 걸어오는 모습을 분명히 봤다. 자신의 사원증 끝자리는 '14'다."
                ),
                secret="소장과 논문 저자 문제로 심하게 다퉜지만, 3시 12분 복도에서 최유리가 라텍스 장갑을 숨기는 걸 목격했다.",
                weak_points=["오전 다툼", "3시 10분 소장실 방문", "복도 목격 인물", "사원증 번호"],
            ),
            SuspectProfile(
                id="choi_yuri",
                name="최유리",
                role="데이터 윤리 감사팀장",
                age=38,
                personality="논리적이고 차분하며 포커페이스를 유지하려 하지만, 사원증 번호와 라텍스 장갑·얼음컵 증거를 들이밀면 심박수가 급격히 뛴다.",
                public_bio="사내 AI 안전성 및 저작권 감사 총괄. 이번 모델의 학습 데이터 위법 가능성을 제기했으나 소장에게 묵살당했다.",
                alibi_claim="3시 18분에 최종 감사 의견서만 전달하러 소장실에 잠깐 들렀을 뿐입니다. 휴게실 자판기는 쓰지 않았고 라텍스 장갑은 만진 적도 없습니다.",
                is_culprit=True,
                true_story=(
                    "위법 학습 데이터가 포함된 모델이 발표되면 회사 전체가 위기에 빠질 것이라 생각해 발표를 강제로 중단시키려 했다. "
                    "오후 3시 05분 자신의 사원증(끝자리 77)으로 휴게실 자판기에서 얼음컵을 사서 미리 준비한 액체 수면제를 얼음에 부어두었고, "
                    "지문을 남기지 않으려고 라텍스 장갑을 낀 채 3시 18분 소장실에 들어가 텀블러 얼음을 바꿔치기했다. "
                    "추궁받으면 '내 사원증 끝자리는 77이 아니라 71이다', '장갑을 본 적 없다'고 거짓말한다."
                ),
                secret="진짜 범인. 사원증 끝자리 77의 주인이며 라텍스 장갑을 끼고 수면제 얼음을 소장 텀블러에 넣었다.",
                weak_points=["사원증 끝자리 77", "3시 05분 얼음컵 결제", "라텍스 장갑 가루", "신지훈/강민수의 목격 진술"],
            ),
            SuspectProfile(
                id="kang_minsu",
                name="강민수",
                role="인턴 개발자",
                age=24,
                personality="긴장을 많이 하고 말을 더듬지만 추궁하면 솔직하게 실토하는 성격이다.",
                public_bio="발표 데모 보조 인턴. 소장실에 마지막(3시 22분)으로 출입했다.",
                alibi_claim="3시 22분에 발표용 레이저 포인터를 가지러 들어갔다가 바로 나왔습니다.",
                is_culprit=False,
                true_story=(
                    "사실 레이저 포인터를 챙기면서 너무 궁금해서 책상 위 미공개 신모델 벤치마크 슬라이드를 휴대폰으로 몰래 한 장 찍었다. "
                    "그때 책상 위 텀블러 뚜껑이 완전히 닫히지 않고 살짝 비뚤어져 있었고, 뚜껑 주변에 물방울과 하얀 가루가 묻어 있는 걸 봤다. "
                    "또한 직전 점심때 최유리 팀장이 휴게실 커피 머신에 태그한 사원증 뒷자리가 '77'이었던 걸 기억한다."
                ),
                secret="발표 슬라이드를 몰래 촬영했지만, 3시 22분 당시 이미 텀블러 뚜껑이 비뚤어져 있었고 최유리 사원증 끝자리가 77임을 알고 있다.",
                weak_points=["3시 22분 마지막 출입", "텀블러 상태 목격", "최유리 사원증 번호"],
            ),
        ],
        truth_summary=(
            "진짜 범인은 데이터 윤리 감사팀장 최유리다. 최유리는 모델 발표를 강제로 저지하기 위해 3시 05분 본인 사원증(끝자리 77)으로 "
            "얼음컵을 구매해 액체 수면제를 섞었고, 3시 18분 라텍스 장갑을 낀 채 소장실에 들어가 텀블러 얼음을 교체했다. "
            "신지훈의 라텍스 장갑 목격과 강민수의 사원증 '77'·텀블러 상태 증언이 최유리의 거짓말을 완벽히 무너뜨린다."
        ),
        key_contradiction="최유리는 라텍스 장갑과 얼음컵(사원증 77)을 부인했으나, 신지훈의 장갑 목격 + 강민수의 사원증 77 및 3시 22분 텀블러 이상 상태 증언과 정면 모순됨.",
    ),
}


def list_preset_case_summaries() -> List[CaseSummary]:
    """선택 가능한 기본 사건 요약 목록을 반환합니다."""
    return [
        CaseSummary(
            id=case.id,
            title=case.title,
            subtitle=case.subtitle,
            location=case.location,
            incident_time=case.incident_time,
            difficulty=case.difficulty,
            max_turns=case.max_turns,
        )
        for case in PRESET_CASES.values()
    ]


def generate_random_case(custom_theme: Optional[str] = None) -> CaseDefinition:
    """Gemini 구조화 출력으로 새로운 추리 사건 시나리오를 즉석 생성합니다."""
    google_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not google_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY가 설정되지 않아 AI 랜덤 사건을 생성할 수 없습니다. "
            "기본 사건(gallery_heist 또는 lab_poison)을 선택하거나 API 키를 설정해 주세요."
        )
    if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

    theme_hint = custom_theme.strip() if custom_theme else "현대 한국 배경의 흥미로운 밀실 도난 또는 사보타주 미스터리"

    llm = ChatGoogleGenerativeAI(
        model=DEFAULT_LLM_MODEL,
        temperature=0.8,
    ).with_structured_output(CaseDefinition)

    prompt = f"""한국어로 완벽한 논리적 모순을 갖춘 단편 추리 심문 게임 사건 1건을 설계하세요.

조건:
- 테마: {theme_hint}
- 현장 증거(evidences) 정확히 3개 (id는 EV-1, EV-2, EV-3)
- 용의자(suspects) 정확히 3명 (그중 정확히 1명만 is_culprit=True, 나머지 2명은 is_culprit=False)
- 무죄인 2명에게도 초반엔 숨기고 싶은 사소한 비밀(secret)과, 범인의 거짓 알리바이를 무너뜨릴 수 있는 결정적 목격 정보(true_story)를 각각 1개씩 넣으세요.
- 범인은 명백히 증거 및 다른 용의자 목격담과 충돌하는 구체적 거짓 알리바이(alibi_claim)를 가져야 합니다.
- max_turns는 12, difficulty는 "랜덤"으로 설정하세요.
- 지나치게 잔혹한 묘사 대신 두뇌 추리·도난·기밀 유출·방해 공작 중심으로 작성하세요.
"""

    generated: CaseDefinition = llm.invoke(
        [
            SystemMessage(content="당신은 정교한 추리 게임 시나리오 작가입니다."),
            HumanMessage(content=prompt),
        ]
    )
    generated.id = f"random_{uuid.uuid4().hex[:8]}"
    generated.difficulty = "랜덤"
    generated.max_turns = 12

    # 정확히 1명만 범인이 되도록 안전장치 보장
    culprits = [s for s in generated.suspects if s.is_culprit]
    if len(culprits) != 1 and generated.suspects:
        for idx, suspect in enumerate(generated.suspects):
            suspect.is_culprit = idx == 1

    return generated


def get_case_definition(case_id: str, custom_theme: Optional[str] = None) -> CaseDefinition:
    """case_id에 해당하는 기본 사건 또는 AI 랜덤 사건을 반환합니다."""
    if case_id == "random":
        return generate_random_case(custom_theme=custom_theme)
    if case_id not in PRESET_CASES:
        raise ValueError(f"알 수 없는 사건 ID입니다: {case_id}")
    return PRESET_CASES[case_id].model_copy(deep=True)


if __name__ == "__main__":
    for summary in list_preset_case_summaries():
        print(summary.model_dump())
