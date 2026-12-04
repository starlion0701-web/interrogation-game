"""AI 용의자 심문실 LangGraph 멀티 에이전트 엔진 모듈.

그래프 파이프라인:
    START -> retrieve_context -> suspect_agent -> contradiction_analyst -> update_notebook -> END
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any, Dict, List, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from cases import get_case_definition
from models import (
    CaseDefinition,
    ChatTurn,
    ContradictionRecord,
    EvidenceItem,
    SessionPublicSnapshot,
    SuspectProfile,
    SuspectPublicState,
)
from vector_store import SessionEvidenceStore

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_LLM_MODEL = os.getenv("GOOGLE_LLM_MODEL", "gemini-3.5-flash-lite")


def _extract_text(content: Any) -> str:
    """LangChain AIMessage.content(str 또는 content block list)에서 순수 텍스트만 추출합니다."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return str(content).strip()


def _get_llm(temperature: float = 0.4) -> ChatGoogleGenerativeAI:
    """Google Gemini 채팅 모델 인스턴스를 반환합니다."""
    google_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not google_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY(또는 GEMINI_API_KEY)가 설정되지 않았습니다. "
            "server/.env 파일 또는 환경 변수에 API 키를 설정해 주세요."
        )
    if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
    return ChatGoogleGenerativeAI(model=DEFAULT_LLM_MODEL, temperature=temperature)


class InterrogationGraphState(TypedDict, total=False):
    """단일 심문 턴 처리를 위한 LangGraph 상태."""

    session_id: str
    suspect_id: str
    question: str
    evidence_id: Optional[str]
    presented_evidence_text: str
    retrieved_context: str
    suspect_reply: str
    heart_rate: int
    stress: int
    stress_delta: int
    contradiction_found: bool
    contradiction_summary: str
    new_clue_unlocked: bool
    new_clue_title: str
    new_clue_detail: str
    detective_observation: str


class InterrogationAnalysis(BaseModel):
    """심문 분석관(거짓말 탐지기 + 모순 분석기) 에이전트의 구조화 출력."""

    heart_rate_bpm: int = Field(..., ge=60, le=155, description="용의자의 실시간 심박수 (BPM)")
    stress_delta: int = Field(..., ge=-15, le=35, description="이번 질문으로 변화한 스트레스 증감치")
    contradiction_found: bool = Field(
        default=False,
        description="용의자의 답변이 증거 또는 다른 용의자 증언과 명백히 모순되거나 결정적 거짓말이 드러났는지 여부",
    )
    contradiction_summary: str = Field(
        default="",
        description="모순이 발견된 경우 수사 수첩에 기록할 1~2줄 요약",
    )
    new_clue_unlocked: bool = Field(
        default=False,
        description="용의자가 새로운 목격 사실·숨긴 단서를 털어놓아 수사 수첩에 추가할 가치가 있는지 여부",
    )
    new_clue_title: str = Field(default="", description="새로 확보한 단서 제목")
    new_clue_detail: str = Field(default="", description="새로 확보한 단서 상세 내용")
    detective_observation: str = Field(
        ...,
        description="수사관 시점의 현장 관찰 메모 1문장 (표정, 말투 변화, 심박수 반응 등)",
    )


class AccusationEvaluation(BaseModel):
    """최종 범인 지목 시 추리력 평가 스키마."""

    reasoning_score: int = Field(..., ge=0, le=100, description="플레이어 추리 논리 점수 (0~100)")
    rank: str = Field(..., description="탐정 등급: S | A | B | C | F")
    feedback: str = Field(..., description="플레이어의 추리에 대한 구체적 총평 (2~4문장)")


class InterrogationSession:
    """단일 수사 게임 세션의 런타임 상태 컨테이너."""

    def __init__(self, session_id: str, case: CaseDefinition) -> None:
        self.session_id = session_id
        self.case = case
        self.status: str = "active"
        self.turns_used: int = 0
        self.evidences: List[EvidenceItem] = [e.model_copy() for e in case.evidences]
        self.contradictions: List[ContradictionRecord] = []
        self.verdict: Optional[Dict[str, Any]] = None

        self.suspect_profiles: Dict[str, SuspectProfile] = {
            s.id: s.model_copy() for s in case.suspects
        }
        self.suspect_states: Dict[str, SuspectPublicState] = {
            s.id: SuspectPublicState(
                id=s.id,
                name=s.name,
                role=s.role,
                age=s.age,
                public_bio=s.public_bio,
                alibi_claim=s.alibi_claim,
                heart_rate=74 if s.is_culprit else 70,
                stress=20 if s.is_culprit else 12,
                interrogated_count=0,
            )
            for s in case.suspects
        }
        self.transcripts: Dict[str, List[ChatTurn]] = {s.id: [] for s in case.suspects}

        self.store = SessionEvidenceStore(session_id=session_id)
        for ev in self.evidences:
            self.store.add_record(
                text=f"[{ev.id}] {ev.title}: {ev.detail}",
                metadata={"type": "evidence", "id": ev.id, "source": ev.source},
            )
        for s in case.suspects:
            self.store.add_record(
                text=f"[초기 알리바이 - {s.name}({s.role})]: {s.alibi_claim}",
                metadata={"type": "alibi", "suspect_id": s.id, "suspect_name": s.name},
            )

    def get_evidence(self, evidence_id: Optional[str]) -> Optional[EvidenceItem]:
        if not evidence_id:
            return None
        for ev in self.evidences:
            if ev.id == evidence_id:
                return ev
        return None

    def to_public_snapshot(self) -> SessionPublicSnapshot:
        """클라이언트에 안전하게 전달할 공개 스냅샷 생성 (범인 정답 비노출)."""
        return SessionPublicSnapshot(
            session_id=self.session_id,
            case_id=self.case.id,
            title=self.case.title,
            subtitle=self.case.subtitle,
            location=self.case.location,
            incident_time=self.case.incident_time,
            synopsis=self.case.synopsis,
            status=self.status,  # type: ignore[arg-type]
            turns_used=self.turns_used,
            max_turns=self.case.max_turns,
            suspects=list(self.suspect_states.values()),
            evidences=self.evidences,
            contradictions=self.contradictions,
            transcripts=self.transcripts,
            verdict=self.verdict,
        )


class GameSessionManager:
    """여러 수사 세션과 컴파일된 LangGraph 심문 엔진을 관리하는 매니저."""

    def __init__(self) -> None:
        self._sessions: Dict[str, InterrogationSession] = {}
        self.graph = self._build_interrogation_graph()

    def create_session(
        self,
        case_id: str = "gallery_heist",
        custom_theme: Optional[str] = None,
    ) -> InterrogationSession:
        case = get_case_definition(case_id=case_id, custom_theme=custom_theme)
        session_id = f"inv-{uuid.uuid4().hex[:10]}"
        session = InterrogationSession(session_id=session_id, case=case)
        self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> InterrogationSession:
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"세션을 찾을 수 없습니다: {session_id}")
        return session

    def _build_interrogation_graph(self):
        """LangGraph 4단계 심문 파이프라인을 구성하고 컴파일합니다."""
        manager = self

        def retrieve_context(state: InterrogationGraphState) -> Dict[str, Any]:
            session = manager.get_session(state["session_id"])
            evidence = session.get_evidence(state.get("evidence_id"))
            presented_text = (
                f"[{evidence.id}] {evidence.title}: {evidence.detail}"
                if evidence
                else ""
            )
            search_query = f"{state['question']} {presented_text}".strip()
            hits = session.store.search(search_query, k=4)
            context_lines = [
                f"- ({item['metadata'].get('source') or item['metadata'].get('suspect_name') or '기록'}) {item['content']}"
                for item in hits
            ]
            return {
                "presented_evidence_text": presented_text,
                "retrieved_context": "\n".join(context_lines) if context_lines else "(관련 기록 없음)",
            }

        def suspect_agent(state: InterrogationGraphState) -> Dict[str, Any]:
            session = manager.get_session(state["session_id"])
            suspect_id = state["suspect_id"]
            profile = session.suspect_profiles[suspect_id]
            pub = session.suspect_states[suspect_id]
            history = session.transcripts[suspect_id][-8:]

            history_text = "\n".join(
                f"{'형사' if t.role == 'detective' else profile.name}: {t.content}"
                for t in history
                if t.role in ("detective", "suspect")
            ) or "(첫 심문)"

            role_directive = (
                "당신은 이 사건의 진짜 범인입니다. 절대 쉽게 자백하지 말고 거짓 알리바이를 끝까지 방어하세요. "
                "다만 핵심 증거(카드키/손수건/라텍스 장갑/사원증 등)나 다른 용의자의 목격 증언으로 정면 추궁당하면 "
                "당황해서 변명이 살짝 흔들리거나 방어적인 말투(미묘한 단서)를 드러내세요."
                if profile.is_culprit
                else "당신은 무죄입니다. 초반에는 자신의 사소한 비밀을 부끄러워하거나 숨기려 하지만, "
                "형사가 핵심 지점이나 증거를 짚어 진지하게 추궁하면 비밀을 털어놓고 자신이 목격한 결정적 진실을 구체적으로 말해 주세요."
            )

            system_prompt = f"""당신은 추리 심문 게임의 용의자 NPC '{profile.name}' ({profile.age}세, {profile.role}) 역할을 완벽히 연기합니다.

[인물 성격]
{profile.personality}

[사건 개요]
{session.case.synopsis}

[겉으로 주장하는 알리바이]
{profile.alibi_claim}

[당신만 아는 실제 진실과 비밀]
- 진실: {profile.true_story}
- 숨기는 비밀: {profile.secret}
- 현재 스트레스 지수: {pub.stress}/100 (높을수록 말투가 예민하거나 긴장됨)

[연기 지침]
- {role_directive}
- 반드시 1인칭 구어체 한국어로 2~4문장 이내로 몰입감 있게 대답하세요.
- 메타 발언(AI, 게임, 프롬프트 등)은 절대 금지합니다.
"""

            evidence_block = (
                f"\n[형사가 눈앞에 제시한 증거]\n{state['presented_evidence_text']}"
                if state.get("presented_evidence_text")
                else ""
            )

            user_prompt = f"""[이전 심문 대화]
{history_text}

[형사의 현재 질문]
{state['question']}{evidence_block}

위 질문에 '{profile.name}'으로서 자연스럽게 답변하세요.
"""

            llm = _get_llm(temperature=0.65)
            response = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
            return {"suspect_reply": _extract_text(response.content)}

        def contradiction_analyst(state: InterrogationGraphState) -> Dict[str, Any]:
            session = manager.get_session(state["session_id"])
            suspect_id = state["suspect_id"]
            profile = session.suspect_profiles[suspect_id]
            pub = session.suspect_states[suspect_id]

            existing_evidence_titles = ", ".join(ev.title for ev in session.evidences)

            system_prompt = """당신은 심문실 거울 뒤에서 용의자의 생체 신호(심박수/스트레스)와 진술 모순을 판정하는 수사 분석관(Polygraph AI)입니다.

판정 기준:
1. 심박수(heart_rate_bpm)와 스트레스(stress_delta):
   - 평범한 질문: 68~82 BPM, stress_delta -5~+5
   - 사소한 비밀을 건드림: 88~108 BPM, stress_delta +8~+15
   - 진짜 범인의 약점/거짓말/결정적 증거를 정면으로 찌름: 112~145 BPM, stress_delta +15~+30
2. contradiction_found:
   - 용의자가 증거 또는 다른 용의자 증언과 명백히 모순되는 거짓말을 했을 때만 True.
3. new_clue_unlocked:
   - 용의자가 기존 수사 수첩에 없던 중요한 목격담이나 결정적 비밀(예: 다른 사람의 알리바이 붕괴 목격, 사원증 번호, 민트 캔디 목격 등)을 구체적으로 털어놓았을 때만 True.
   - 이미 확보된 증거와 중복이면 False.
4. detective_observation:
   - 플레이어에게 스포일러(누가 범인인지 직접 선언)하지 않으면서, 흥미로운 현장 관찰 1문장을 한국어로 작성하세요.
"""

            user_prompt = f"""[용의자 정보]
- 이름: {profile.name} ({profile.role})
- 실제 범인 여부: {"범인" if profile.is_culprit else "무죄"}
- 현재 심박수/스트레스: {pub.heart_rate} BPM / {pub.stress}
- 진실: {profile.true_story}
- 약점 키워드: {", ".join(profile.weak_points)}

[이미 수첩에 기록된 증거 목록]
{existing_evidence_titles}

[Chroma DB 관련 기존 기록]
{state.get('retrieved_context', '')}

[이번 심문 내용]
- 형사 질문: {state['question']}
- 제시된 증거: {state.get('presented_evidence_text') or '(없음)'}
- 용의자 답변: {state['suspect_reply']}
"""

            llm = _get_llm(temperature=0.1).with_structured_output(InterrogationAnalysis)
            analysis: InterrogationAnalysis = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
            new_stress = max(0, min(100, pub.stress + analysis.stress_delta))
            return {
                "heart_rate": analysis.heart_rate_bpm,
                "stress": new_stress,
                "stress_delta": analysis.stress_delta,
                "contradiction_found": analysis.contradiction_found,
                "contradiction_summary": analysis.contradiction_summary.strip(),
                "new_clue_unlocked": analysis.new_clue_unlocked,
                "new_clue_title": analysis.new_clue_title.strip(),
                "new_clue_detail": analysis.new_clue_detail.strip(),
                "detective_observation": analysis.detective_observation.strip(),
            }

        def update_notebook(state: InterrogationGraphState) -> Dict[str, Any]:
            session = manager.get_session(state["session_id"])
            suspect_id = state["suspect_id"]
            pub = session.suspect_states[suspect_id]

            session.turns_used += 1
            pub.heart_rate = int(state["heart_rate"])
            pub.stress = int(state["stress"])
            pub.interrogated_count += 1

            session.transcripts[suspect_id].append(
                ChatTurn(
                    role="detective",
                    content=state["question"],
                    presented_evidence_id=state.get("evidence_id"),
                )
            )
            session.transcripts[suspect_id].append(
                ChatTurn(
                    role="suspect",
                    content=state["suspect_reply"],
                    heart_rate=pub.heart_rate,
                    stress=pub.stress,
                    contradiction_found=bool(state.get("contradiction_found", False)),
                )
            )
            if state.get("detective_observation"):
                session.transcripts[suspect_id].append(
                    ChatTurn(
                        role="analyst",
                        content=state["detective_observation"],
                        heart_rate=pub.heart_rate,
                        stress=pub.stress,
                        contradiction_found=bool(state.get("contradiction_found", False)),
                    )
                )

            session.store.add_record(
                text=f"[턴 {session.turns_used} - {pub.name} 진술] 질문: {state['question']} / 답변: {state['suspect_reply']}",
                metadata={
                    "type": "testimony",
                    "suspect_id": suspect_id,
                    "suspect_name": pub.name,
                    "turn": session.turns_used,
                },
            )

            if state.get("contradiction_found") and state.get("contradiction_summary"):
                session.contradictions.append(
                    ContradictionRecord(
                        suspect_id=suspect_id,
                        suspect_name=pub.name,
                        summary=state["contradiction_summary"],
                        turn_number=session.turns_used,
                    )
                )

            if (
                state.get("new_clue_unlocked")
                and state.get("new_clue_title")
                and state.get("new_clue_detail")
            ):
                existing_titles = {ev.title for ev in session.evidences}
                if state["new_clue_title"] not in existing_titles:
                    clue_num = sum(1 for e in session.evidences if e.is_unlocked_during_play) + 1
                    new_ev = EvidenceItem(
                        id=f"CLUE-{clue_num}",
                        title=state["new_clue_title"],
                        detail=state["new_clue_detail"],
                        source=f"{pub.name} 심문 확보",
                        is_unlocked_during_play=True,
                    )
                    session.evidences.append(new_ev)
                    session.store.add_record(
                        text=f"[{new_ev.id}] {new_ev.title}: {new_ev.detail}",
                        metadata={"type": "clue", "id": new_ev.id, "source": new_ev.source},
                    )

            return {}

        builder = StateGraph(InterrogationGraphState)
        builder.add_node("retrieve_context", retrieve_context)
        builder.add_node("suspect_agent", suspect_agent)
        builder.add_node("contradiction_analyst", contradiction_analyst)
        builder.add_node("update_notebook", update_notebook)

        builder.add_edge(START, "retrieve_context")
        builder.add_edge("retrieve_context", "suspect_agent")
        builder.add_edge("suspect_agent", "contradiction_analyst")
        builder.add_edge("contradiction_analyst", "update_notebook")
        builder.add_edge("update_notebook", END)

        return builder.compile()

    def interrogate(
        self,
        session_id: str,
        suspect_id: str,
        question: str,
        evidence_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """특정 용의자를 1턴 심문하고 최신 세션 스냅샷과 턴 분석 결과를 반환합니다."""
        session = self.get_session(session_id)
        if session.status != "active":
            raise ValueError("이미 종료된 사건입니다. 새 사건을 시작해 주세요.")
        if suspect_id not in session.suspect_profiles:
            raise ValueError(f"존재하지 않는 용의자 ID입니다: {suspect_id}")
        if session.turns_used >= session.case.max_turns:
            raise ValueError(
                f"최대 심문 횟수({session.case.max_turns}턴)를 모두 사용했습니다. 이제 최종 범인을 지목해 주세요!"
            )

        result = self.graph.invoke(
            {
                "session_id": session_id,
                "suspect_id": suspect_id,
                "question": question.strip(),
                "evidence_id": evidence_id or None,
            }
        )

        return {
            "turn_result": {
                "suspect_id": suspect_id,
                "suspect_reply": result.get("suspect_reply", ""),
                "heart_rate": result.get("heart_rate", 72),
                "stress": result.get("stress", 15),
                "stress_delta": result.get("stress_delta", 0),
                "contradiction_found": bool(result.get("contradiction_found", False)),
                "contradiction_summary": result.get("contradiction_summary", ""),
                "new_clue_unlocked": bool(result.get("new_clue_unlocked", False)),
                "new_clue_title": result.get("new_clue_title", ""),
                "detective_observation": result.get("detective_observation", ""),
            },
            "session": session.to_public_snapshot().model_dump(),
        }

    def search_evidence(self, session_id: str, query: str, k: int = 4) -> List[Dict[str, Any]]:
        """세션의 Chroma DB에서 관련 증거 및 용의자 진술을 의미 검색합니다."""
        session = self.get_session(session_id)
        return session.store.search(query=query, k=k)

    def accuse(
        self,
        session_id: str,
        suspect_id: str,
        reasoning: str,
        evidence_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """최종 범인을 지목하고 사건의 전체 진상과 추리 점수를 공개합니다."""
        session = self.get_session(session_id)
        if suspect_id not in session.suspect_profiles:
            raise ValueError(f"존재하지 않는 용의자 ID입니다: {suspect_id}")

        accused = session.suspect_profiles[suspect_id]
        true_culprit = next(s for s in session.case.suspects if s.is_culprit)
        is_correct = accused.is_culprit

        selected_evidences = [
            f"[{e.id}] {e.title}"
            for e in session.evidences
            if e.id in (evidence_ids or [])
        ]

        try:
            llm = _get_llm(temperature=0.1).with_structured_output(AccusationEvaluation)
            eval_result: AccusationEvaluation = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "당신은 베테랑 수사본부장입니다. 플레이어가 제출한 최종 범인 지목과 추리 근거를 평가하세요. "
                            "범인이 틀렸으면 reasoning_score는 최대 45점 이하, 등급은 F 또는 C를 주세요. "
                            "범인이 맞고 핵심 모순과 증거를 정확히 짚었으면 85~100점(S/A), 단순 찍기면 60~75점(B)을 주세요."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"[정답 범인]: {true_culprit.name}\n"
                            f"[사건 진상]: {session.case.truth_summary}\n"
                            f"[핵심 모순]: {session.case.key_contradiction}\n\n"
                            f"[플레이어 지목]: {accused.name} ({'정답' if is_correct else '오답'})\n"
                            f"[제출 증거]: {', '.join(selected_evidences) or '(미선택)'}\n"
                            f"[플레이어 추리 근거]: {reasoning}\n"
                            f"[사용한 심문 턴]: {session.turns_used}/{session.case.max_turns}\n"
                            f"[포착한 모순 수]: {len(session.contradictions)}건"
                        )
                    ),
                ]
            )
            reasoning_score = eval_result.reasoning_score
            rank = eval_result.rank
            feedback = eval_result.feedback
        except Exception as exc:
            logger.warning("추리 평가 LLM 호출 실패, 규칙 기반 평가 적용: %s", exc)
            reasoning_score = 85 if is_correct else 30
            rank = "A" if is_correct else "F"
            feedback = (
                "정확하게 진짜 범인을 찾아냈습니다! 핵심 모순과 증거를 잘 조합했습니다."
                if is_correct
                else f"아쉽지만 진짜 범인은 {true_culprit.name}였습니다. 아래 사건 전말을 확인해 보세요."
            )

        session.status = "solved" if is_correct else "failed"
        session.verdict = {
            "is_correct": is_correct,
            "accused_suspect_id": accused.id,
            "accused_suspect_name": accused.name,
            "true_culprit_id": true_culprit.id,
            "true_culprit_name": true_culprit.name,
            "reasoning_score": reasoning_score,
            "rank": rank,
            "feedback": feedback,
            "truth_summary": session.case.truth_summary,
            "key_contradiction": session.case.key_contradiction,
            "all_secrets": [
                {
                    "name": s.name,
                    "role": s.role,
                    "is_culprit": s.is_culprit,
                    "secret": s.secret,
                }
                for s in session.case.suspects
            ],
        }

        return {
            "verdict": session.verdict,
            "session": session.to_public_snapshot().model_dump(),
        }


if __name__ == "__main__":
    mgr = GameSessionManager()
    s = mgr.create_session("gallery_heist")
    print("Created session:", s.session_id, s.case.title)
