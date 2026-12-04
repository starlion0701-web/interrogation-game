"""AI 용의자 심문실 백엔드 Pydantic 데이터 모델 정의 모듈."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    """현장 증거 또는 심문 중 확보한 단서."""

    id: str = Field(..., description="증거 식별자 (예: EV-1, CLUE-1)")
    title: str = Field(..., description="증거/단서 제목")
    detail: str = Field(..., description="구체적 내용")
    source: str = Field(default="현장 감식", description="확보 출처")
    is_unlocked_during_play: bool = Field(default=False)


class SuspectProfile(BaseModel):
    """사건 내부 용의자 전체 프로필 (서버 내부 전용 진실 정보 포함)."""

    id: str
    name: str
    role: str
    age: int
    personality: str
    public_bio: str
    alibi_claim: str
    is_culprit: bool = False
    true_story: str
    secret: str
    weak_points: List[str] = Field(default_factory=list)


class SuspectPublicState(BaseModel):
    """클라이언트에 노출되는 용의자 상태 (범인 여부 및 내부 진실 제외)."""

    id: str
    name: str
    role: str
    age: int
    public_bio: str
    alibi_claim: str
    heart_rate: int = 72
    stress: int = 15
    interrogated_count: int = 0


class ChatTurn(BaseModel):
    """특정 용의자와의 단일 심문 대화 기록."""

    role: Literal["detective", "suspect", "analyst"]
    content: str
    presented_evidence_id: Optional[str] = None
    heart_rate: Optional[int] = None
    stress: Optional[int] = None
    contradiction_found: bool = False


class ContradictionRecord(BaseModel):
    """심문 과정에서 포착된 진술 모순 기록."""

    suspect_id: str
    suspect_name: str
    summary: str
    turn_number: int


class CaseDefinition(BaseModel):
    """완전한 사건 시나리오 정의."""

    id: str
    title: str
    subtitle: str
    location: str
    incident_time: str
    synopsis: str
    difficulty: Literal["보통", "어려움", "랜덤"] = "보통"
    max_turns: int = 12
    evidences: List[EvidenceItem]
    suspects: List[SuspectProfile]
    truth_summary: str
    key_contradiction: str


class CaseSummary(BaseModel):
    """사건 선택 목록용 공개 요약 정보."""

    id: str
    title: str
    subtitle: str
    location: str
    incident_time: str
    difficulty: str
    max_turns: int


class StartSessionRequest(BaseModel):
    """새 수사 세션 시작 요청."""

    case_id: str = Field(
        default="gallery_heist",
        description="기본 사건 ID (gallery_heist | lab_poison) 또는 random",
    )
    custom_theme: Optional[str] = Field(
        default=None,
        description="case_id가 random일 때 원하는 사건 배경/테마 (선택)",
    )


class InterrogateRequest(BaseModel):
    """특정 용의자 심문 요청."""

    suspect_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1, max_length=600)
    evidence_id: Optional[str] = Field(default=None, description="제시할 증거 ID (선택)")


class EvidenceSearchRequest(BaseModel):
    """Chroma DB 진술/증거 의미 검색 요청."""

    query: str = Field(..., min_length=1, max_length=300)
    k: int = Field(default=4, ge=1, le=10)


class AccuseRequest(BaseModel):
    """최종 범인 지목 및 기소 요청."""

    suspect_id: str = Field(..., min_length=1)
    reasoning: str = Field(..., min_length=1, max_length=1000)
    evidence_ids: List[str] = Field(default_factory=list)


class SessionPublicSnapshot(BaseModel):
    """프론트엔드 렌더링용 현재 수사 세션 스냅샷."""

    session_id: str
    case_id: str
    title: str
    subtitle: str
    location: str
    incident_time: str
    synopsis: str
    status: Literal["active", "solved", "failed"]
    turns_used: int
    max_turns: int
    suspects: List[SuspectPublicState]
    evidences: List[EvidenceItem]
    contradictions: List[ContradictionRecord]
    transcripts: Dict[str, List[ChatTurn]]
    verdict: Optional[Dict[str, Any]] = None


if __name__ == "__main__":
    sample = EvidenceItem(id="EV-1", title="테스트 증거", detail="단독 실행 검증")
    print(sample.model_dump())
