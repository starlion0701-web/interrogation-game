"""AI 용의자 심문실 FastAPI 백엔드 서버 (Cloud Run / 로컬 공용).

GAS 웹앱(code.gs -> UrlFetchApp)과 REST API로 통신하며,
LangGraph 멀티 에이전트 심문 엔진과 Chroma DB 진술 색인을 제공합니다.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from cases import list_preset_case_summaries
from game_engine import GameSessionManager
from models import (
    AccuseRequest,
    EvidenceSearchRequest,
    InterrogateRequest,
    StartSessionRequest,
)

load_dotenv()

app = FastAPI(
    title="AI Interrogation Room API",
    description="LangGraph 멀티 에이전트 + Chroma DB 기반 AI 용의자 심문 추리 게임 서버",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://script.google.com",
        "https://script.googleusercontent.com",
        "http://localhost:8000",
        "http://localhost:8080",
        "http://127.0.0.1:8000",
        "http://127.0.0.1:8080",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

game_manager = GameSessionManager()

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
@app.get("/health")
def health_check() -> Dict[str, Any]:
    """GAS 시작 연결 확인, Cloud Run 스모크 테스트 및 수동 연결 제어용 헬스체크 엔드포인트."""
    gemini_configured = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    return {
        "status": "ok",
        "service": "ai-interrogation-room",
        "gemini_configured": gemini_configured,
        "available_cases": len(list_preset_case_summaries()),
    }


@app.get("/cases")
def get_cases() -> Dict[str, Any]:
    """플레이 가능한 기본 사건 목록과 AI 랜덤 생성 모드를 반환합니다."""
    cases = [c.model_dump() for c in list_preset_case_summaries()]
    return {
        "success": True,
        "cases": cases,
        "supports_random": True,
    }


@app.post("/sessions/start")
def start_session(request: StartSessionRequest) -> Dict[str, Any]:
    """선택한 사건(또는 AI 랜덤 사건)으로 새 수사 세션을 시작합니다."""
    try:
        session = game_manager.create_session(
            case_id=request.case_id,
            custom_theme=request.custom_theme,
        )
        return {
            "success": True,
            "session": session.to_public_snapshot().model_dump(),
        }
    except EnvironmentError as env_err:
        raise HTTPException(status_code=400, detail=str(env_err)) from env_err
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err)) from val_err
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"사건 생성 오류: {exc}") from exc


@app.get("/sessions/{session_id}")
def get_session(session_id: str) -> Dict[str, Any]:
    """현재 수사 세션의 전체 공개 스냅샷을 조회합니다."""
    try:
        session = game_manager.get_session(session_id)
        return {
            "success": True,
            "session": session.to_public_snapshot().model_dump(),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/sessions/{session_id}/interrogate")
def interrogate_suspect(session_id: str, request: InterrogateRequest) -> Dict[str, Any]:
    """특정 용의자에게 질문(및 선택적 증거 제시)을 수행합니다."""
    try:
        result = game_manager.interrogate(
            session_id=session_id,
            suspect_id=request.suspect_id,
            question=request.question,
            evidence_id=request.evidence_id,
        )
        return {"success": True, **result}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, EnvironmentError) as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"심문 처리 오류: {exc}") from exc


@app.post("/sessions/{session_id}/search-evidence")
def search_evidence(session_id: str, request: EvidenceSearchRequest) -> Dict[str, Any]:
    """Chroma DB에 누적된 현장 증거와 용의자 진술을 의미 검색합니다."""
    try:
        matches = game_manager.search_evidence(
            session_id=session_id,
            query=request.query,
            k=request.k,
        )
        return {"success": True, "query": request.query, "matches": matches}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"진술 검색 오류: {exc}") from exc


@app.post("/sessions/{session_id}/accuse")
def accuse_suspect(session_id: str, request: AccuseRequest) -> Dict[str, Any]:
    """최종 범인을 지목하고 사건의 진상 및 탐정 등급을 반환합니다."""
    try:
        result = game_manager.accuse(
            session_id=session_id,
            suspect_id=request.suspect_id,
            reasoning=request.reasoning,
            evidence_ids=request.evidence_ids,
        )
        return {"success": True, **result}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err)) from val_err
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"최종 기소 처리 오류: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
