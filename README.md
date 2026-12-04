# AI 용의자 심문실 (AI Interrogation Room)

LangGraph 멀티 에이전트 + Chroma DB + FastAPI (Cloud Run) + Google Apps Script(GAS) 기반 추리 심문 게임입니다.

## 아키텍처
- **`server/`**: FastAPI + LangGraph 4단계 심문 파이프라인 (`retrieve_context` → `suspect_agent` → `contradiction_analyst` → `update_notebook`) + Chroma DB 진술/증거 색인 + Cloud Run `Dockerfile`
- **`GAS/`**: Google Apps Script 웹앱 (`code.gs`, `index.html`, `appsscript.json`) — 다크 누아르 심문실 UI, 실시간 BPM/스트레스 게이지, `PropertiesService` 연동 및 `doPost` URL 자동 동기화 웹훅
- **`.github/workflows/deploy-cloudrun.yml`**: `server/**` 변경 시 Cloud Run 자동 배포, `/health` 스모크 테스트, GAS 웹훅 URL 자동 동기화
