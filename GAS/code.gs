/**
 * ============================================================================
 * AI 용의자 심문실 — Google Apps Script Backend (code.gs)
 * ============================================================================
 * - Python FastAPI / Cloud Run 백엔드와 UrlFetchApp으로 REST API 통신
 * - PropertiesService('PYTHON_SERVER_URL')에 백엔드 URL 저장 및 동기화
 * - Cloud Run 자동 URL 동기화 웹훅(doPost) 지원
 * ============================================================================
 */

function doGet() {
  return HtmlService.createTemplateFromFile('index')
    .evaluate()
    .setTitle('AI 용의자 심문실 — 거짓말하는 NPC 찾기')
    .addMetaTag('viewport', 'width=device-width, initial-scale=1.0')
    .setXFrameOptionsMode(HtmlService.XFrameOptionsMode.ALLOWALL);
}

/**
 * Cloud Run 배포 후 서비스 URL을 PropertiesService에 자동 주입하는 웹훅.
 * POST { "serviceUrl": "https://..." }
 */
function doPost(e) {
  try {
    if (!e || !e.postData || !e.postData.contents) {
      return ContentService.createTextOutput(
        JSON.stringify({ success: false, error: '요청 본문이 비어 있습니다.' })
      ).setMimeType(ContentService.MimeType.JSON);
    }

    const payload = JSON.parse(e.postData.contents);
    const serviceUrl = (payload.serviceUrl || payload.url || '').trim().replace(/\/+$/, '');
    if (!serviceUrl) {
      return ContentService.createTextOutput(
        JSON.stringify({ success: false, error: 'serviceUrl 값이 필요합니다.' })
      ).setMimeType(ContentService.MimeType.JSON);
    }

    PropertiesService.getScriptProperties().setProperty('PYTHON_SERVER_URL', serviceUrl);
    return ContentService.createTextOutput(
      JSON.stringify({
        success: true,
        message: 'PYTHON_SERVER_URL이 업데이트되었습니다.',
        serviceUrl: serviceUrl
      })
    ).setMimeType(ContentService.MimeType.JSON);
  } catch (err) {
    return ContentService.createTextOutput(
      JSON.stringify({ success: false, error: err.message })
    ).setMimeType(ContentService.MimeType.JSON);
  }
}

const DEFAULT_CLOUD_RUN_URL_ = 'https://interrogation-game-2qyloliaqa-uc.a.run.app';

function getPythonServerUrl_() {
  const props = PropertiesService.getScriptProperties();
  const saved = props.getProperty('PYTHON_SERVER_URL');
  if (saved && saved.trim()) {
    return saved.trim().replace(/\/+$/, '');
  }
  if (DEFAULT_CLOUD_RUN_URL_) {
    props.setProperty('PYTHON_SERVER_URL', DEFAULT_CLOUD_RUN_URL_);
    return DEFAULT_CLOUD_RUN_URL_;
  }
  return '';
}

function getServerConfig() {
  const url = getPythonServerUrl_();
  return {
    configured: Boolean(url),
    url: url
  };
}

function savePythonServerUrl(url) {
  const cleanUrl = String(url || '').trim().replace(/\/+$/, '');
  if (!cleanUrl) {
    PropertiesService.getScriptProperties().deleteProperty('PYTHON_SERVER_URL');
    return { success: true, url: '' };
  }
  PropertiesService.getScriptProperties().setProperty('PYTHON_SERVER_URL', cleanUrl);
  return { success: true, url: cleanUrl };
}

function callPythonApi_(method, path, payload) {
  const baseUrl = getPythonServerUrl_();
  if (!baseUrl) {
    return {
      success: false,
      statusCode: 0,
      error: 'PYTHON_SERVER_URL이 설정되지 않았습니다. 상단 URL 설정에서 FastAPI/Cloud Run 주소를 등록해 주세요.'
    };
  }

  const options = {
    method: method,
    muteHttpExceptions: true,
    followRedirects: true,
    headers: {
      Accept: 'application/json'
    }
  };

  if (payload !== undefined && payload !== null) {
    options.contentType = 'application/json';
    options.payload = JSON.stringify(payload);
  }

  try {
    const response = UrlFetchApp.fetch(baseUrl + path, options);
    const statusCode = response.getResponseCode();
    const rawText = response.getContentText();

    let parsed = {};
    try {
      parsed = rawText ? JSON.parse(rawText) : {};
    } catch (_) {
      parsed = { raw: rawText };
    }

    if (statusCode >= 200 && statusCode < 300) {
      return {
        success: true,
        statusCode: statusCode,
        data: parsed
      };
    }

    return {
      success: false,
      statusCode: statusCode,
      error: parsed.detail || parsed.error || ('서버 응답 오류 (' + statusCode + ')')
    };
  } catch (err) {
    return {
      success: false,
      statusCode: 0,
      error: 'Python 서버 통신 실패: ' + err.message
    };
  }
}

function connectPythonServer() {
  const baseUrl = getPythonServerUrl_();
  if (!baseUrl) {
    return {
      connected: false,
      status: 'disconnected',
      serverUrl: '',
      message: 'PYTHON_SERVER_URL이 미설정 상태입니다. URL을 저장한 뒤 연결하기를 눌러주세요.'
    };
  }

  const startedAt = Date.now();
  const res = callPythonApi_('get', '/health', null);
  const latencyMs = Date.now() - startedAt;

  if (res.success) {
    const data = res.data || {};
    return {
      connected: true,
      status: 'connected',
      latencyMs: latencyMs,
      serverUrl: baseUrl,
      geminiConfigured: Boolean(data.gemini_configured),
      availableCases: data.available_cases || 0,
      message: 'Python 심문 서버와 연결되었습니다. (' + latencyMs + 'ms)'
    };
  }

  return {
    connected: false,
    status: 'error',
    latencyMs: latencyMs,
    serverUrl: baseUrl,
    message: res.error || '서버 연결에 실패했습니다.'
  };
}

function fetchCaseList() {
  return callPythonApi_('get', '/cases', null);
}

function startInvestigation(caseId, customTheme) {
  return callPythonApi_('post', '/sessions/start', {
    case_id: caseId,
    custom_theme: customTheme || null
  });
}

function interrogateSuspect(sessionId, suspectId, question, evidenceId) {
  return callPythonApi_(
    'post',
    '/sessions/' + encodeURIComponent(sessionId) + '/interrogate',
    {
      suspect_id: suspectId,
      question: question,
      evidence_id: evidenceId || null
    }
  );
}

function searchSessionEvidence(sessionId, query) {
  return callPythonApi_(
    'post',
    '/sessions/' + encodeURIComponent(sessionId) + '/search-evidence',
    {
      query: query,
      k: 4
    }
  );
}

function accuseFinalSuspect(sessionId, suspectId, reasoning, evidenceIds) {
  return callPythonApi_(
    'post',
    '/sessions/' + encodeURIComponent(sessionId) + '/accuse',
    {
      suspect_id: suspectId,
      reasoning: reasoning,
      evidence_ids: Array.isArray(evidenceIds) ? evidenceIds : []
    }
  );
}
