import type { ClinicalStudy, PrognosisData } from '../types';
import type {
  AIMeasurementInput,
  AIPriorStudyInput,
  AssistantRefineResponse,
  CheckpointListResponse,
  CompareStylesResponse,
  ContinuityItem,
  ContinuityListResponse,
  ContinuityPriority,
  ContinuityStatus,
  DLArtifactsResponse,
  DLModelStatus,
  DLPredictionResult,
  EvaluationBenchmarkResponse,
  GuardrailAuditResult,
  ImpressionGenerateRequest,
  ImpressionGenerateResponse,
  LLMMode,
  PriorComparisonResult,
  RadiologistProfile,
  RagQueryResponse,
  RetrainDatasetSummary,
  RetrainJobListResponse,
  RetrainJobResponse,
  StartRetrainPayload,
  WorkflowListResponse,
  WorkflowStateResponse,
} from '../types/ai';
import { CLINICAL_STUDIES } from '../data/studies';

export class AIApiError extends Error {
  status: number;
  errorCode: string;
  blockedCodes?: string[];

  constructor(status: number, message: string, errorCode = 'API_ERROR', blockedCodes?: string[]) {
    super(message);
    this.name = 'AIApiError';
    this.status = status;
    this.errorCode = errorCode;
    this.blockedCodes = blockedCodes;
  }
}

async function requestAI<T>(
  path: string,
  options: RequestInit = {},
  authToken?: string
): Promise<T> {
  const headers: Record<string, string> = {
    'Accept': 'application/json',
    ...(options.body ? { 'Content-Type': 'application/json' } : {}),
    ...((options.headers as Record<string, string>) || {}),
  };
  if (authToken && authToken.trim()) {
    headers['Authorization'] = `Bearer ${authToken.trim()}`;
  }

  const res = await fetch(`${API_BASE}/ai${path}`, {
    ...options,
    headers,
  });

  if (!res.ok) {
    let message = `Request failed (HTTP ${res.status})`;
    let errorCode = `HTTP_${res.status}`;
    let blockedCodes: string[] | undefined;
    try {
      const errBody = await res.json();
      const detail = errBody?.detail ?? errBody;
      if (typeof detail === 'string') {
        message = detail;
      } else if (detail && typeof detail === 'object') {
        message = detail.message || message;
        errorCode = detail.error_code || errorCode;
        blockedCodes = detail.blocked_codes;
      }
    } catch {
      // Keep default message
    }
    throw new AIApiError(res.status, message, errorCode, blockedCodes);
  }
  return (await res.json()) as T;
}

export interface BackendHealth {
  status: 'online' | 'offline' | 'error';
  service: string;
  version: string;
  uptimeSeconds: number;
  environment: string;
  pythonVersion: string;
  accelerationDevice: string;
  activeModels: string[];
  registeredStudiesCount: number;
  dlModelStatus?: DLModelStatus;
  latencyMs?: number;
  timestamp: string;
}

export interface InferenceResult {
  success: boolean;
  studyId: string;
  modelUsed: string;
  inferenceTimeMs: number;
  anomalyDetected: boolean;
  primaryAnomaly: string;
  confidenceScore: number;
  bodyPart?: string;
  modality?: string;
  affectedOrgan?: string;
  pathologySummary?: string;
  findings: string[];
  recommendations: string[];
  pathologyProbabilities: any[];
  boundingBoxes: any[];
  heatmapCenter: { x: number; y: number; radius: number; intensity: number };
  prognosis: PrognosisData;
  metadata?: any;
}

export interface GeneratedReport {
  reportId: string;
  studyId: string;
  timestamp: string;
  patient: {
    name: string;
    id: string;
    age: string;
    sex: string;
    institution: string;
  };
  examination: {
    modality: string;
    bodyPart: string;
    accessionNumber: string;
  };
  findings: string[];
  pathologySummary: string;
  radiologistNotes: string;
  clinicianSignature: string;
  aiVerificationBadge: string;
  status: string;
}

const API_BASE = '/api';

export const LuminaRadAPI = {
  /**
   * Check backend health and measure live HTTP ping round-trip latency
   */
  async checkHealth(): Promise<BackendHealth> {
    const t0 = performance.now();
    try {
      const res = await fetch(`${API_BASE}/health`, {
        cache: 'no-store',
        headers: { 'Accept': 'application/json' }
      });
      const latencyMs = Math.round(performance.now() - t0);
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}: ${res.statusText}`);
      }
      const data = await res.json();
      return {
        ...data,
        latencyMs,
      };
    } catch (err) {
      return {
        status: 'offline',
        service: 'LuminaRad PACS AI Diagnostics Engine',
        version: 'Offline (Client Fallback)',
        uptimeSeconds: 0,
        environment: 'localhost (Offline)',
        pythonVersion: 'N/A',
        accelerationDevice: 'Client WebGL / WASM Fallback',
        activeModels: ['Client Heuristics'],
        registeredStudiesCount: CLINICAL_STUDIES.length,
        latencyMs: 0,
        timestamp: new Date().toISOString(),
      };
    }
  },

  /**
   * Fetch all clinical studies from backend
   */
  async getStudies(): Promise<ClinicalStudy[]> {
    try {
      const res = await fetch(`${API_BASE}/studies`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      return data;
    } catch (err) {
      console.warn('Backend unavailable, falling back to local studies cache.', err);
      return CLINICAL_STUDIES;
    }
  },

  /**
   * Fetch a single study by ID
   */
  async getStudy(id: string): Promise<ClinicalStudy | null> {
    try {
      const res = await fetch(`${API_BASE}/studies/${encodeURIComponent(id)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch (err) {
      console.warn(`Could not fetch study ${id} from backend:`, err);
      return CLINICAL_STUDIES.find(s => s.id === id) || null;
    }
  },

  /**
   * Run AI model inference on the study
   */
  async analyzeStudy(studyId: string, modelBackbone = 'DenseNet-121 (CheXNet)', currentStudy?: ClinicalStudy): Promise<InferenceResult> {
    try {
      const res = await fetch(`${API_BASE}/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          studyId,
          modelBackbone,
          bodyPart: currentStudy?.bodyPart,
          studyData: currentStudy,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch (err) {
      console.warn('Backend analysis failed, simulating client inference:', err);
      const study = currentStudy || CLINICAL_STUDIES.find(s => s.id === studyId) || CLINICAL_STUDIES[0];
      return {
        success: true,
        studyId: study.id,
        modelUsed: modelBackbone,
        inferenceTimeMs: 42.5,
        anomalyDetected: study.anomalyDetected,
        primaryAnomaly: study.primaryAnomaly,
        confidenceScore: study.confidenceScore,
        bodyPart: study.bodyPart,
        modality: study.modality,
        affectedOrgan: study.affectedOrgan,
        pathologySummary: study.pathologySummary,
        findings: study.findings,
        recommendations: study.recommendations,
        pathologyProbabilities: study.pathologyProbabilities,
        boundingBoxes: study.boundingBoxes,
        heatmapCenter: study.heatmapCenter,
        prognosis: study.prognosis,
      };
    }
  },

  /**
   * Recalculate 5-year prognosis with active intervention toggles
   */
  async calculatePrognosis(studyId: string, activeInterventionIds: string[], currentStudy?: ClinicalStudy): Promise<PrognosisData> {
    try {
      const res = await fetch(`${API_BASE}/prognosis/calculate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          studyId,
          activeInterventionIds,
          studyData: currentStudy,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch (err) {
      console.warn('Prognosis calculation fallback:', err);
      const study = currentStudy || CLINICAL_STUDIES.find(s => s.id === studyId) || CLINICAL_STUDIES[0];
      return study.prognosis;
    }
  },

  /**
   * Upload scan image/DICOM to backend ingestion gateway
   */
  async uploadScan(
    file: File,
    meta?: { patientName?: string; patientAge?: string; patientSex?: string; bodyPart?: string }
  ): Promise<ClinicalStudy> {
    const formData = new FormData();
    formData.append('file', file);
    if (meta?.patientName) formData.append('patientName', meta.patientName);
    if (meta?.patientAge) formData.append('patientAge', meta.patientAge);
    if (meta?.patientSex) formData.append('patientSex', meta.patientSex);
    if (meta?.bodyPart) formData.append('bodyPart', meta.bodyPart);

    const res = await fetch(`${API_BASE}/upload`, {
      method: 'POST',
      body: formData,
    });

    if (!res.ok) {
      throw new Error(`Upload failed with HTTP ${res.status}`);
    }

    return await res.json();
  },

  /**
   * Update study anatomical body part and pathology findings
   */
  async updateStudyAnatomy(studyId: string, bodyPart: string): Promise<ClinicalStudy> {
    const res = await fetch(`${API_BASE}/studies/${encodeURIComponent(studyId)}/update-anatomy`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ bodyPart }),
    });

    if (!res.ok) {
      throw new Error(`Updating anatomy failed: HTTP ${res.status}`);
    }

    return await res.json();
  },

  /**
   * Generate formal radiology report signed by clinician
   */
  async generateReport(
    studyId: string,
    clinicianName = 'Dr. A. Donovan, MD (Attending Radiologist)',
    radiologistNotes?: string
  ): Promise<GeneratedReport> {
    const res = await fetch(`${API_BASE}/reports/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ studyId, clinicianName, radiologistNotes }),
    });

    if (!res.ok) {
      throw new Error(`Report generation failed with HTTP ${res.status}`);
    }

    return await res.json();
  },

  // -------------------------------------------------------------------------
  // Phase 7: Modular AI Studio Endpoints (`/api/ai/*`)
  // -------------------------------------------------------------------------
  ai: {
    generateImpression(payload: ImpressionGenerateRequest): Promise<ImpressionGenerateResponse> {
      return requestAI<ImpressionGenerateResponse>('/impression/generate', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
    },

    startWorkflow(payload: ImpressionGenerateRequest & { study_id: string; patient_id: string }): Promise<WorkflowStateResponse> {
      return requestAI<WorkflowStateResponse>('/workflow/start', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
    },

    getWorkflow(threadId: string): Promise<WorkflowStateResponse> {
      return requestAI<WorkflowStateResponse>(`/workflow/${encodeURIComponent(threadId)}`);
    },

    listWorkflows(params?: {
      approval_status?: string;
      study_id?: string;
      limit?: number;
      offset?: number;
    }): Promise<WorkflowListResponse> {
      const sp = new URLSearchParams();
      if (params?.approval_status) sp.set('approval_status', params.approval_status);
      if (params?.study_id) sp.set('study_id', params.study_id);
      if (params?.limit !== undefined) sp.set('limit', String(params.limit));
      if (params?.offset !== undefined) sp.set('offset', String(params.offset));
      const qs = sp.toString();
      return requestAI<WorkflowListResponse>(`/workflows${qs ? `?${qs}` : ''}`);
    },

    reviewEditWorkflow(threadId: string, editedImpression: string, authToken: string): Promise<WorkflowStateResponse> {
      return requestAI<WorkflowStateResponse>(
        `/workflow/${encodeURIComponent(threadId)}/review`,
        {
          method: 'POST',
          body: JSON.stringify({ edited_impression: editedImpression }),
        },
        authToken
      );
    },

    approveWorkflow(
      threadId: string,
      payload: { edited_impression?: string; override_reason?: string },
      authToken: string
    ): Promise<WorkflowStateResponse> {
      return requestAI<WorkflowStateResponse>(
        `/workflow/${encodeURIComponent(threadId)}/approve`,
        {
          method: 'POST',
          body: JSON.stringify(payload),
        },
        authToken
      );
    },

    rejectWorkflow(threadId: string, reason: string, authToken: string): Promise<WorkflowStateResponse> {
      return requestAI<WorkflowStateResponse>(
        `/workflow/${encodeURIComponent(threadId)}/reject`,
        {
          method: 'POST',
          body: JSON.stringify({ reason }),
        },
        authToken
      );
    },

    refineDraft(payload: {
      study_body_part: string;
      study_modality: string;
      findings_text: string;
      current_draft: string;
      instruction: string;
      measurements?: AIMeasurementInput[];
      llm_mode?: LLMMode;
    }): Promise<AssistantRefineResponse> {
      return requestAI<AssistantRefineResponse>('/assistant/refine', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
    },

    queryRag(payload: {
      question: string;
      study_body_part: string;
      study_modality: string;
      top_k?: number;
      include_safety_standards?: boolean;
      llm_mode?: LLMMode;
    }): Promise<RagQueryResponse> {
      return requestAI<RagQueryResponse>('/rag/query', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
    },

    compareStudies(payload: {
      current_body_part: string;
      current_date?: string;
      current_findings: string[];
      current_measurements?: AIMeasurementInput[];
      prior_study?: AIPriorStudyInput | null;
    }): Promise<PriorComparisonResult> {
      return requestAI<PriorComparisonResult>('/compare', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
    },

    auditReport(payload: {
      study_body_part: string;
      study_modality: string;
      input_findings_text: string;
      impression_text: string;
      measurements?: AIMeasurementInput[];
      prior_summary_lines?: string[];
      guideline_texts?: string[];
    }): Promise<GuardrailAuditResult> {
      return requestAI<GuardrailAuditResult>('/audit', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
    },

    listContinuity(params?: { status?: ContinuityStatus; limit?: number; offset?: number }): Promise<ContinuityListResponse> {
      const sp = new URLSearchParams();
      if (params?.status) sp.set('status', params.status);
      if (params?.limit !== undefined) sp.set('limit', String(params.limit));
      if (params?.offset !== undefined) sp.set('offset', String(params.offset));
      const qs = sp.toString();
      return requestAI<ContinuityListResponse>(`/continuity${qs ? `?${qs}` : ''}`);
    },

    createContinuity(payload: {
      study_id: string;
      patient_id: string;
      finding_summary: string;
      recommendation_text: string;
      guideline_id?: string;
      due_date?: string;
      priority?: ContinuityPriority;
    }): Promise<ContinuityItem> {
      return requestAI<ContinuityItem>('/continuity', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
    },

    updateContinuityStatus(itemId: string, status: ContinuityStatus, authToken: string): Promise<ContinuityItem> {
      return requestAI<ContinuityItem>(
        `/continuity/${encodeURIComponent(itemId)}`,
        {
          method: 'PATCH',
          body: JSON.stringify({ status }),
        },
        authToken
      );
    },

    getEvaluation(): Promise<EvaluationBenchmarkResponse> {
      return requestAI<EvaluationBenchmarkResponse>('/evaluation');
    },

    // Phase DL-3: Radiologist Profile Management, Style Comparison & Real DL Artifacts
    listProfiles(includeInactive = false): Promise<RadiologistProfile[]> {
      return requestAI<RadiologistProfile[]>(
        `/profiles${includeInactive ? '?include_inactive=true' : ''}`
      );
    },

    createProfile(payload: {
      display_name: string;
      description?: string;
      reporting_style: 'concise' | 'detailed' | 'action_first';
      preferred_terminology?: string;
      findings_format?: string;
      impression_format?: string;
      recommendation_wording?: string;
      custom_instructions?: string;
    }): Promise<RadiologistProfile> {
      return requestAI<RadiologistProfile>('/profiles', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
    },

    updateProfile(
      profileId: string,
      payload: Partial<Omit<RadiologistProfile, 'id' | 'version' | 'created_at' | 'updated_at' | 'is_demo_identity'>>
    ): Promise<RadiologistProfile> {
      return requestAI<RadiologistProfile>(`/profiles/${encodeURIComponent(profileId)}`, {
        method: 'PUT',
        body: JSON.stringify(payload),
      });
    },

    deactivateProfile(profileId: string): Promise<RadiologistProfile> {
      return requestAI<RadiologistProfile>(`/profiles/${encodeURIComponent(profileId)}/deactivate`, {
        method: 'POST',
      });
    },

    compareStyles(payload: {
      study_id?: string;
      study_body_part: string;
      study_modality: string;
      current_study_date?: string;
      findings: string[];
      measurements?: AIMeasurementInput[];
      profile_ids: string[];
      llm_mode?: LLMMode;
      use_rag?: boolean;
    }): Promise<CompareStylesResponse> {
      return requestAI<CompareStylesResponse>('/impression/compare-styles', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
    },

    getDLStatus(): Promise<DLModelStatus> {
      return requestAI<DLModelStatus>('/dl/status');
    },

    getDLArtifacts(): Promise<DLArtifactsResponse> {
      return requestAI<DLArtifactsResponse>('/dl/artifacts');
    },

    async uploadRetrainDataset(
      file: File,
      options?: { datasetName?: string; valRatio?: number; seed?: number }
    ): Promise<RetrainDatasetSummary> {
      const formData = new FormData();
      formData.append('file', file);
      if (options?.datasetName) formData.append('dataset_name', options.datasetName);
      if (options?.valRatio !== undefined) formData.append('val_ratio', String(options.valRatio));
      if (options?.seed !== undefined) formData.append('seed', String(options.seed));

      const res = await fetch(`${API_BASE}/ai/dl/datasets/upload`, {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        let message = `Dataset upload failed (HTTP ${res.status})`;
        let errorCode = `HTTP_${res.status}`;
        try {
          const body = await res.json();
          const detail = body?.detail ?? body;
          if (typeof detail === 'string') message = detail;
          else if (detail && typeof detail === 'object') {
            message = detail.message || message;
            errorCode = detail.error_code || errorCode;
          }
        } catch {
          // keep default message
        }
        throw new AIApiError(res.status, message, errorCode);
      }
      return (await res.json()) as RetrainDatasetSummary;
    },

    listRetrainDatasets(): Promise<{ datasets: RetrainDatasetSummary[] }> {
      return requestAI<{ datasets: RetrainDatasetSummary[] }>('/dl/datasets');
    },

    startRetraining(payload: StartRetrainPayload): Promise<RetrainJobResponse> {
      return requestAI<RetrainJobResponse>('/dl/train/start', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
    },

    listRetrainJobs(): Promise<RetrainJobListResponse> {
      return requestAI<RetrainJobListResponse>('/dl/train/jobs');
    },

    getRetrainJob(jobId: string): Promise<RetrainJobResponse> {
      return requestAI<RetrainJobResponse>(`/dl/train/${encodeURIComponent(jobId)}`);
    },

    getRetrainStreamUrl(jobId: string): string {
      return `${API_BASE}/ai/dl/train/${encodeURIComponent(jobId)}/stream`;
    },

    listCheckpoints(): Promise<CheckpointListResponse> {
      return requestAI<CheckpointListResponse>('/dl/checkpoints');
    },

    activateCheckpoint(versionId: string): Promise<DLModelStatus> {
      return requestAI<DLModelStatus>(`/dl/checkpoints/${encodeURIComponent(versionId)}/activate`, {
        method: 'POST',
      });
    },

    rollbackCheckpoint(): Promise<DLModelStatus> {
      return requestAI<DLModelStatus>('/dl/checkpoints/rollback', {
        method: 'POST',
      });
    },

    async analyzeChestXRay(studyId: string): Promise<{
      inferenceSource: string;
      modelUsed: string;
      inferenceTimeMs: number;
      primaryAnomaly: string;
      dlPrediction?: DLPredictionResult;
      disclaimer?: string;
    }> {
      const res = await fetch(`${API_BASE}/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ studyId }),
      });
      if (!res.ok) {
        throw new Error(`Analyze request failed with HTTP ${res.status}`);
      }
      return await res.json();
    },
  },
};
