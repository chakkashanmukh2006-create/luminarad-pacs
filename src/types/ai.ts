export type LLMMode = 'auto' | 'gemini' | 'offline';
export type StyleProfileId = 'concise' | 'academic' | 'action_first';
export type GuardrailStatus = 'PASS' | 'WARN' | 'BLOCK' | 'SKIPPED';
export type ApprovalStatus =
  | 'DRAFT'
  | 'PENDING_RADIOLOGIST_APPROVAL'
  | 'APPROVED'
  | 'REJECTED'
  | 'BLOCKED_BY_GUARDRAILS';
export type ContinuityStatus = 'PENDING' | 'ORDERED' | 'SCHEDULED' | 'CLOSED';
export type ContinuityPriority = 'URGENT' | 'HIGH' | 'ROUTINE';

export interface AIMeasurementInput {
  label: string;
  laterality?: 'left' | 'right' | 'bilateral';
  diameter_mm?: number;
  density_hu?: number;
}

export interface AIPriorStudyInput {
  id: string;
  bodyPart: string;
  modality?: string;
  studyDate?: string;
  findings: string[];
  measurements: AIMeasurementInput[];
}

export interface GuardrailIssue {
  layer: string;
  severity: 'CRITICAL' | 'WARN' | 'INFO' | string;
  code: string;
  message: string;
}

export interface GuardrailLayerResult {
  layer: string;
  status: GuardrailStatus;
  issues: GuardrailIssue[];
}

export interface TraceabilityEntry {
  statement: string;
  grounded: boolean;
  token_overlap: number;
  evidence_ids: string[];
  unsupported_claims: string[];
}

export interface GuardrailAuditResult {
  overall_status: GuardrailStatus;
  is_draft?: boolean;
  review_required?: boolean;
  disclaimer_banner?: string;
  blocked_codes?: string[];
  layers?: GuardrailLayerResult[];
  issues: GuardrailIssue[];
  metrics?: {
    grounded_ratio?: number;
    total_statements?: number;
    grounded_statements?: number;
    traceability?: TraceabilityEntry[];
    ungrounded?: string[];
  };
}

export interface StatementEvidenceLink {
  statement: string;
  evidence_ids: string[];
  category: string;
}

export interface GuidelineEvaluation {
  guideline_id: string;
  title: string;
  version: string;
  source_name: string;
  source_url: string;
  category: string;
  recommendation: string;
  rationale: string;
  priority: string;
  follow_up_months?: number | null;
  disclaimer: string;
}

export interface RetrievalCitation {
  chunk_id: string;
  guideline_id: string;
  title: string;
  version: string;
  publication_date: string;
  source_name: string;
  source_url: string;
  content_type: string;
  review_status: string;
  modalities: string[];
  body_parts: string[];
  score: number;
  vector_store_type: string;
  embedding_provider: string;
  snippet: string;
}

export interface MeasurementDelta {
  label: string;
  laterality?: string | null;
  current_mm?: number | null;
  prior_mm?: number | null;
  delta_mm?: number | null;
  percent_change?: number | null;
  months_between?: number | null;
  status: 'UNCHANGED' | 'INCREASED' | 'DECREASED' | 'NEW' | 'RESOLVED' | 'UNCOMPARABLE' | string;
  note?: string;
}

export interface PriorComparisonResult {
  comparison_status: 'COMPARED' | 'NO_PRIOR_AVAILABLE' | 'ANATOMY_MISMATCH' | string;
  prior_study_id?: string | null;
  prior_study_date?: string | null;
  current_study_date?: string | null;
  months_between?: number | null;
  measurement_deltas: MeasurementDelta[];
  carried_forward_unchanged: string[];
  new_findings: string[];
  resolved_findings: string[];
  summary_statements: string[];
}

export interface ImpressionGenerateRequest {
  study_id?: string;
  study_body_part: string;
  study_modality: string;
  current_study_date?: string;
  findings: string[];
  measurements?: AIMeasurementInput[];
  prior_study?: AIPriorStudyInput | null;
  clinical_context?: Record<string, unknown>;
  style_profile: StyleProfileId;
  profile_id?: string;
  llm_mode?: LLMMode;
  use_rag?: boolean;
}

export interface ImpressionGenerateResponse {
  draft_id: string;
  blocked: boolean;
  generation_source: string;
  fallback_reason?: string | null;
  model_name?: string | null;
  is_draft: boolean;
  review_required: boolean;
  approval_status: ApprovalStatus;
  disclaimer_banner: string;
  style_profile: string;
  impression_text: string;
  statement_links: StatementEvidenceLink[];
  prior_comparison?: PriorComparisonResult | null;
  guidelines: GuidelineEvaluation[];
  citations: RetrievalCitation[];
  guardrail_audit: GuardrailAuditResult;
}

export interface WorkflowStateResponse {
  thread_id: string;
  is_paused: boolean;
  next_nodes: string[];
  draft_id?: string | null;
  study_id?: string | null;
  study_body_part?: string | null;
  study_modality?: string | null;
  style_profile?: string | null;
  generation_source?: string | null;
  fallback_reason?: string | null;
  is_draft: boolean;
  review_required: boolean;
  disclaimer_banner?: string | null;
  approval_status: ApprovalStatus;
  guardrail_status?: GuardrailStatus | null;
  guardrail_audit: GuardrailAuditResult;
  impression_text: string;
  statement_links: StatementEvidenceLink[];
  prior_comparison?: PriorComparisonResult | null;
  guidelines: GuidelineEvaluation[];
  rag_citations: RetrievalCitation[];
  repair_attempts: number;
  repair_history: Array<Record<string, unknown>>;
  clinician_name?: string | null;
  override_reason?: string | null;
  review_message: string;
  history: string[];
}

export interface WorkflowListResponse {
  total: number;
  limit: number;
  offset: number;
  items: WorkflowStateResponse[];
}

export interface AssistantRefineResponse {
  blocked: boolean;
  generation_source: string;
  is_draft: boolean;
  review_required: boolean;
  disclaimer_banner: string;
  refined_impression: string;
  fallback_reason?: string | null;
  prompt_version?: string;
  guardrail_audit: GuardrailAuditResult;
}

export interface RagQueryResponse {
  blocked: boolean;
  generation_source: string;
  disclaimer: string;
  answer_text: string;
  citations: RetrievalCitation[];
  fallback_reason?: string | null;
  prompt_version?: string;
  guardrail_status: GuardrailStatus;
  guardrail_issues: GuardrailIssue[];
}

export interface ContinuityItem {
  id: string;
  study_id: string;
  patient_id: string;
  finding_summary: string;
  guideline_id?: string | null;
  recommendation_text: string;
  due_date?: string | null;
  priority: ContinuityPriority;
  status: ContinuityStatus;
  created_at: string;
  updated_at: string;
}

export interface ContinuityListResponse {
  total: number;
  limit: number;
  offset: number;
  items: ContinuityItem[];
}

export interface TrapDetail {
  id: string;
  category: string;
  detected: boolean;
  expected_code: string;
  status: GuardrailStatus;
}

export interface EvaluationBenchmarkResponse {
  benchmark_type: string;
  disclaimer: string;
  metrics: {
    groundedness_percent: number;
    laterality_preservation_percent: number;
    negation_preservation_percent: number;
    measurement_consistency_percent: number;
    guardrail_trap_detection_percent: number;
    traps_detected: number;
    traps_total: number;
    rag_expected_guideline_hit_percent: number;
    generation_source_counts: Record<string, number>;
    active_llm_mode: string;
  };
  trap_details: TrapDetail[];
}

// ---------------------------------------------------------------------------
// Phase DL-3: Radiologist Profiles, Style Comparison & Real DL Artifacts
// ---------------------------------------------------------------------------

export interface RadiologistProfile {
  id: string;
  display_name: string;
  description: string;
  reporting_style: 'concise' | 'detailed' | 'action_first' | string;
  preferred_terminology: string;
  findings_format: string;
  impression_format: string;
  recommendation_wording: string;
  custom_instructions: string;
  is_active: boolean;
  is_demo_identity: boolean;
  version: number;
  created_at: string;
  updated_at: string;
}

export interface CompareStylesItem {
  profile_id: string;
  profile: RadiologistProfile;
  word_count: number;
  line_count: number;
  approval_status: ApprovalStatus;
  is_draft: boolean;
  result: ImpressionGenerateResponse;
}

export interface CompareStylesResponse {
  study_id?: string | null;
  study_body_part: string;
  study_modality: string;
  findings_used: string[];
  findings_sha256: string;
  identical_findings_verified: boolean;
  auto_approved: boolean;
  disclaimer: string;
  comparisons: CompareStylesItem[];
  style_diff_summary: {
    word_count_delta: number;
    line_count_delta: number;
    styles_compared: string[];
  };
}

export interface DLModelStatus {
  inference_source: string;
  available: boolean;
  loaded_in_memory: boolean;
  active_version_id?: string;
  previous_version_id?: string | null;
  can_rollback?: boolean;
  versions_count?: number;
  architecture?: string | null;
  classes: string[];
  checkpoint_present: boolean;
  checkpoint_size_bytes: number;
  checkpoint_sha256?: string | null;
  best_epoch?: number | null;
  selected_validation_threshold: number;
  device: string;
  load_error?: string | null;
  disclaimer: string;
}

export interface DLPredictionResult {
  available: boolean;
  inference_source: string;
  architecture?: string;
  probabilities?: { NORMAL: number; PNEUMONIA: number } | null;
  logit?: number;
  threshold?: number;
  predicted_label?: 'NORMAL' | 'PNEUMONIA' | null;
  confidence_score?: number;
  inference_time_ms?: number;
  disclaimer?: string;
  reason?: string;
  gradcam?: {
    available: boolean;
    layer?: string;
    target_class?: string;
    overlay_data_url?: string;
    blended_data_url?: string;
    mean_attention?: number;
    max_attention?: number;
    disclaimer?: string;
    reason?: string;
  };
}

export interface DLTrainingEpoch {
  epoch: number;
  stage: string;
  lr: number;
  train_loss: number;
  train_acc_at_0_5: number;
  val_loss: number;
  val_acc_at_0_5: number;
  val_auroc: number;
  duration_sec: number;
  is_best: boolean;
}

export interface DLArtifactsResponse {
  status: DLModelStatus;
  dataset_report: {
    dataset?: { name?: string; doi?: string; license?: string; population_note?: string };
    seed?: number;
    prepared_counts?: { train: number; val: number; test: number; total: number };
    class_distribution?: Record<string, { NORMAL: number; PNEUMONIA: number }>;
    integrity_and_deduplication?: Record<string, unknown>;
  } | null;
  model_config: {
    architecture?: string;
    pretrained_weights?: string;
    image_size?: number;
    pos_weight?: number;
    device_used?: string;
    training_duration_sec?: number;
    selected_validation_threshold?: number;
    checkpoint?: { path?: string; size_bytes?: number; sha256?: string; best_epoch?: number; best_stage?: string };
    disclaimer?: string;
  } | null;
  training_history: DLTrainingEpoch[] | null;
  metrics: {
    validation_metrics?: Record<string, unknown>;
    test_metrics?: {
      threshold: number;
      auroc: number | null;
      auprc: number | null;
      accuracy: number;
      precision: number;
      recall: number;
      f1: number;
      sensitivity: number | null;
      specificity: number | null;
      confusion_matrix: { labels: string[]; matrix: number[][]; tn: number; fp: number; fn: number; tp: number };
      support: { total: number; normal: number; pneumonia: number };
    };
  } | null;
  confusion_matrix: {
    threshold: number;
    validation: { matrix: number[][]; tn: number; fp: number; fn: number; tp: number };
    test: { matrix: number[][]; tn: number; fp: number; fn: number; tp: number } | null;
  } | null;
  roc_curve: {
    validation_auroc: number | null;
    test_auroc: number | null;
    validation_points: Array<{ fpr: number; tpr: number }>;
    test_points: Array<{ fpr: number; tpr: number }>;
  } | null;
}

// ---------------------------------------------------------------------------
// Live Model Retraining & Versioned Checkpoint Management Types
// ---------------------------------------------------------------------------

export interface RetrainDatasetSummary {
  dataset_id: string;
  dataset_name: string;
  original_filename?: string;
  created_at: string;
  validation_status: string;
  classes: string[];
  seed: number;
  val_ratio_requested: number;
  prepared_counts: { train: number; val: number; total: number };
  class_distribution: {
    total: { NORMAL: number; PNEUMONIA: number };
    train: { NORMAL: number; PNEUMONIA: number };
    val: { NORMAL: number; PNEUMONIA: number };
  };
  integrity: {
    total_candidates: number;
    valid_unique: number;
    corrupt_removed: number;
    duplicates_removed: number;
    test_overlap_excluded: number;
    train_val_sha256_overlap: number;
    unsupported_files_count: number;
  };
  manifest_sha256?: string;
  scope_note?: string;
}

export interface RetrainMetricsSummary {
  threshold: number;
  auroc: number | null;
  auprc: number | null;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  sensitivity: number | null;
  specificity: number | null;
  confusion_matrix: {
    labels: string[];
    matrix: number[][];
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
  support: { total: number; normal: number; pneumonia: number };
  metric_notes?: string[];
}

export interface RetrainEpochMetric {
  epoch: number;
  stage: string;
  stage_epoch: number;
  lr: number;
  train_loss: number;
  train_acc_at_0_5: number;
  val_loss: number;
  val_acc_at_0_5: number;
  val_auroc: number | null;
  duration_sec: number;
  is_best: boolean;
}

export interface StartRetrainPayload {
  dataset_id: string;
  epochs: number;
  batch_size: 4 | 8 | 16 | 32;
  learning_rate: number;
  seed: number;
  use_pretrained: boolean;
  evaluate_on_original_test: boolean;
  device?: 'auto' | 'mps' | 'cpu';
}

export type RetrainJobStatus = 'queued' | 'running' | 'evaluating' | 'completed' | 'failed';

export interface RetrainJobResponse {
  job_id: string;
  version_id: string;
  dataset_id: string;
  dataset_name: string;
  status: RetrainJobStatus;
  stage: string;
  current_epoch: number;
  total_epochs: number;
  progress_percent: number;
  device_requested: string;
  device_used: string | null;
  device_fallback_note: string | null;
  hyperparameters: {
    epochs: number;
    head_epochs: number;
    finetune_epochs: number;
    batch_size: number;
    learning_rate: number;
    head_lr: number;
    finetune_lr: number;
    seed: number;
    use_pretrained: boolean;
    evaluate_on_original_test: boolean;
  };
  dataset_counts: { train?: number; val?: number; total?: number };
  class_distribution: Record<string, { NORMAL: number; PNEUMONIA: number }>;
  warnings: string[];
  epochs: RetrainEpochMetric[];
  best_epoch: number | null;
  best_stage: string | null;
  best_val_metric: number | null;
  selected_validation_threshold: number | null;
  validation_metrics: RetrainMetricsSummary | null;
  test_metrics: RetrainMetricsSummary | null;
  test_evaluation_source: string | null;
  test_evaluation_note: string | null;
  checkpoint: {
    path: string;
    sha256: string;
    size_bytes: number;
    best_epoch: number;
    best_stage: string;
    best_val_auroc: number | null;
  } | null;
  validation_passed: boolean;
  elapsed_sec: number;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  error_message: string | null;
}

export interface RetrainJobListResponse {
  active_job_id: string | null;
  jobs: RetrainJobResponse[];
}

export interface CheckpointVersionInfo {
  version_id: string;
  is_baseline: boolean;
  is_active: boolean;
  is_previous: boolean;
  checkpoint_size_bytes: number;
  checkpoint_sha256?: string | null;
  architecture?: string;
  best_epoch?: number | null;
  best_stage?: string | null;
  best_val_auroc?: number | null;
  selected_validation_threshold: number;
  device_used?: string | null;
  training_duration_sec?: number | null;
  dataset_name?: string | null;
  dataset_id?: string | null;
  created_at?: string | null;
  validation_passed: boolean;
  validation_metrics?: RetrainMetricsSummary | null;
  test_metrics?: RetrainMetricsSummary | null;
  test_evaluation_source?: string | null;
}

export interface CheckpointListResponse {
  active_version_id: string;
  previous_version_id: string | null;
  can_rollback: boolean;
  versions: CheckpointVersionInfo[];
}
