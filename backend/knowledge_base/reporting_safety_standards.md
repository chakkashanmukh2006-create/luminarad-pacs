---
guideline_id: acr_reporting_safety
title: Radiology Reporting Safety & Critical Communication Standards (Reference Summary)
source_name: American College of Radiology Practice Parameter for Communication of Diagnostic Imaging Findings (plus LuminaRad AI Safety Educational Rules)
version: "ACR Communication Parameter (Reference)"
publication_date: "2020-01-01"
source_url: https://www.acr.org/-/media/ACR/Files/Practice-Parameters/CommunicationDiag.pdf
content_type: educational_reference
review_status: educational_reference_requires_clinician_verification
modalities:
  - DX
  - CR
  - CT
  - MR
  - RF
  - US
body_parts:
  - ALL
  - CHEST
  - BRAIN
  - SPINE
  - KNEE
  - LEG
  - HAND
  - ABDOMEN
  - LIVER
  - THYROID
  - SKELETAL
---

# Radiology Reporting Safety & Communication Standards

**Scope and Disclaimer:** Educational reference combining core communication principles from the ACR Practice Parameter for Communication of Diagnostic Imaging Findings with AI drafting safety requirements used by LuminaRad PACS. Always verify current local ACR/institutional revisions for compliance.

## Core Communication Principles

- **Direct & Actionable Impression:** The Impression section should concisely synthesize clinically significant findings, answer the clinical question, and clearly communicate pertinent differential diagnoses and follow-up recommendations.
- **Timely Communication of Urgent / Critical Findings:** Findings suggesting acute life-threatening or immediately actionable conditions (e.g., tension pneumothorax, acute intracranial hemorrhage, significant new midline shift, cauda equina compression, arterial extravasation) require direct, documented communication to the responsible clinician in accordance with institutional policy.
- **Documentation of Communication:** When non-routine/critical communication occurs, record who was notified, the method of communication, date, and time.
- **Comparison with Prior Studies:** Document availability and dates of prior examinations; clearly state whether key abnormalities are new, enlarging, stable/unchanged, or resolving.

## AI-Assisted Drafting Safety Guardrails (Educational Workflow Policy)

- **Strict Source-Text Grounding:** An AI-generated Impression must only summarize facts explicitly present in the Findings text or verified study measurements; it must never invent unseen pathology.
- **Laterality Fidelity:** Left/right designations in the Impression must match the Findings exactly.
- **Negation & Certainty Preservation:** Negative statements (e.g., "no pneumothorax", "no acute fracture") and uncertainty qualifiers (e.g., "possible", "suspicious for", "cannot exclude") must not be dropped or escalated into definite diagnoses.
- **Measurement Consistency:** Numerical lesion or anatomic measurements (mm, cm, HU, degrees) must remain consistent between Findings and Impression.
- **Human-in-the-Loop Approval:** Every AI-generated draft is strictly labeled as a draft and requires review, editing if needed, and final approval by a qualified radiologist. AI outputs are never presented as confirmed medical diagnoses.
