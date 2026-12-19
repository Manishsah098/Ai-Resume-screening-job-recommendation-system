---
name: ai-resume-screening-job-recommendation
description: >-
  Screen candidate resumes (PDF, DOCX, TXT) against the job catalog using NLP
  preprocessing, skill extraction, TF-IDF weighted cosine similarity, and ML
  category classification to produce ranked, explainable job recommendations.
  Use when asked to parse a resume, compute resume-to-job match scores, analyze
  skill gaps, or recommend top matching roles.
---

# AI Resume Screening & Job Recommendation

Screen candidate resumes against `data/jobs.csv` and generate ranked, explainable job recommendations with skill-gap analysis.

## Skill Structure

- [matching_criteria.md](./references/matching_criteria.md) — Weighted scoring formula, TF-IDF parameters, skill matching rules, experience/education seniority mapping, and match label thresholds.
- [output_format.md](./references/output_format.md) — JSON and Markdown output schemas for matching and recommendation results.
- [resume_matcher.py](./scripts/resume_matcher.py) — Parses a resume, extracts skills, predicts job category, and scores all jobs.
- [job_recommender.py](./scripts/job_recommender.py) — Filters, ranks, and formats top-N job recommendations with explanations and skill gaps.

## Workflow model system

1. **Review scoring rules (when needed)**:
   Read [matching_criteria.md](./references/matching_criteria.md) to verify weights or threshold interpretations.

2. **Match a resume against jobs**:
   Run `resume_matcher.py` from the repository root (or any directory) with the target resume path:
   ```bash
   python agensi_skill/scripts/resume_matcher.py --resume sample_resumes/sample_data_scientist.docx --output match_results.json
   ```

3. **Generate top recommendations and explanations**:
   Run `job_recommender.py` directly on a resume or on the JSON output from step 2:
   ```bash
   python agensi_skill/scripts/job_recommender.py --resume sample_resumes/sample_data_scientist.docx --top-n 5 --format markdown
   ```
   Or from saved match results:
   ```bash
   python agensi_skill/scripts/job_recommender.py --input match_results.json --top-n 5 --format json
   ```

4. **Format and validate output**:
   Compare output fields against [output_format.md](./references/output_format.md) before presenting results to the user.

## Validation

Verify both scripts execute cleanly with zero errors on the repository sample resumes:

```bash
python agensi_skill/scripts/resume_matcher.py --resume sample_resumes/sample_data_scientist.docx --top 3
python agensi_skill/scripts/job_recommender.py --resume sample_resumes/sample_software_engineer.docx --top-n 5 --format markdown
```
