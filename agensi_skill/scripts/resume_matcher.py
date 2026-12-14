"""
Skill Script: Resume Matcher
Parses a resume (PDF, DOCX, or TXT), extracts skills, optionally predicts job
domain via the ML classifier, and computes weighted match scores against jobs.csv.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# Resolve project root (<repo>/agensi_skill/scripts/resume_matcher.py -> <repo>)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.classifier import JobClassifier
from modules.job_matcher import JobMatcher
from modules.resume_parser import ResumeParser
from modules.skill_extractor import SkillExtractor
from utils.helpers import load_jobs_dataframe


def match_resume(
    resume_path: str,
    jobs_csv: Optional[str] = None,
    skills_csv: Optional[str] = None,
    model_path: Optional[str] = None,
    top_n: Optional[int] = None,
) -> Dict[str, Any]:
    """Run resume parsing, skill extraction, classification, and job matching."""
    resolved_resume = Path(resume_path)
    if not resolved_resume.is_file():
        raise FileNotFoundError(f"Resume file not found: {resume_path}")

    jobs_path = Path(jobs_csv) if jobs_csv else PROJECT_ROOT / "data" / "jobs.csv"
    skills_path = Path(skills_csv) if skills_csv else PROJECT_ROOT / "data" / "skills.csv"
    classifier_path = Path(model_path) if model_path else PROJECT_ROOT / "models" / "job_classifier.pkl"

    parsed = ResumeParser.parse_resume(str(resolved_resume), resolved_resume.name)
    if not parsed.get("success"):
        raise RuntimeError(parsed.get("error", "Failed to parse resume."))

    extractor = SkillExtractor(str(skills_path) if skills_path.is_file() else None)
    skills_by_cat = extractor.extract_skills(parsed["raw_text"])
    flat_skills = extractor.get_flat_skills(parsed["raw_text"])

    jobs_df = load_jobs_dataframe(str(jobs_path))
    matcher = JobMatcher()
    matched_jobs = matcher.match_resume_to_jobs(
        resume_text=parsed["raw_text"],
        resume_skills=flat_skills,
        candidate_experience_years=parsed["experience_years"],
        candidate_degrees=parsed["education"]["degrees"],
        jobs_df=jobs_df,
    )

    classifier = JobClassifier(str(classifier_path) if classifier_path.is_file() else None)
    if not classifier.is_trained:
        classifier.train(jobs_df)
    classification = classifier.predict(parsed["raw_text"])

    output_jobs = matched_jobs[:top_n] if top_n and top_n > 0 else matched_jobs

    return {
        "candidate": {
            "filename": parsed["filename"],
            "candidate_name": parsed["candidate_name"],
            "email": parsed["email"],
            "phone": parsed["phone"],
            "location": parsed["location"],
            "experience_years": parsed["experience_years"],
            "project_count": parsed["project_count"],
            "education": parsed["education"],
            "certifications": parsed["certifications"],
        },
        "skills": {
            "total_count": len(flat_skills),
            "flat": flat_skills,
            "by_category": skills_by_cat,
        },
        "classification": {
            "predicted_category": classification.get("predicted_category"),
            "confidence": classification.get("confidence", 0.0),
            "all_probabilities": classification.get("all_probabilities", {}),
        },
        "total_jobs_evaluated": len(matched_jobs),
        "matched_jobs": output_jobs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Parse a resume and compute weighted match scores against job listings."
    )
    parser.add_argument("--resume", required=True, help="Path to resume file (PDF, DOCX, TXT).")
    parser.add_argument("--jobs", default=None, help="Optional path to jobs CSV (default: data/jobs.csv).")
    parser.add_argument("--skills", default=None, help="Optional path to skills CSV (default: data/skills.csv).")
    parser.add_argument("--model", default=None, help="Optional path to classifier pickle.")
    parser.add_argument("--top", type=int, default=None, help="Optional limit on matched jobs returned.")
    parser.add_argument("--output", default=None, help="Optional file path to write JSON output.")

    args = parser.parse_args()
    result = match_resume(
        resume_path=args.resume,
        jobs_csv=args.jobs,
        skills_csv=args.skills,
        model_path=args.model,
        top_n=args.top,
    )

    payload = json.dumps(result, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
        print(f"Wrote match results to {out_path}")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
