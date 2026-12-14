"""
Skill Script: Job Recommender
Generates ranked, explainable job recommendations with matched/missing skills
either directly from a resume file or from resume_matcher.py JSON output.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Resolve project root (<repo>/agensi_skill/scripts/job_recommender.py -> <repo>)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agensi_skill.scripts.resume_matcher import match_resume
from modules.recommender import Recommender


def build_recommendations(
    match_data: Dict[str, Any],
    top_n: int = 5,
    category: Optional[str] = None,
    min_score: float = 0.0,
) -> Dict[str, Any]:
    """Filter, rank, and explain top job recommendations from match_resume output."""
    candidate = match_data.get("candidate", {})
    flat_skills: List[str] = match_data.get("skills", {}).get("flat", [])
    matched_jobs: List[Dict[str, Any]] = match_data.get("matched_jobs", [])
    experience_years: float = float(candidate.get("experience_years", 0.0))

    filtered = [
        job
        for job in matched_jobs
        if (not category or job.get("category", "").lower() == category.lower())
        and float(job.get("match_score", 0.0)) >= min_score
    ]

    recommender = Recommender()
    top_jobs = recommender.get_top_recommendations(filtered, top_n=top_n)

    recommendations = []
    for rank, job in enumerate(top_jobs, start=1):
        explanation = recommender.generate_explanation(job, flat_skills, experience_years)
        recommendations.append({
            "rank": rank,
            "job_id": job.get("job_id"),
            "job_title": job.get("job_title"),
            "company": job.get("company"),
            "location": job.get("location"),
            "category": job.get("category"),
            "experience_level": job.get("experience_level"),
            "match_score": job.get("match_score"),
            "match_label": explanation["match_label"],
            "score_breakdown": {
                "text_similarity": job.get("text_similarity"),
                "skill_score": job.get("skill_score"),
                "experience_score": job.get("experience_score"),
                "education_score": job.get("education_score"),
            },
            "skill_coverage": explanation["skill_coverage"],
            "matched_skills": explanation["matched_skills"],
            "missing_skills": explanation["missing_skills"],
            "reasons": explanation["reasons"],
            "improvements": explanation["improvements"],
        })

    return {
        "candidate_name": candidate.get("candidate_name", "Candidate"),
        "experience_years": experience_years,
        "education": candidate.get("education", {}).get("degree_summary", "N/A"),
        "skills_detected": match_data.get("skills", {}).get("total_count", len(flat_skills)),
        "predicted_category": match_data.get("classification", {}).get("predicted_category"),
        "filters": {
            "category": category,
            "min_score": min_score,
            "top_n": top_n,
        },
        "recommendations": recommendations,
    }


def format_markdown(report: Dict[str, Any]) -> str:
    """Render recommendation report as Markdown."""
    lines = [
        f"# Job Recommendations for {report['candidate_name']}",
        "",
        (
            f"- **Experience:** {report['experience_years']:.1f} yrs | "
            f"**Education:** {report['education']} | "
            f"**Skills Detected:** {report['skills_detected']}"
        ),
    ]
    if report.get("predicted_category"):
        lines.append(f"- **ML Predicted Domain:** {report['predicted_category']}")

    recs = report.get("recommendations", [])
    if not recs:
        lines.extend(["", "No matching jobs met the specified filter criteria."])
        return "\n".join(lines)

    lines.extend([
        "",
        "| Rank | Job Title | Company | Category | Match Score | Label | Skill Coverage |",
        "|---:|---|---|---|---:|---|---|",
    ])
    for rec in recs:
        lines.append(
            f"| {rec['rank']} | {rec['job_title']} | {rec['company']} | "
            f"{rec['category']} | {rec['match_score']:.2f}% | {rec['match_label']} | "
            f"{rec['skill_coverage']} |"
        )

    for rec in recs:
        matched = ", ".join(rec["matched_skills"]) if rec["matched_skills"] else "None"
        missing = ", ".join(rec["missing_skills"]) if rec["missing_skills"] else "None"
        lines.extend([
            "",
            f"## #{rec['rank']} {rec['job_title']} — {rec['company']} ({rec['match_score']:.2f}%)",
            f"- **Location:** {rec['location']} | **Level:** {rec['experience_level']} | **Assessment:** {rec['match_label']}",
            f"- **Matched Skills:** {matched}",
            f"- **Missing Skills:** {missing}",
        ])
        if rec["reasons"]:
            lines.append("- **Match Reasons:** " + "; ".join(rec["reasons"]))
        if rec["improvements"]:
            lines.append("- **Suggested Improvements:** " + "; ".join(rec["improvements"]))

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate ranked, explainable job recommendations for a resume."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--resume", help="Path to resume file (PDF, DOCX, TXT).")
    source.add_argument("--input", help="Path to JSON output generated by resume_matcher.py.")

    parser.add_argument("--jobs", default=None, help="Optional path to jobs CSV (used with --resume).")
    parser.add_argument("--skills", default=None, help="Optional path to skills CSV (used with --resume).")
    parser.add_argument("--top-n", type=int, default=5, help="Number of recommendations (default: 5).")
    parser.add_argument("--category", default=None, help="Optional job category filter.")
    parser.add_argument("--min-score", type=float, default=0.0, help="Minimum match score threshold (0-100).")
    parser.add_argument(
        "--format",
        choices=["json", "markdown"],
        default="json",
        help="Output format (default: json).",
    )
    parser.add_argument("--output", default=None, help="Optional output file path.")

    args = parser.parse_args()

    if args.input:
        match_data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    else:
        match_data = match_resume(
            resume_path=args.resume,
            jobs_csv=args.jobs,
            skills_csv=args.skills,
        )

    report = build_recommendations(
        match_data=match_data,
        top_n=args.top_n,
        category=args.category,
        min_score=args.min_score,
    )

    rendered = (
        format_markdown(report)
        if args.format == "markdown"
        else json.dumps(report, indent=2)
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"Wrote recommendations to {out_path}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
