# Output Format Specification

This reference defines the structured output formats produced by `scripts/resume_matcher.py` and `scripts/job_recommender.py`.

## 1. `resume_matcher.py` JSON Output

Running `resume_matcher.py` emits a JSON object with the candidate profile, extracted skills, optional ML domain prediction, and sorted job match scores:

```json
{
  "candidate": {
    "filename": "sample_data_scientist.docx",
    "candidate_name": "Alex Rivera",
    "email": "alex.rivera@example.com",
    "phone": "+1-555-0192",
    "location": "Bengaluru",
    "experience_years": 3.0,
    "project_count": 3,
    "education": {
      "degrees": ["M.TECH", "B.TECH"],
      "degree_summary": "M.TECH, B.TECH",
      "branch": "Data Science",
      "graduation_year": "2022"
    },
    "certifications": []
  },
  "skills": {
    "total_count": 14,
    "flat": ["Python", "SQL", "Machine Learning", "Scikit-learn", "PyTorch"],
    "by_category": {
      "Programming Languages": ["Python"],
      "Databases": ["SQL"],
      "Machine Learning & AI": ["Machine Learning", "Scikit-learn", "PyTorch"]
    }
  },
  "classification": {
    "predicted_category": "Data Science & AI",
    "confidence": 82.45,
    "all_probabilities": {
      "Data Science & AI": 82.45,
      "Software Engineering": 10.12
    }
  },
  "total_jobs_evaluated": 35,
  "matched_jobs": [
    {
      "job_id": "JOB003",
      "job_title": "Data Scientist",
      "company": "InsightSphere Analytics",
      "location": "Mumbai",
      "category": "Data Science & AI",
      "experience_level": "Mid-Senior",
      "education_required": "B.Tech / M.Sc / M.Tech in Statistics / CS",
      "required_skills": "Python, R, Machine Learning, Deep Learning, Pandas, NumPy, Statistics, SQL, Tableau, Matplotlib",
      "description": "...",
      "match_score": 76.42,
      "text_similarity": 68.15,
      "skill_score": 80.0,
      "experience_score": 100.0,
      "education_score": 100.0
    }
  ]
}
```

## 2. `job_recommender.py` JSON Output

Running `job_recommender.py --format json` produces a ranked recommendation report:

```json
{
  "candidate_name": "Alex Rivera",
  "experience_years": 3.0,
  "education": "BACHELOR OF TECHNOLOGY, MASTER OF SCIENCE",
  "skills_detected": 26,
  "predicted_category": "Data Science & AI",
  "filters": {
    "category": null,
    "min_score": 0.0,
    "top_n": 5
  },
  "recommendations": [
    {
      "rank": 1,
      "job_id": "JOB003",
      "job_title": "Data Scientist",
      "company": "InsightSphere Analytics",
      "location": "Mumbai",
      "category": "Data Science & AI",
      "experience_level": "Mid-Senior",
      "match_score": 76.42,
      "match_label": "Good Match",
      "score_breakdown": {
        "text_similarity": 68.15,
        "skill_score": 80.0,
        "experience_score": 100.0,
        "education_score": 100.0
      },
      "skill_coverage": "8/10",
      "matched_skills": ["Python", "Machine Learning", "Pandas", "NumPy"],
      "missing_skills": ["R", "Tableau"],
      "reasons": [
        "[Good Match] Good content similarity (68%) with job description",
        "[Skill Match] 'Python' requirement satisfied"
      ],
      "improvements": [
        "Learn 'R' to strengthen this application",
        "Learn 'Tableau' to strengthen this application"
      ]
    }
  ]
}
```

## 3. `job_recommender.py` Markdown Output

Running `job_recommender.py --format markdown` renders a human-readable summary containing:

- Candidate header (Name, Experience, Education, Detected Skills count)
- Ranked summary table (`Rank`, `Job Title`, `Company`, `Category`, `Match Score`, `Label`, `Skill Coverage`)
- Per-role breakdown with matched skills, missing skills, key match reasons, and improvement recommendations.
