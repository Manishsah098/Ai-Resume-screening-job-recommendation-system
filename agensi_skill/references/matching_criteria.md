# Matching Criteria & Scoring Specification

This reference documents the exact matching, feature extraction, and ranking rules implemented by the AI Resume Screening & Job Recommendation system.

## 1. Overall Weighted Score

Each candidate resume is scored against every job in `data/jobs.csv` on a `0.0` to `100.0` scale:

```text
Final Score = min(100.0, 100 * (
    0.60 * text_similarity
  + 0.25 * skill_score
  + 0.10 * experience_score
  + 0.05 * education_score
))
```

| Component | Weight | Source Module |
|---|---|---|
| Text Similarity | `0.60` | `modules/job_matcher.py` (`TfidfVectorizer` + `cosine_similarity`) |
| Skill Match | `0.25` | `modules/job_matcher.py` (`compute_skill_score`) |
| Experience Match | `0.10` | `modules/job_matcher.py` (`compute_experience_score`) |
| Education Match | `0.05` | `modules/job_matcher.py` (`compute_education_score`) |

## 2. Text Preprocessing & TF-IDF Similarity (60%)

Implemented in `modules/text_preprocessor.py` and `modules/job_matcher.py`:

- **Technical Term Protection**: Multi-character and punctuated terms (`C++`, `C#`, `.NET`, `Node.js`, `Next.js`, `Vue.js`, `React.js`, `Express.js`, `CI/CD`, `TCP/IP`, `Power BI`, `Scikit-learn`, `Machine Learning`, `Deep Learning`, `Natural Language Processing`, `Computer Vision`, `Generative AI`) are mapped to protected tokens prior to punctuation cleanup.
- **Job Corpus Construction**: For each job row, `job_title`, `description`, `required_skills` (repeated twice for higher term weight), and `category` are concatenated and cleaned.
- **Vectorizer Configuration**:
  - `ngram_range=(1, 2)`
  - `max_features=8000`
  - `sublinear_tf=True`
  - `min_df=1`, `max_df=0.95`
  - `analyzer="word"`
- **Similarity Metric**: Cosine similarity between the resume vector and each job vector.

## 3. Skill Extraction & Overlap Score (25%)

Implemented in `modules/skill_extractor.py` and `modules/job_matcher.py`:

- **Dictionary**: Loaded from `data/skills.csv` (with built-in `DEFAULT_SKILLS` fallback across 8 categories: Programming Languages, Web Development, Databases, Machine Learning & AI, Data Science & Analytics, Cloud & DevOps, Tools & Frameworks, Soft Skills).
- **Matching Strategy**:
  1. Word-boundary regex matching against lowercase resume text.
  2. Abbreviation expansion (`ml` -> `Machine Learning`, `dl` -> `Deep Learning`, `nlp` -> `Natural Language Processing`, `k8s` -> `Kubernetes`, `gcp` -> `Google Cloud`, `tf` -> `TensorFlow`, etc.).
- **Job Skill Overlap**: For each comma-separated token in `required_skills`, a match counts if the lowercase skill is in the candidate's extracted skill set or matches via substring containment. Score = `matched_count / total_required` (defaults to `0.5` if `required_skills` is empty).

## 4. Experience Alignment (10%)

Implemented in `modules/job_matcher.py` (`compute_experience_score`):

- If `experience_years_min` cannot be parsed as a float: returns `0.7`.
- If `candidate_years >= required_min`: returns `1.0`.
- If `candidate_years < required_min`:
  - `gap = required_min - candidate_years`
  - `penalty = gap / max(required_min, 1)`
  - Returns `max(0.0, 1.0 - penalty)`.

## 5. Education Seniority Alignment (5%)

Implemented in `modules/job_matcher.py` (`EDU_SENIORITY` & `compute_education_score`):

| Level | Degrees |
|---|---|
| `5` | `PhD`, `Ph.D` |
| `4` | `M.Tech`, `M.E.`, `M.Sc`, `MBA`, `MCA` |
| `3` | `B.Tech`, `B.E.`, `BCA`, `B.Sc`, `BBA` |
| `2` | `Diploma` |
| `1` | `HSC`, `12th` |

Scoring rules:
- Unspecified job requirement: `0.7`
- `candidate_max_level >= job_max_level`: `1.0`
- `candidate_max_level == job_max_level - 1`: `0.7`
- `candidate_max_level == job_max_level - 2`: `0.4`
- Otherwise: `0.2`

## 6. Match Label Thresholds

Implemented in `modules/recommender.py` and `utils/helpers.py`:

| Match Score | Label | Status Color |
|---|---|---|
| `>= 80.0` | `Excellent Match` | `success` |
| `65.0 – 79.99` | `Good Match` | `info` |
| `45.0 – 64.99` | `Moderate Match` | `warning` |
| `< 45.0` | `Partial Match` | `error` |
