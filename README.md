# CareerBridge AI

![Lint](https://github.com/PrishaMetangale/careerbridge-ai/actions/workflows/ci.yml/badge.svg)

Streamlit app that scores a resume against 9 tech roles, shows which skills are missing compared to live job posts, and makes interview questions for each missing skill.

## How the score works

Each resume gets 6 scores and they're combined with fixed weights (in `config.py`):

| signal | weight | what it is |
|---|---|---|
| skill overlap | 0.30 | skills found in the resume vs the role's skill list |
| SBERT similarity | 0.20 | embedding similarity to live Adzuna job descriptions |
| years of experience | 0.15 | date ranges parsed and merged, capped at 8 years |
| LLM score | 0.15 | Claude reads the resume and rates the fit |
| experience proof | 0.10 | skill mentioned near an action verb ("built", "deployed"...) |
| XGBoost | 0.10 | classifier trained on 500+ real resumes |

Skills are pulled out with regex + an alias list (134 skills).

## Results

XGBoost gets 68.67% on 517 held out real resumes (9 classes). CV is on real resumes only. Two roles (ML Engineer, Cloud Engineer) had very few real resumes so I added synthetic ones for training only, they're flagged in the app and never used for testing.

Confusion matrix and per-class F1 are in the Model tab.

## Other stuff in the app

- score projection: how much the score goes up if you learn each missing skill
- interview questions (easy / medium / hard) for every gap, from the Claude API
- YouTube course links for each gap skill

## Run

```bash
pip install -r requirements.txt
cp .env.example .env   # add ANTHROPIC_API_KEY, ADZUNA_ID, ADZUNA_KEY, YOUTUBE_KEY
streamlit run app.py
```

To retrain:

```bash
python pipelines/scraper.py
python pipelines/skill_extraction.py
python models/train.py
python models/finetune_sbert.py
```

Adzuna's free tier is 250 calls a month, so don't refresh the listings too often.
