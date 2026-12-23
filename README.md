# 🧠 Mental Health Signal: Student Mental Health Score Prediction

> An end-to-end machine learning app that estimates a student's mental health score from screen time, sleep, study, activity and stress.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)
![Frontend](https://img.shields.io/badge/Frontend-HTML_CSS_JS-E34F26?logo=html5&logoColor=white)

> **⚠️ Not a medical tool.** This is an educational project. The score is a statistical estimate from survey-style data, not a diagnosis. If you are struggling, please talk to someone you trust or a qualified professional.

dataset: https://www.kaggle.com/datasets/shivasingh4945/student-social-media-and-mental-health-impact

## Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [User flow](#user-flow)
- [Machine learning pipeline](#machine-learning-pipeline)
- [Request sequence](#request-sequence)
- [Dataset](#dataset)
- [Model results](#model-results)
- [Tech stack and why](#tech-stack-and-why)
- [Design decisions](#design-decisions)
- [Getting started](#getting-started)
- [API reference](#api-reference)
- [Deployment](#deployment)
- [Project structure](#project-structure)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)

## Overview

**Problem:** given a student's daily habits, predict `Mental_Health_Score`, a number that runs from 3.6 to 9.4 in this dataset. Because the target is a number, this is a **regression** problem.

The project covers the full path from data to a working app:

1. A notebook explores the data, trains three models and saves one pipeline.
2. A FastAPI service loads the pipeline and validates every request.
3. A web page collects the inputs and shows the score on a gauge.

| Score | Label shown |
|---|---|
| Below 4 | Signal: strained |
| 4 to below 7 | Signal: balanced |
| 7 and above | Signal: strong |

These bands are display choices in `script.js`, not clinical thresholds.

## Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline: training"]
        CSV[("Student dataset<br/>5,000 rows")]
        NB["ML_Project.ipynb<br/>explore, clean, train, compare"]
        PKL["Mental_Health_Model.pkl<br/>preprocessing and model"]
        CSV --> NB --> PKL
    end

    subgraph Online["Online: prediction"]
        UI["Web page<br/>index.html, style.css, script.js"]
        API["FastAPI<br/>main.py"]
        VAL["Pydantic<br/>StudentData schema"]
        MODEL["Loaded pipeline"]
        UI -->|"POST /predict"| API
        API --> VAL --> MODEL
        MODEL -->|"score"| API
        API -->|"JSON"| UI
    end

    PKL -.->|"loaded once at startup"| MODEL
```

The frontend and API are separate, so each can be hosted on its own. Nothing the user enters is stored by this code.

## User flow

```mermaid
flowchart TD
    A([Open the page]) --> B["Enter profile, digital habits,<br/>lifestyle and stress level"]
    B --> C["Click Read my signal"]
    C --> D{"Inputs valid?"}
    D -->|"No"| E["See errors beside the fields"]
    E --> B
    D -->|"Yes"| F["Loading state"]
    F --> G{"API responded with a score?"}
    G -->|"No"| H["See an error message"]
    H --> B
    G -->|"Yes"| I["See score, gauge and short message"]
    I --> J["Run another read"]
    J --> B
```

## Machine learning pipeline

```mermaid
flowchart TD
    A["Raw data"] --> B["Clean<br/>drop 2 duplicates, set 10 negative<br/>activity values to 0"]
    B --> C["Group countries<br/>10 groups from 111 values"]
    C --> D["Train / test split<br/>70 / 30"]
    D --> P1["Study hours<br/>log1p, then scale"]
    D --> P2["Other numeric columns<br/>scale"]
    D --> P3["Stress level<br/>ordinal encode"]
    D --> P4["Other categories<br/>one-hot encode"]
    P1 --> M["Train and compare<br/>Linear Regression, Random Forest,<br/>tuned Random Forest"]
    P2 --> M
    P3 --> M
    P4 --> M
    M --> S["Save the default Random Forest<br/>as one pipeline"]
```

## Request sequence

```mermaid
sequenceDiagram
    actor U as Student
    participant UI as Web page
    participant API as FastAPI
    participant V as Pydantic
    participant M as Pipeline

    U->>UI: Fill in and submit the form
    UI->>UI: Check required fields and ranges
    UI->>API: POST /predict
    API->>V: Validate types, ranges and categories
    alt Invalid input
        V-->>UI: 422 with field details
        UI-->>U: Mark the fields
    else Valid input
        V->>API: StudentData
        API->>API: Group the country
        API->>M: predict()
        M->>M: Scale, encode, run 100 trees
        M-->>API: Score
        API-->>UI: Score rounded to 2 decimals
        UI-->>U: Show the gauge
    end
```

## Dataset

`Student Social Media And Mental Health Impact.csv` has 5,000 rows and 13 columns, with no missing values.

| Feature | Type | Values |
|---|---|---|
| `Age` | Number | 18 to 24 |
| `Gender` | Category | Male, Female |
| `Country` | Category | 111 values, grouped into 10 |
| `Academic_Level` | Category | High School, Undergraduate, Graduate |
| `Most_Used_Platform` | Category | 12 platforms |
| `Purpose_Of_Use` | Category | Networking, Education, Entertainment, News |
| `Avg_Daily_Usage_Hours` | Number | 1.0 to 8.8 |
| `Daily_Unlocks` | Number | 62 to 273 |
| `Study_Hours` | Number | 0.3 to 8.3 |
| `Physical_Activity_Hours` | Number | Contains 10 invalid negatives |
| `Sleep_Hours_Per_Night` | Number | Hours |
| `Stress_Level` | Ordered category | Low, Medium, High, Very High |
| **`Mental_Health_Score`** | **Target** | **3.6 to 9.4, mean 6.23** |

**What the data shows**

| Feature | Correlation with score |
|---|:---:|
| Daily usage hours | −0.82 |
| Daily unlocks | −0.79 |
| Sleep hours | +0.77 |
| Study hours | +0.75 |
| Physical activity | +0.52 |
| Age | +0.10 |

The average score falls at each stress level: Low 7.84, Medium 7.14, High 6.03, Very High 5.05. These are associations. They do not show that one thing causes another.

## Model results

Measured on the 30% test set (1,500 rows, `random_state=42`):

| Model | Test R² | Train R² | MAE | RMSE |
|---|:---:|:---:|:---:|:---:|
| Linear Regression | 0.740 | 0.724 | 0.536 | 0.676 |
| **Random Forest (default), chosen** | **0.878** | 0.981 | **0.347** | **0.463** |
| Random Forest (tuned) | 0.865 | 0.955 | 0.369 | 0.487 |

- **MAE of 0.347** means predictions are off by about a third of a point on average. Always guessing the mean would be off by 1.115.
- **The default forest beat the tuned one.** The search capped tree depth at 15, which reduced overfitting slightly but also lowered test accuracy.
- **Daily usage hours dominate**, with about 72% of the tuned forest's feature importance, followed by sleep at about 10%. Usage, unlocks, sleep and study are strongly related, so importance may be shared unevenly between them.

> **Read these scores with care.** Many rows describe near-identical students: only 1,104 distinct profiles exist across 4,998 rows. When cross-validation keeps matching profiles together, the default forest's R² drops from **0.88 to 0.76** and its MAE rises from 0.32 to 0.48. That is a fairer guide to performance on new students.

## Tech stack and why

| Technology | Role | Why it fits | Alternative and trade-off |
|---|---|---|---|
| **scikit-learn** | Preprocessing and models | `Pipeline` keeps preprocessing and model together; strong for small tabular data | XGBoost or LightGBM may score higher but add a dependency; deep learning rarely pays off with 5,000 rows |
| **Random Forest** | Final model | Captures non-linear patterns and beat the linear baseline | Linear Regression is smaller and easier to explain, but less accurate here |
| **pandas / NumPy** | Data handling | Standard tools that work directly with scikit-learn | Polars is faster, but speed is not an issue at this size |
| **Matplotlib / Seaborn** | Exploration | Quick statistical plots in a notebook | Plotly adds interactivity that this analysis does not need |
| **FastAPI** | Prediction API | Typed requests, automatic validation and docs at `/docs` | Flask needs extra validation code; Streamlit is quicker but ties the UI to Python |
| **Pydantic** | Input contract | Rejects bad values before they reach the model | Manual checks are easy to miss and repeat |
| **joblib** | Saving the model | Handles large NumPy arrays well | ONNX is more portable but needs conversion |
| **HTML / CSS / JS** | Frontend | One form needs no framework or build step | React helps when there are more pages and state |
| **Render** | API hosting | Deploys a Python service from a GitHub repo | A container on another host gives more control with more setup |

## Design decisions

**1. Save the whole pipeline, not just the model.** The API sends raw values and the pipeline applies the same scaling and encoding used in training. This avoids training and serving drifting apart.

**2. Split before fitting the preprocessing.** Scalers and encoders learn only from training rows, so test data does not leak into them.

**3. Encode stress as ordered.** Low < Medium < High < Very High has a real order. Platform and gender do not, so they are one-hot encoded.

**4. Group rare countries.** One-hot encoding 111 countries would add many near-empty columns. Nine countries keep their own category and the rest become `Other`.

**5. Correct bad values instead of deleting rows.** Ten negative activity values are set to 0, because the rest of each row is still useful.

**6. Start with a simple baseline.** Linear Regression shows how much the Random Forest actually adds.

**7. Validate twice.** The browser gives quick feedback. The API checks again because it can be called without the page.

**8. Load the model once.** It is read at startup, not on every request, which keeps predictions fast.

## Getting started

### 1. Clone and install

Python 3.12 is recommended, as used in the notebook.

```bash
git clone https://github.com/ManishaxKumari/mental-health-prediction-score-model.git
cd mental-health-prediction-score-model
python -m venv venv
```

```bash
source venv/bin/activate        # macOS / Linux
venv\Scripts\Activate.ps1       # Windows PowerShell
```

```bash
pip install -r requirements.txt
```

> All versions are pinned. The model was saved with scikit-learn 1.9.0 and fails to load in other versions, so keep that pin. The notebook also needs `matplotlib` and `seaborn`.

### 2. Run the app

```bash
uvicorn main:app --port 2200 --reload
```

The API also serves the web page. Open <http://127.0.0.1:2200> for the app and <http://127.0.0.1:2200/docs> for the interactive API docs.

### 3. Serve the page separately (optional)

`script.js` picks the API automatically: the same server when the page comes from FastAPI, `http://127.0.0.1:2200` when opened as a file or from another local server, and the hosted Render API from any other host. Set `window.API_BASE` before `script.js` loads to override it.

### 4. Retrain (optional)

```bash
pip install notebook
jupyter notebook ML_Project.ipynb
```

Run all cells except the final `pip install` cell. This overwrites `Mental_Health_Model.pkl`.

## API reference

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Web page |
| `GET` | `/health` | Health check |
| `POST` | `/predict` | Predict a score |
| `GET` | `/docs` | Interactive documentation |

| Field | Type | Rule |
|---|---|---|
| `age` | integer | 10 to 100 |
| `gender` | string | `Male`, `Female` |
| `country` | string | Any; unlisted countries become `Other` |
| `academic_level` | string | `High School`, `Undergraduate`, `Graduate` |
| `most_used_platform` | string | `Facebook`, `LinkedIn`, `Instagram`, `Snapchat`, `Twitter`, `YouTube`, `TikTok`, `LINE`, `KakaoTalk`, `VKontakte`, `WhatsApp`, `WeChat` |
| `purpose_of_use` | string | `Networking`, `Education`, `Entertainment`, `News` |
| `avg_daily_usage_hours` | number | 0 to 24 |
| `daily_unlocks` | integer | 0 to 2000 |
| `study_hours` | number | 0 to 24 |
| `physical_activity_hours` | number | 0 to 24 |
| `sleep_hours_per_night` | number | 0 to 24 |
| `stress_level` | string | `Low`, `Medium`, `High`, `Very High` |

All fields are required, and text values are case-sensitive.

```bash
curl -X POST http://127.0.0.1:2200/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 21,
    "gender": "Male",
    "country": "India",
    "academic_level": "Undergraduate",
    "most_used_platform": "Instagram",
    "purpose_of_use": "Entertainment",
    "avg_daily_usage_hours": 4.5,
    "daily_unlocks": 150,
    "study_hours": 3.5,
    "physical_activity_hours": 1.5,
    "sleep_hours_per_night": 7,
    "stress_level": "Medium"
  }'
```

```json
{ "predicted_mental_health_score": 6.0 }
```

Invalid input returns `422` with the field name and reason. If usage, study, activity and sleep hours add up to more than 24, the API returns `400`.

Country matching ignores case and accepts common names such as `United States` or `United Kingdom`.

## Deployment

**Render (API and page together).** `render.yaml` describes the service. In Render, choose **New → Blueprint**, pick this repository, and apply. Or create a Web Service by hand:

| Setting | Value |
|---|---|
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn main:app --host 0.0.0.0 --port $PORT` |
| Health check path | `/health` |
| `PYTHON_VERSION` | `3.12.4` |

On a free plan, the first request after an idle period may take up to a minute.

**Frontend elsewhere (optional):** host `index.html`, `style.css` and `script.js` on any static host. They call the Render API by default.

## Project structure

```text
mental-health-prediction-score-model/
├── ML_Project.ipynb              # Exploration, training, evaluation
├── Student Social Media And Mental Health Impact.csv
├── Mental_Health_Model.pkl       # Saved pipeline
├── main.py                       # FastAPI service
├── index.html                    # Web page
├── style.css                     # Styling
├── script.js                     # Validation, API call, gauge
├── ML Project.html               # Project build checklist
├── settings.json                 # Editor setting
├── render.yaml                   # Render deploy blueprint
└── requirements.txt
```

## Known limitations

**Model and data**
- The data covers ages 18 to 24, but the API accepts 10 to 100. Predictions outside the training range are unreliable.
- Near-duplicate student profiles make the test scores optimistic, as explained in [Model results](#model-results).
- The repository does not document where the data came from or how the score was measured.
- There is no fairness check across gender or country.
- The score has no confidence range.

**Application**
- CORS allows every origin, and there is no rate limiting.
- There are no automated tests.

## Roadmap

- [x] Pin all dependency versions
- [x] Fix the panel and error-label display bugs
- [ ] Limit inputs to the training range, or warn outside it
- [ ] Evaluate with grouped cross-validation
- [ ] Explain each prediction with SHAP
- [ ] Try gradient boosting
- [x] Add a `/health` route
- [ ] Add API tests
- [ ] Document the data source
