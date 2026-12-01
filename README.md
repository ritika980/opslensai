# OpsLens AI

**Intelligent Incident Detection, Prediction & Analysis**

OpsLens AI is a local Streamlit portal for reporting and managing IT incidents.
It uses TF-IDF and supervised scikit-learn models to predict an incident's
category and priority, stores reports in SQLite, and can request an optional
LLM-written triage summary.

> **Training-data note:** `data/incidents.csv` contains 320 synthetic classroom
> examples. The sample records are repetitive and are not real incidents or a
> production-quality training corpus. The performance page calculates metrics
> from held-out predictions on this dataset; these scores should not be treated
> as real-world accuracy guarantees.

## Project structure

```text
OpsLens-AI/
├── app.py                       # Streamlit pages and user workflows
├── requirements.txt             # Python dependencies
├── README.md
├── .env.example                 # Safe template for optional LLM settings
├── .gitignore
├── assets/                      # Optional static assets
├── data/
│   └── incidents.csv            # Synthetic historical training examples
├── database/
│   ├── .gitkeep
│   └── incidents.db             # Created and seeded on first app launch
├── models/                      # Trained Joblib bundles and evaluation output
└── src/
    ├── database.py              # SQLite setup and incident CRUD
    ├── evaluation.py            # Metrics, reports, matrices, and plots
    ├── llm_summary.py           # Optional OpenAI-compatible API integration
    ├── prediction.py            # Load models and classify new reports
    ├── preprocessing.py         # Cleaning, train/test split, TF-IDF
    └── train_model.py           # Train and save category/priority models
```

## Windows setup (VS Code / PowerShell)

Open the `OpsLens-AI` folder in VS Code, then open a PowerShell terminal in
that folder. You can also move there from the workspace parent:

```powershell
cd .\OpsLens-AI
```

1. Install Python 3.10 or later and verify it is available:

   ```powershell
   py --version
   ```

2. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation for this terminal, run:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

   In VS Code, select the interpreter at `.venv\Scripts\python.exe`.

3. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Start the dashboard:

   ```powershell
   streamlit run app.py
   ```

   Streamlit prints a local URL (normally `http://localhost:8501`) and may open
   it in your browser. The SQLite database is created and seeded from the CSV
   the first time the app starts.

## Train the supervised models

Run these commands from the project folder with the virtual environment active:

```powershell
python -m src.train_model
```

The training script cleans the sample data, makes a reproducible stratified
train/test split, fits TF-IDF on training text only, and compares Logistic
Regression, Random Forest, and Multinomial Naive Bayes for both category and
priority. The best model for each task is selected using its measured held-out
accuracy, with weighted F1 as a tie-breaker. It saves loadable bundles under
`models\best_category_model.joblib` and `models\best_priority_model.joblib`.
If those files are missing when a user submits a new report, the app trains
them automatically.

The app's **ML performance** page runs a fuller comparison and shows accuracy,
macro/weighted precision, recall and F1, plus a confusion matrix. To run this
from the terminal and save all evaluation artifacts:

```powershell
python -m src.evaluation
```

The comparison CSV, classification report JSON, confusion-matrix CSV, and
heatmap images are saved under `models\evaluation\`. These files and trained
models are generated locally and are excluded from Git.

## Incident workflows

- **Dashboard:** totals, active/resolved/critical incident counts, category and
  priority distributions, and recent reports are read from SQLite.
- **Report incident:** enter a title, description, reporter, affected system,
  timestamp, and optional details. The trained category and priority models
  classify the report before it is saved.
- **Manage incidents:** search reports, filter by category/priority/status,
  update status, inspect details, and delete records.
- **AI analysis:** optionally send a selected incident to a configured
  OpenAI-compatible chat-completions endpoint for a summary, possible cause,
  troubleshooting steps, and next actions.

## Optional LLM configuration

LLM analysis is optional; the dashboard, database, training, and predictions
work without it. Copy the example file to a local `.env`:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your own API key and, if required, provider model or
OpenAI-compatible endpoint:

```dotenv
LLM_API_KEY=your-provider-key
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1/chat/completions
```

Do not put a real key in `.env.example`, source code, screenshots, or commits.
The key is read by the Python backend and is never displayed in the Streamlit
interface. Incident text is sent to the configured provider only when **Generate
AI analysis** is pressed. If configuration is missing or the API is unavailable,
the app explains the issue and the other features remain usable.

## Tests

Run the automated test suite from the project folder:

```powershell
pytest
```

Tests cover text cleaning, data splitting, training and evaluation artifacts.

## Common troubleshooting

- **`py` or `python` is not recognized:** install Python from python.org, enable
  the PATH option in its installer, restart VS Code, and retry `py --version`.
- **`streamlit` is not recognized:** activate `.venv` and run
  `python -m pip install -r requirements.txt`; then use
  `python -m streamlit run app.py`.
- **PowerShell says script execution is disabled:** use the process-only
  `Set-ExecutionPolicy` command shown in setup; it does not change the machine
  policy.
- **Model training or evaluation fails:** ensure `data\incidents.csv` is
  present, contains `description`, `category`, and `priority` columns, and
  includes enough examples per label. Reinstall dependencies from
  `requirements.txt` if a package import fails.
- **AI analysis says it is not configured:** check `.env` is in the project
  folder, contains `LLM_API_KEY`, and restart Streamlit after editing it.
  Provider network, model, key, or rate-limit errors do not prevent other
  features from working.
- **Reset local demonstration records:** stop Streamlit, remove only
  `database\incidents.db`, and restart. The app will seed it again from the
  synthetic CSV. This permanently deletes locally reported incidents.

## Practical viva: simple Hinglish explanation

1. **Project ka purpose:** OpsLens AI ek incident management portal hai. User
   IT problem report karta hai aur system uski category aur priority predict
   karke record save karta hai.
2. **Data preprocessing:** `preprocessing.py` text ko lowercase karta hai,
   punctuation/extra spaces saaf karta hai, duplicate ya incomplete training
   records hataata hai, phir training aur testing data alag karta hai.
3. **TF-IDF:** Text ko numbers/features mein badalta hai. Vocabulary sirf
   training data se seekhi jaati hai; test data par wahi vectorizer lagta hai,
   taaki test text se training leak na ho.
4. **Supervised ML:** Category ke labels `Network`, `Database`, `Auth`, `UI`
   hain; priority labels `P1` se `P4` hain. Teen classifiers train hote hain:
   Logistic Regression, Random Forest, aur Multinomial Naive Bayes.
5. **Evaluation:** Test set ki actual labels aur model predictions compare
   karke accuracy, macro/weighted precision, recall, F1 aur confusion matrix
   calculate hote hain. Scores code mein hard-code nahi kiye gaye.
6. **SQLite:** Naye incidents aur status changes local `incidents.db` mein
   save hote hain, isliye app band karke kholne par bhi rehte hain.
7. **LLM:** Optional API incident details se possible cause aur troubleshooting
   suggestions likhti hai. Ye suggestions hypotheses hain, confirmed root cause
   nahi. API key `.env` mein rehti hai; bina key ke baaki app chalta hai.
8. **Limitations:** Training examples synthetic aur educational hain. Real
   company incidents par use se pehle representative data, privacy review,
   model validation, aur human review zaroori hai.
