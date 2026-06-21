<div align="center">

# HailMary

### AI-Powered Tuberculosis Treatment Monitoring Platform

[![Flutter](https://img.shields.io/badge/Flutter-02569B?logo=flutter&logoColor=white)](https://flutter.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

HailMary combines AI-assisted analysis, patient monitoring, and treatment support to make long-term TB care easier to track.

</div>

> **Research prototype:** HailMary is not a medical device and must not replace professional diagnosis or treatment.

## Project Vision

TB treatment can last for months, making symptom tracking, medication adherence, and regular follow-up difficult. HailMary brings these signals into one mobile platform so patients and care teams can monitor recovery trends more clearly.

## Key Features

- **Chest X-Ray Analysis** — TorchXRayVision-based findings, opacity detection, and Grad-CAM visualization.
- **Cough Monitoring** — recording interface, symptom logging, and recovery trends.
- **SpO₂ Monitoring** — approximate smartphone camera-based oxygen and heart-rate estimation.
- **Treatment Progress Score** — combines imaging, symptoms, reports, and medication adherence.
- **Medical Report Analysis** — extracts TB tests, medications, and health values from PDFs.
- **Medication Tracking** — dose logging, adherence percentage, and missed-dose alerts.
- **Healthcare Assistant** — guided, rule-based symptom support.
- **DOTS Centre Locator** — nearby TB treatment centers with navigation.
- **Dashboard & Alerts** — longitudinal health trends and risk notifications.

## System Architecture

```mermaid
flowchart LR
    A[Flutter App] --> B[FastAPI]
    B --> C[Monitoring Services]
    C --> D[ML Orchestrator]
    D --> E[PyTorch / TorchXRayVision]
    D --> F[PDF & TPS Modules]
    C --> G[(PostgreSQL)]
    E --> H[Grad-CAM Outputs]
```

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | Flutter, Dart, Dio, FL Chart, OpenStreetMap |
| Backend | FastAPI, Python, Pydantic, Uvicorn |
| Machine Learning | PyTorch, TorchXRayVision, OpenCV, NumPy |
| Database | PostgreSQL, SQLAlchemy, Psycopg |
| Documents | pdfplumber, PyPDF2 |
| Infrastructure | Docker Compose |

## AI Methodology

### X-Ray Analysis

Chest X-rays are normalized and processed using a pretrained DenseNet model. TB-compatible findings and OpenCV opacity patterns are combined into an experimental risk score.

### Grad-CAM

Grad-CAM highlights image regions influencing model findings, helping users inspect model attention rather than receiving an unexplained result.

### Treatment Progress Score

| Component | Weight |
|---|---:|
| X-ray score | 45% |
| Symptoms | 20% |
| Medical reports | 20% |
| Adherence risk | 15% |

Missing inputs are automatically excluded and the remaining weights are normalized.

## Workflow

```text
Patient Input → AI Analysis → Health Metrics → TPS → Dashboard & Alerts
```

## Screenshots

| Dashboard | X-Ray Analysis | Cough Monitoring |
|---|---|---|
| ![Dashboard](docs/screenshots/dashboard.svg) | ![X-Ray](docs/screenshots/xray-analysis.svg) | ![Cough](docs/screenshots/cough-analysis.svg) |

## Installation

### Backend

```bash
git clone https://github.com/Sarvxsh555/HailMary-TB-Analysis.git
cd HailMary-TB-Analysis
docker compose up -d postgres

cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn main:app --reload
```

Linux/macOS activation:

```bash
source venv/bin/activate
cp .env.example .env
```

### Flutter App

```bash
cd frontend
flutter pub get
flutter run --dart-define=API_BASE_URL=http://127.0.0.1:8000
```

Use `http://10.0.2.2:8000` for an Android emulator.

### Environment Variables

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | PostgreSQL connection string |
| `CORS_ORIGINS` | Comma-separated browser origins |
| `API_BASE_URL` | Flutter backend URL via `--dart-define` |

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ml/analyze` | Analyze a chest X-ray |
| `POST` | `/ml/vitals` | Estimate heart rate and SpO₂ |
| `POST` | `/ml/orchestrate` | Run the multimodal analysis pipeline |
| `GET` | `/dashboard/{patient_id}` | Retrieve monitoring data |
| `POST` | `/upload/{patient_id}` | Upload X-ray, reports, and symptoms |
| `POST` | `/spo2` | Store an SpO₂ reading |
| `GET/POST` | `/patients/{id}/medicines` | Manage medication records |
| `POST` | `/medicines/{id}/logs` | Record medication adherence |
| `GET` | `/records` | Retrieve health records |
| `GET/POST` | `/emergency` | Manage emergency events |

Full interactive documentation: `http://localhost:8000/docs`

## Repository Structure

```text
backend/       FastAPI, services, database models
frontend/      Flutter mobile application
mltb-main/     ML modules and research prototypes
docs/          Architecture and screenshot assets
```

## Future Enhancements

- Validated cough-audio model
- Authentication and role-based access
- Cloud deployment and encrypted storage
- EHR integration
- Multi-language support
- Model calibration and clinical evaluation

## Impact

HailMary demonstrates how explainable AI, daily monitoring, and patient engagement can reduce information gaps during TB treatment while keeping healthcare professionals at the center of clinical decisions.

## Contributors

Created by [Sarvxsh555](https://github.com/Sarvxsh555). Contributions are welcome through [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Licensed under the [MIT License](LICENSE).
