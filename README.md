# Hyper-Local AI Weather Nowcasting & Urban Flood Warning System

> A serverless MLOps pipeline on AWS that forecasts the next 1, 3 and 6 hours of rainfall for Khlong Nueng (Pathum Thani, Thailand) with XGBoost, checks each forecast against real-time soil moisture through a 4-Tier Adaptive Alert Logic, and sends flood warnings to LINE and a web dashboard, for under \$0.50 a month.

**[Full report (PDF)](docs/Final_Report.pdf)** · **[Presentation slides (PDF)](docs/Presentation_Slides.pdf)**

## Overview

Flash floods around Khlong Nueng and the Rangsit university zone come from short, intense downpours that overwhelm local drainage within hours. Public forecasts are computed on grids of roughly 11 × 11 km and give regional rain probabilities, not street-level flood risk for the next few hours. Warnings that depend on human judgement can also be dismissed or delayed, the failure the report highlights in the Hat Yai floods.

This project automates the whole chain. Every hour, AWS Lambda pulls weather data for the target area and four surrounding provinces, an XGBoost model forecasts rainfall for the next 1, 3 and 6 hours, and a deterministic 4-tier rule layer combines the forecast with soil moisture to decide whether to send a LINE alert. Training runs offline and only the serialized model goes to the cloud, which keeps the system inside the \$50 AWS Academy Learner Lab budget.

The contribution is the engineering: an end-to-end, cost-constrained MLOps pipeline that makes an ML forecast usable for municipal flood warning. It is not a new meteorological model.

**At a glance**

- **Where:** Khlong Nueng / Rangsit, Pathum Thani, Thailand
- **Forecast:** XGBoost rainfall nowcast for the next 1, 3 and 6 hours, refreshed hourly
- **Accuracy:** RMSE 0.8331 mm and MAE 0.2355 mm on 5-fold walk-forward validation, best of four models
- **Alerts:** 4-Tier Adaptive Alert Logic (predicted rain × soil moisture), calibrated on 9 documented events, delivered to LINE and a web dashboard
- **Cloud:** 3 AWS Lambda functions on EventBridge schedules, S3, DynamoDB, ECR, API Gateway, CloudWatch, SNS
- **MLOps:** offline training tracked in MLflow, S3 model registry, GitHub Actions CI/CD, CloudFormation IaC, daily drift check
- **Cost:** under \$0.50 per month, about 1% of the \$50 Learner Lab budget

![System architecture](assets/architecture.png)

*End-to-end architecture. EventBridge drives three Lambda functions (ingestion, prediction, monitoring); S3 and DynamoDB hold raw data, the model and the latest features; GitHub Actions ships the inference container to ECR; CloudWatch and SNS handle incident response; LINE and an S3-hosted dashboard deliver forecasts and alerts.*

## Architecture

### Schedule

```text
hourly, minute 0    EventBridge → Flood_Data_Ingestion
                    Open-Meteo ×6 (5 nodes + soil) → raw JSON to S3, feature row to DynamoDB
hourly, minute 5    EventBridge → FloodPredictionFunction
                    XGBoost (1 / 3 / 6 h) → 4-Tier Alert Logic → LINE + dashboard API
daily, 01:00 UTC    EventBridge → flood-monitoring-job
                    last 7 days: MAE vs. Open-Meteo ground truth → LINE alert if > 2.0 mm
```

### Lambda functions

| Function | Package | Trigger | What it does |
|---|---|---|---|
| `Flood_Data_Ingestion` | zip | EventBridge `Hourly-Weather-Sync-Rule`, `cron(0 * * * ? *)` | Sends six parallel requests to Open-Meteo, aligns the payloads on ISO 8601 timestamps (UTC+7), fills gaps, derives wind vectors, archives raw JSON in S3 and upserts the latest feature row in DynamoDB |
| `FloodPredictionFunction` | container image (ECR) | EventBridge `Trigger-Flood-Prediction`, `cron(5 * * * ? *)`, plus API Gateway | Reads the latest feature row, predicts rainfall for 1, 3 and 6 hours ahead, applies the 4-tier logic, posts to LINE and serves the dashboard |
| `flood-monitoring-job` | container image (ECR) | EventBridge `Daily-Flood-Monitor-Rule`, `cron(0 1 * * ? *)` | Re-predicts the last 7 days, compares them with actual Open-Meteo rainfall and alerts the team on LINE when MAE exceeds 2.0 mm |

### Storage and serving

All resources run in `us-east-1`.

| Service | Name | Role |
|---|---|---|
| S3 | `flood-storage-st125894` | Raw data lake: hourly JSON payloads under `raw_data/YYYY/MM/DD/` |
| S3 | `flood-alert-model-st125894` | Model registry: `xgboost_rain_model.pkl` |
| S3 | `flood-alert-dashboard-st125894` | Static website hosting for the dashboard |
| DynamoDB | `WeatherTelemetry` (partition key `node_id`, sort key `timestamp`, on-demand) | Low-latency feature store, one `master_grid` row per hour |
| ECR | `flood-model-repo` | Inference image (414.47 MB with XGBoost and its dependencies) |
| API Gateway | `FloodPredictionFunction-API` (HTTP API, CORS) | Connects the dashboard to the prediction Lambda |
| CloudWatch | `Flood-MLOps-Dashboard`, alarm `MLOPs-Flood-System-Alert` | Invocations, duration and errors; alarm on `Errors >= 1` |
| SNS | `Flood-System-Alert` | Emails the engineering team when the alarm fires |

### Design decisions

- **Serverless-first.** No EC2 instances or SageMaker endpoints. Every component scales to zero between hourly runs.
- **No AWS Glue.** The data is hourly and small, so it is transformed in memory inside the ingestion Lambda.
- **DynamoDB as the feature store.** One `master_grid` row per hour connects the ingestion and prediction functions without a managed feature-store service.
- **Container Lambda for inference.** XGBoost and its numerical libraries exceed Lambda's 250 MB unzipped limit for zip packages, so the inference code and model ship as a Docker image in ECR.
- **Training decoupled from serving.** Training, tuning and experiment tracking (MLflow) run locally. Only the `.pkl` artifact is uploaded.
- **One data provider for training and serving.** Historical and live data both come from Open-Meteo, which avoids a distribution shift between training and production.
- **Separate alert channels.** Flood warnings go to users through the LINE bot, drift alerts go to the engineering team on LINE, and pipeline failures go to email through CloudWatch and SNS.

## Data

- **Source:** [Open-Meteo](https://open-meteo.com/). The historical archive API provides five years of hourly data (2021–2025) for training; the live API feeds hourly inference.
- **Weather variables:** rainfall, temperature, relative humidity, surface pressure, cloud cover, wind speed and wind direction.
- **"Cross-Provincial Radar":** the same variables are pulled for the target area and four neighbouring provinces, so the model can see storms before they arrive.

| Node | Direction | Feature suffix |
|---|---|---|
| Khlong Nueng, Pathum Thani (target) | – | `_pathum` |
| Ayutthaya | North | `_ayu` |
| Bangkok | South | `_bkk` |
| Nakhon Nayok | East | `_nak` |
| Nonthaburi | West | `_non` |

- **Soil moisture:** target area only, from Open-Meteo (ERA5-Land model), as a weighted average of the 0–1, 1–3 and 3–9 cm layers. It is kept out of the model's features and used only by the alert logic, which prevents target leakage.

![Rainfall distribution and rain vs no-rain counts](assets/eda_rainfall_imbalance.jpg)

*Hourly rainfall is heavily right-skewed (left), and dry hours outnumber rain hours almost four to one (right). This imbalance explains the model's conservative peak forecasts in RQ1.*

![Average rainfall by hour and month, and correlation heatmap](assets/eda_seasonality_correlation.jpg)

*Left: rain concentrates in the wet-season months, peaking around September, and in the morning, around 08:00–10:00. Right: rainfall has only weak linear correlation with any single variable, which favours a non-linear model over single-variable rules.*

![Window configuration vs cross-validated RMSE](assets/eda_window_config_rmse.jpg)

*Cross-validated RMSE for different rolling-window sets. A single 3-hour window gives the lowest error and longer windows (12–48 h) do worse, which is why the continuous variables get 3-hour moving averages.*

## Feature engineering

- **Spatial lag matrix.** The ingestion step merges the five nodes onto one timestamped row, so a single tabular row carries the regional picture. This gives the model storm-trajectory information that would otherwise need radar imagery or a 3D CNN, while staying small enough for Lambda.
- **Wind vectors.** Wind direction is circular (359° and 1° are neighbours), which produces misleading splits in tree models. Each direction θ is split into zonal and meridional components:

```math
\text{Wind}_X = -\text{WindSpeed}\cdot\sin\theta \qquad \text{Wind}_Y = -\text{WindSpeed}\cdot\cos\theta
```

- **Smoothing.** Temperature, humidity, pressure, wind speed and cloud cover get 3-hour moving averages. Rainfall is not smoothed, because sudden spikes matter; lagged rainfall and short rolling totals are used instead.
- **Missing values.** Short gaps are interpolated or forward-filled. If a whole node returns nulls in production, its values are estimated from the average of the remaining nodes (spatial interpolation fallback).

The resulting feature row has 36 variables.

## Model

- **Task:** multi-horizon time-series regression. The model predicts rainfall 1, 3 and 6 hours ahead, and the pipeline accumulates these hourly values for the alert tiers.
- **Algorithm:** XGBoost regressor, chosen over deep-learning models such as LSTMs because it handles extreme outliers without heavy target normalization, tends to beat neural networks on medium-sized tabular data (Grinsztajn et al., 2022), and has a small memory footprint and fast inference for Lambda.
- **Tuning and tracking:** `learning_rate`, `max_depth` and `n_estimators` are tuned locally, with runs, parameters and artifacts tracked in MLflow. The final model is serialized to `xgboost_rain_model.pkl` and uploaded to the S3 model registry.
- **Validation:** walk-forward (expanding-window) time-series cross-validation with 5 folds. Nothing is shuffled: each fold trains on the past and is tested on the unseen period that follows.
- **Baselines:** naive persistence (next hour equals this hour), ARIMA and Random Forest.

## Results

### RQ1: Forecast accuracy

How accurately can XGBoost with spatial-lag and trigonometric wind features predict 1-to-6-hour rainfall in Khlong Nueng?

| Model | MAE (mm) | RMSE (mm) | XGBoost's RMSE reduction vs. this model |
|---|---:|---:|---:|
| **XGBoost** (spatial lag + wind vectors) | **0.2355** | **0.8331** | – |
| Random Forest | 0.2469 | 0.8517 | 2.2% |
| ARIMA | 0.3307 | 0.9884 | 15.7% |
| Naive persistence | 0.2730 | 1.1429 | 27.1% |

![Model comparison](assets/model_comparison.png)

*RMSE and MAE for the four models under 5-fold walk-forward validation. Persistence and ARIMA miss the sudden, non-linear spikes of micro-bursts; Random Forest comes close, but XGBoost is best on both metrics.*

![Walk-forward predictions across all test folds](assets/walk_forward_all_folds.png)

*One-hour-ahead predictions (orange) against observed rainfall (blue) across all walk-forward test folds. The wet-season pattern is tracked every year, but peaks are under-predicted: observed spikes reach about 20 mm/h while forecasts stay well below.*

![Zoom on a short rain event](assets/walk_forward_storm_zoom.png)

*Zoom on a short rain event in late December: the one-hour-ahead forecast responds around the observed spike.*

The model is conservative. Dry and drizzle hours dominate the data, so minimizing RMSE pulls predictions toward low values (often 0.0–0.3 mm) and heavy-storm peaks are under-predicted. The report proposes three fixes: an asymmetric loss that penalizes under-prediction of heavy rain, resampling or sample weights for heavy-rain hours, and richer atmospheric context.

![Feature importance](assets/feature_importance.png)

*F-score feature importance of the final model. Rainfall at Nonthaburi, the western node (`rain_non`), carries more than twice the weight of the target area's own rainfall (`rain_pathum`). Four of the top five features come from neighbouring provinces and three of them are engineered `wind_x` vectors, consistent with storms moving in from the west and south.*

**Failed experiment: high-frequency retraining.** Retraining on a 7-day sliding window was tested as a way to follow short-term drift. Recent weeks are mostly dry, so the retrained model learned "no rain" and suppressed a genuine micro-burst. The module was removed from production.

![7-day retraining result](assets/retrain_7day_failed.jpg)

*Model retrained every 7 days: the forecast (orange) stays at zero through an observed spike (blue).*

**Decision:** keep the 5-year walk-forward model in production and retrain only when monitoring detects drift, using a 1-year rolling window so that wet-season storms stay in the training data.

### RQ2: Soil-moisture-aware alerting

To what extent does adding real-time soil moisture to a 4-tier alert logic reduce false warnings compared with static rainfall thresholds?

The model predicts rain; it does not decide whether the street floods. A deterministic rule layer inside `FloodPredictionFunction` combines predicted rainfall with soil moisture (m³/m³). If any tier fires, the function sends the LINE message and updates the dashboard status.

| Tier | Name | Trigger | Alert |
|:---:|---|---|---|
| 1 | Flash flood (absolute hourly) | Predicted rain ≥ 10.0 mm/hr, soil moisture ignored | 🔴 RED |
| 2 | Smart override (pre-saturation) | Predicted rain > 6.0 mm/hr **and** soil moisture ≥ 0.50 | 🔴 RED |
| 3 | Sliding window (3-hour accumulation) | 3-hour total ≥ 10.0 mm gives ORANGE; > 15.0 mm gives RED | 🟠 ORANGE / 🔴 RED |
| 4 | Systemic overflow (12-hour accumulation) | 12-hour total > 20.0 mm **and** soil moisture ≥ 0.48 | 🔴 RED |

The thresholds were calibrated by reverse-engineering documented floods: news reports of flooding in Pathum Thani were matched with Open-Meteo rainfall and soil-moisture records for the same period.

| Date | Max rain (mm/hr) | Max soil moisture | Flooded | Tier(s) | Ground-truth source |
|---|---:|---:|:---:|:---:|---|
| 2021-09-20 | 13.0 | 0.519 | Yes | 1 & 4 | TopNews, Kom Chad Luek |
| 2022-07-24 | 12.0 | 0.520 | Yes | 1 & 2 | Bangkok Biz News |
| 2022-09-08 | 12.3 | 0.520 | Yes | 2 | Naewna, TNN Thailand |
| 2023-09-21 | 11.3 | 0.490 | Yes | 1 & 4 | Thai PBS News |
| 2023-11-05 | 4.5 | 0.310 | No | none | no flooding reported |
| 2024-07-03 | 11.2 | 0.484 | Yes | 3 | LINE Today (micro-burst) |
| 2025-10-14 | 6.5 | 0.520 | Yes | 2 & 3 | Thairath, FM91BKK |
| 2025-10-31 | 10.6 | 0.520 | Yes | 1 & 2 | Thai PBS |
| 2025-12-10 | 5.0 | 0.250 | No | none | no flooding reported |

**Finding:** every documented flood maps to at least one tier and both no-flood days map to none. Soil moisture is what lets the system react to moderate rain on saturated ground: on 2025-10-14 hourly rain never reached the 10 mm/hr Tier 1 level, but 6.5 mm/hr on soil at its 0.520 ceiling meets Tier 2. In live operation under normal conditions (for example, soil moisture 0.20 and little forecast rain) no tier fires and no flood alert is sent, which is the guard against alert fatigue. With nine events, two of them negative, the false-alarm reduction itself is not measured here. The design follows Apimook et al. (2021), where soil-moisture-aware thresholds cut the False Alarm Ratio of a Thai flash-flood warning system from 0.64 to 0.43 and raised the Critical Success Index from 0.30 to 0.42.

### RQ3: Real-time and on budget

Can the pipeline be decoupled so that inference stays near real time (under 5 minutes) within the cloud budget?

- **Latency:** ingestion runs at minute 0 and prediction at minute 5, so each forecast and alert goes out about five minutes after fresh data lands. Individual Lambda runs take 2–22 s. The cost of the hourly micro-batch design is that data can be up to 59 minutes old, which the 1-to-6-hour warning window tolerates.
- **Cost:** under \$0.50 per month, about 1% of the \$50 Learner Lab budget (breakdown below).
- **Resilience:** ingestion retries failed requests with exponential backoff and fills missing nodes by spatial interpolation, so the model always receives a complete feature row.

![Exponential backoff in the ingestion Lambda](assets/ingestion_exponential_backoff.png)

*Ingestion Lambda: HTTP retries with exponential backoff through `urllib3.util.retry`.*

![Spatial interpolation fallback](assets/ingestion_spatial_interpolation.png)

*Spatial-interpolation fallback: a node that returns nulls is filled from the average of the remaining nodes.*

![S3 raw data lake](assets/s3_raw_data_lake.jpg)

*Raw Open-Meteo payloads archived in the S3 data lake, partitioned by date (`raw_data/YYYY/MM/DD/`).*

![DynamoDB feature store](assets/dynamodb_feature_store.jpg)

*Hourly `master_grid` feature rows in the `WeatherTelemetry` table, read by the prediction Lambda.*

<p align="center">
  <img src="assets/line_alerts.png" width="560" alt="LINE alerts from FloodAlertBot">
</p>

*FloodAlertBot on LINE. Left: a mock Tier 1 flash-flood alert and a Tier 2 smart-override warning. Right: routine hourly forecasts in Thai, giving expected rain for the next 1, 3 and 6 hours.*

<p align="center">
  <img src="assets/dashboard.png" width="520" alt="Khlong Nueng Live Flood Monitoring dashboard">
</p>

*Khlong Nueng Live Flood Monitoring dashboard: HTML, JavaScript and Tailwind CSS on S3 static hosting, with an English/Thai toggle. It shows the 1, 3 and 6-hour forecasts and current soil moisture, fetched through API Gateway.*

#### Monthly cost (pay-as-you-go)

| Service | Workload | Estimated cost / month |
|---|---|---:|
| AWS Lambda | 3 functions, ~1,500 invocations, ~19,200 GB-s (1–2 GB RAM, 2–22 s per run) | ~\$0.32 |
| Amazon ECR | 414.47 MB inference image | \$0.04 |
| Amazon S3 | 3 buckets, < 200 MB | ~\$0.01 |
| Amazon CloudWatch | < 10 MB of logs and metrics | ~\$0.01 |
| Amazon DynamoDB | 84 items, < 1 MB, on-demand | \$0.00 |
| Amazon API Gateway | ~1,000 requests | \$0.00 |
| Amazon EventBridge | 3 scheduled rules, ~1,500 invocations | \$0.00 |
| Amazon SNS | ~50 alerts and email deliveries | \$0.00 |
| GitHub Actions | ~10–15 builds | \$0.00 |
| **Total** | | **< \$0.50** (about 1% of the \$50 limit) |

*Estimated from AWS console usage. Learner Lab accounts often have no Free Tier, so every request is billed from the first one.*

## MLOps

### Model registry, CI/CD and infrastructure as code

![S3 model registry](assets/s3_model_registry.jpg)

*The serialized model in the S3 model registry, decoupled from the compute environment.*

The inference image was built from a dedicated GitHub repository (`flood-alert-cicd`) that held the `Dockerfile`, `lambda_function.py`, `requirements.txt`, `template.yaml` and the workflow. Every push to `main` builds the Docker image, pushes it to ECR and updates `FloodPredictionFunction`. AWS credentials live in GitHub Secrets (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION`), never in code. Copies of the workflow ([`deploy.yml`](Aws_infrastructure%20%5Bcode%20and%20info%5D/Github_CI_CD/deploy.yml)) and the template ([`template.yaml`](Aws_infrastructure%20%5Bcode%20and%20info%5D/Github_CI_CD/template.yaml)) are kept in this repository.

![GitHub repository with the CI/CD workflow](assets/cicd_github_repo.png)

*The `flood-alert-cicd` repository with the GitHub Actions workflow.*

![GitHub Secrets](assets/cicd_github_secrets.png)

*Temporary Learner Lab credentials stored as encrypted repository secrets.*

![Failed CI/CD run](assets/cicd_failed_expired_token.jpg)

*A failed run. Learner Lab session tokens expire after 4 hours, after which GitHub can no longer reach ECR or Lambda. The workflow itself is unchanged; with a persistent IAM role it runs without interruption.*

[`template.yaml`](Aws_infrastructure%20%5Bcode%20and%20info%5D/Github_CI_CD/template.yaml) (AWS CloudFormation) defines the core resources, including the `WeatherTelemetry` table, the raw data-lake bucket, a Lambda execution role and the `Flood_Data_Ingestion` function, so the stack can be recreated without the console. The proof of concept itself was provisioned in the console to keep tight cost control inside the Learner Lab.

![CloudFormation template](assets/iac_template.png)

*CloudFormation template for the serverless infrastructure.*

### Monitoring and drift detection

`flood-monitoring-job` runs once a day. It re-predicts the last 7 days from the stored features, fetches the rainfall that actually fell during those hours from Open-Meteo (delayed ground truth) and computes the MAE. If the MAE exceeds 2.0 mm, it sends a LINE alert telling the team to retrain. Retraining is done offline on a 1-year rolling window, and the new artifact goes through the model registry and CI/CD.

![Drift check in the monitoring Lambda](assets/monitoring_drift_check.png)

*Drift check: MAE over the last 7 days against delayed ground truth, with a LINE alert when it crosses the threshold.*

Operational health is tracked separately in CloudWatch:

![CloudWatch dashboard](assets/cloudwatch_dashboard.jpg)

*`Flood-MLOps-Dashboard`: invocations, duration and errors for the ingestion and prediction functions.*

![CloudWatch alarm](assets/cloudwatch_alarm.png)

*Alarm `MLOPs-Flood-System-Alert` fires when `Flood_Data_Ingestion` reports `Errors >= 1`, so a single unhandled crash is enough.*

![SNS email alert](assets/sns_email_alert.png)

*The resulting SNS email to the engineering team, from a real ingestion failure caught during operation.*

## Repository layout

```text
.
├── README.md
├── assets/                                      # figures used in this README
├── docs/
│   ├── Final_Report.pdf                         # full project report
│   └── Presentation_Slides.pdf                  # final presentation
├── Achitecture.png                              # system architecture diagram
├── Aws_infrastructure [code and info]/
│   ├── Lambda/
│   │   ├── data_ingestion                       # hourly ETL: Open-Meteo → S3 + DynamoDB
│   │   ├── flood_prediction                     # XGBoost inference + 4-Tier alert logic + LINE
│   │   └── model_monitoring                     # daily 7-day MAE drift check
│   ├── Github_CI_CD/
│   │   ├── deploy.yml                           # GitHub Actions: build image → ECR → update Lambda
│   │   ├── template.yaml                        # CloudFormation (IaC)
│   │   └── README.txt
│   ├── fronrend_interface web/
│   │   ├── index.html                           # dashboard (HTML + JS + Tailwind, EN/TH)
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── Amazon S3 Buckets                        # resource notes
│   ├── Amazon DynamoDB                          # resource notes
│   └── AWS Lambda & EventBridge Triggers        # resource notes
├── Model_training/
│   ├── 2nd_model(Use this one)/                 # final model
│   │   ├── Update_Model_Training.ipynb
│   │   ├── Final_Training_Data.csv
│   │   ├── xgboost_rain_model.pkl
│   │   └── xgboost_multi_zoom.png
│   └── 1st_model/                               # first iteration, kept for reference
│       ├── Model training.ipynb
│       ├── Feature_Evaluation.ipynb
│       ├── Testing Line notification.ipynb
│       ├── Final_Training_Data.csv
│       └── xgboost_rain_model.pkl
└── Data_source/
    ├── API/                                     # Open-Meteo extraction scripts, one per node
    │   ├── 1.Pathumthani.txt
    │   ├── 2.Ayuthaya.txt
    │   ├── 3.Bangkok.txt
    │   ├── 4.Nakornnayok.txt
    │   ├── 5.Nonthaburi.txt
    │   └── 6.Pathumthani_soil.txt
    └── Raw_data/
        ├── 1_Retrieve_All_data.ipynb            # download the 2021–2025 hourly history
        ├── 2_Feature_Engineering.ipynb          # build the *_engineered.csv files
        ├── 1_Pathumthani.csv … 5_Nonthaburi.csv
        ├── 1_Pathumthani_engineered.csv … 5_Nonthaburi_engineered.csv
        └── 6_Soil_Moisture.csv
```

## Getting started

### Run the notebooks locally

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas numpy requests xgboost scikit-learn statsmodels matplotlib seaborn mlflow jupyterlab
jupyter lab
```

| Step | Notebook | Output |
|:---:|---|---|
| 1 | [`Data_source/Raw_data/1_Retrieve_All_data.ipynb`](Data_source/Raw_data/1_Retrieve_All_data.ipynb) | Hourly 2021–2025 history for the five nodes and soil moisture |
| 2 | [`Data_source/Raw_data/2_Feature_Engineering.ipynb`](Data_source/Raw_data/2_Feature_Engineering.ipynb) | `*_engineered.csv` |
| 3 | [`Model_training/2nd_model(Use this one)/Update_Model_Training.ipynb`](Model_training/2nd_model%28Use%20this%20one%29/Update_Model_Training.ipynb) | `xgboost_rain_model.pkl` |

### Deploy on AWS

These are the steps used for the proof of concept (report, Appendix D). S3 bucket names are global, so replace the `st125894` suffix with your own wherever it appears.

1. **Storage.** Create the three S3 buckets and the `WeatherTelemetry` DynamoDB table (partition key `node_id`, sort key `timestamp`, on-demand). Outside the Learner Lab, the core resources can come from the template instead:

   ```bash
   aws cloudformation deploy \
     --template-file "Aws_infrastructure [code and info]/Github_CI_CD/template.yaml" \
     --stack-name flood-alert-system \
     --capabilities CAPABILITY_NAMED_IAM
   ```

2. **Model.** Upload `xgboost_rain_model.pkl` to the model-registry bucket.
3. **Ingestion.** Create `Flood_Data_Ingestion` (Python) from [`Lambda/data_ingestion`](Aws_infrastructure%20%5Bcode%20and%20info%5D/Lambda) and schedule it with an EventBridge rule, `cron(0 * * * ? *)`.
4. **Inference image and CI/CD.** Place `deploy.yml` under `.github/workflows/` in the repository that holds the inference `Dockerfile`, `lambda_function.py` and `requirements.txt`, add the four AWS secrets, and push to `main` to build the image into the `flood-model-repo` ECR repository.
5. **Prediction.** Create `FloodPredictionFunction` from the ECR image and schedule it with `cron(5 * * * ? *)`. Provide the LINE channel access token through an environment variable or AWS Secrets Manager rather than in code.
6. **Monitoring.** Create `flood-monitoring-job` with `cron(0 1 * * ? *)`. Add a CloudWatch alarm on `Flood_Data_Ingestion` errors (`>= 1`) that publishes to an SNS topic with an email subscription.
7. **Dashboard.** Put an API Gateway HTTP API in front of `FloodPredictionFunction` with CORS allowing `GET`, `POST` and `OPTIONS`, then upload `index.html` to the website bucket with static website hosting enabled.

<details>
<summary><b>AWS console walkthrough (screenshots)</b></summary>

<br>

![ECR repository](assets/aws_ecr_repository.jpg)

*ECR repository `flood-model-repo` with the versioned inference images.*

![S3 buckets](assets/aws_s3_buckets.jpg)

*The three S3 buckets: dashboard, model registry and raw data lake.*

![Ingestion Lambda trigger](assets/aws_lambda_ingestion_trigger.jpg)

*`Flood_Data_Ingestion` triggered by `Hourly-Weather-Sync-Rule` at minute 0 of every hour.*

![Prediction Lambda as a container image](assets/aws_lambda_prediction_container.jpg)

*`FloodPredictionFunction` deployed from the ECR image, with API Gateway and EventBridge triggers.*

![Monitoring Lambda trigger](assets/aws_lambda_monitoring_trigger.jpg)

*`flood-monitoring-job` triggered daily by `Daily-Flood-Monitor-Rule`.*

![API Gateway CORS](assets/aws_api_gateway_cors.jpg)

*CORS configuration on the API Gateway endpoint used by the dashboard.*

</details>

## Tech stack

| Component | Technology |
|---|---|
| Data source | Open-Meteo historical and forecast APIs (5 weather nodes + ERA5-Land soil moisture) |
| Model | XGBoost regressor; baselines: Random Forest, ARIMA, naive persistence |
| Experiment tracking | MLflow (local) |
| Compute | AWS Lambda ×3: ingestion as a zip package, prediction and monitoring as container images |
| Scheduling | Amazon EventBridge (3 cron rules) |
| Storage | Amazon S3 (data lake, model registry, static website), Amazon DynamoDB (feature store) |
| Containers | Docker + Amazon ECR |
| API | Amazon API Gateway (HTTP API with CORS) |
| Observability | Amazon CloudWatch dashboard and alarm, Amazon SNS (email) |
| Alerts | LINE (FloodAlertBot for users, separate LINE alerts for the engineering team) |
| CI/CD | GitHub Actions + GitHub Secrets |
| Infrastructure as code | AWS CloudFormation (`template.yaml`) |
| Frontend | HTML + JavaScript + Tailwind CSS on S3 static website hosting |

## Limitations

- **Single data provider.** Training and live data both come from Open-Meteo. This avoids skew between training and serving but makes the API a single point of failure. Retries and spatial interpolation soften outages; a fallback provider such as OpenWeatherMap is future work.
- **Modelled soil moisture.** Soil moisture comes from a model product (ERA5-Land via Open-Meteo), not from sensors in Khlong Nueng.
- **Conservative peaks.** Class imbalance makes the model under-predict heavy rain (see RQ1).
- **Small, local calibration set.** The tier thresholds were derived from the same 9 documented events they are checked against (7 floods, 2 dry days), so the backtest is optimistic. The numbers are specific to Khlong Nueng's drainage, and other areas need recalibration on their own flood history.
- **Hourly micro-batch.** Data can be up to 59 minutes old. That is acceptable for a 1-to-6-hour warning window but not for minute-scale nowcasting.
- **Learner Lab constraints.** Session tokens expire every 4 hours, which breaks CI/CD runs started after expiry. The proof of concept was provisioned in the console, with the CloudFormation template kept for reproducible deployments.
- **Secrets.** The proof of concept kept the LINE token inside the Lambda; a production deployment should load it from environment variables or AWS Secrets Manager.

## Future work

- **Water-level telemetry.** Accumulate canal water-level readings in the S3 data lake over several years (public endpoints keep only about 7 days), so the alert thresholds can be learned instead of calibrated by hand.
- **Other municipalities.** Reuse the CloudFormation template for flood-prone areas such as Hat Yai or Chiang Mai, and add elevation (DEM) and traffic data to estimate impact, not only probability.
- **Better drift detection.** Monitor feature distributions statistically to separate real concept drift from a noisy week, and promote a retrained (challenger) model only if it beats the deployed (champion) model.
- **Silent rollout.** Run the alert logic in "silent mode", logging triggers to S3 without messaging anyone, for a few weeks before public alerts go live.

## Group members

- st125894 Paradorn Khanongsuwan
- st125983 Nariman Tursaliev

Asian Institute of Technology — MLOps final project, submitted to Dr. Chantri Polprasert.

## References

Primary citations (the news sources used as flood ground truth are listed in the [full report](docs/Final_Report.pdf)):

- Apimook Mooktaree, Sisomphon, P., Chantip, S., & Lolupiman, T. (2021). *Improving the efficiency of flash flood forecasting and warning system in Thailand.* SimHydro 2021. https://www.hii.or.th/wp-content/uploads/2025/03/10-Improving-the-efficiency-of-Flash-Flood-Forecasting-and-Warning-System-in-Thailand.pdf
- Bergmeir, C., & Benítez, J. M. (2012). *On the use of cross-validation for time series predictor evaluation.* Information Sciences, 191, 192–213. https://doi.org/10.1016/j.ins.2011.12.028
- Brocca, L., et al. (2014). *Soil as a natural rain gauge: Estimating global rainfall from satellite soil moisture data.* Journal of Geophysical Research: Atmospheres, 119(9), 5128–5141. https://doi.org/10.1002/2014JD021489
- Chen, T., & Guestrin, C. (2016). *XGBoost: A scalable tree boosting system.* KDD 2016, 785–794. https://doi.org/10.1145/2939672.2939785
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). *A survey on concept drift adaptation.* ACM Computing Surveys, 46(4), Article 44. https://doi.org/10.1145/2523813
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS 2022 Datasets and Benchmarks Track. https://proceedings.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html
- Paleyes, A., Urma, R. G., & Lawrence, N. D. (2022). *Challenges in deploying machine learning: A survey of case studies.* ACM Computing Surveys, 55(6), Article 114. https://doi.org/10.1145/3533378
- Webb, G. I., Hyde, R., Cao, H., Nguyen, H.-L., & Petitjean, F. (2016). *Characterizing concept drift.* Data Mining and Knowledge Discovery, 30(4), 964–994. https://doi.org/10.1007/s10618-015-0448-4
- Open-Meteo. *Historical weather API.* https://open-meteo.com/
