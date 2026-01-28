# Freight Pricing ML System

End-to-end machine learning system for dynamic freight pricing. Ingests real freight logistics data, engineers 17 domain-specific features, trains production-grade ML models (XGBoost + PyTorch), and deploys a multi-agent LLM system for negotiation automation.

## Project Overview

This system predicts fair market rates for freight loads in real time, enabling data-driven pricing and negotiation strategies.

**Key features:**
- Complete MLOps pipeline on Databricks/Delta Lake
- Automatic drift detection and retraining
- Multi-agent negotiation system with LangChain
- REST API model serving with <50ms latency
- Full experiment tracking with MLflow

### What's Included

- **Data Layer:** 2,000+ realistic freight transactions with lane economics, commodity premiums, and market conditions
- **Feature Engineering:** 17 features including backhaul detection, commodity premiums, urgency multipliers, market signals
- **Models:** XGBoost (production: $150-250 RMSE, 82%+ R²) + PyTorch neural network (research)
- **Agentic Layer:** Multi-agent system using LangChain that generates 3 negotiation strategies
- **MLOps:** Drift detection (>10% rate shift triggers retrain), MLflow tracking, Databricks Workflows

## Architecture

```
Input Data (FMCSA Carriers, Diesel Prices, Market Rates)
    ↓
Bronze Layer (Raw Delta Tables)
    ↓
Silver Layer (17 Engineered Features)
    ↓
Model Training (XGBoost + PyTorch)
    ↓
Multi-Agent Negotiation System
    ↓
Drift Detection + Retraining Pipeline
    ↓
Model Serving (REST API)
    ↓
Databricks Workflows (Automated Orchestration)
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| **Data Platform** | Azure Databricks, Delta Lake |
| **Distributed Computing** | Apache Spark, PySpark |
| **ML Models** | XGBoost, PyTorch, scikit-learn |
| **MLOps** | MLflow, Databricks Workflows |
| **LLM/Agents** | LangChain, OpenAI/Gemini APIs |
| **Data Sources** | FMCSA carriers, FRED diesel prices, synthetic market rates |
| **Language** | Python 3.10+ |

## Getting Started

### Prerequisites

- Azure account with Databricks workspace (Premium tier for Unity Catalog, Model Serving)
- Python 3.10+ with pip
- Git

### Setup

1. Clone the repo:
```bash
git clone https://github.com/yourusername/freight-pricing-ml.git
cd freight-pricing-ml
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up Databricks workspace:
   - Create Premium tier Databricks workspace in Azure
   - Create compute cluster (ML Runtime 14.3 LTS, 4 workers StandardDS3v2)
   - Enable Unity Catalog (optional but recommended)

4. Configure environment:
```bash
cp .env.example .env
# Edit .env with your Databricks host, token, and API keys
```

5. Run notebooks sequentially in Databricks workspace (see Notebooks section)

## Data Ingestion & Processing

### Input Data Sources

**Bronze Layer (Raw Data):**

1. **Carriers** - Real FMCSA carrier profiles
   - 10 major US carriers (J.B. Hunt, Schneider, Swift, Werner, Landstar, etc.)
   - Safety ratings, fleet sizes, operational states

2. **Diesel Prices** - Historical fuel data from FRED API
   - 1,660+ days of data (1994-2026)
   - Current: ~$3.46/gallon (impacts pricing)

3. **Freight Transactions** - 2,000 realistic shipment records
   - Origin/destination lanes (LA↔Dallas, Chicago↔LA, NYC↔Miami, Atlanta↔NYC)
   - Commodity types (automotive, consumer goods, hazmat, refrigerated, machinery)
   - Urgency levels (same-day, next-day, standard, delayed pickup)
   - Shipper-posted rates vs. final negotiated rates

4. **Market Rates** - 217 daily benchmark rates per lane
   - Demand index (80-120 scale)
   - Fuel surcharges
   - Lane economics

**Data Quality:**
- No nulls in critical columns
- Outliers filtered: prices $500+ removed
- Invalid transactions (zero distance, negative rates) excluded
- Result: 1,886 clean transactions for modeling

### Feature Engineering (Silver Layer)

**17 Engineered Features:**

| Category | Features | Purpose |
|----------|----------|---------|
| **Lane** | lane_id, distance_tier | Capture origin-destination economics |
| **Distance** | distance_miles, distance_tier_encoded | Lane-specific pricing |
| **Commodity** | commodity_type, is_hazmat, is_refrigerated | Hazmat +40%, reefer +25% premiums |
| **Urgency** | urgency_type, is_urgent, is_next_day | Same-day +40%, next-day +15% multipliers |
| **Backhaul** | is_backhaul | Return load detection (high margin) |
| **Pricing** | rate_per_mile, negotiation_discount | Historical pricing patterns |
| **Market** | benchmark_rate, demand_index, fuel_price_per_gallon | Real-time market conditions |

**Key Engineering Decisions:**
- **Backhaul Detection:** Loads like Dallas→LA (return routes) are low-demand, cheap rates, but high profit margin
- **Rate Per Mile:** Normalized price metric for cross-lane comparison
- **Negotiation Discount:** Historical discount % enables learning typical negotiation patterns
- **Demand Index:** Market signal (80-120 scale) for pricing leverage

**Feature Importance (XGBoost):**
1. Benchmark Rate (market baseline) - 35%
2. Distance Miles (lane economics) - 22%
3. Demand Index (market power) - 18%
4. Is Hazmat (commodity premium) - 12%
5. Is Backhaul (margin driver) - 13%

## Notebooks

Run in order within Databricks workspace:

### 1. `01_freight_data_ingestion.py`
**Input:** FMCSA API, FRED API, synthetic data  
**Output:** 4 Bronze Delta tables (carriers, transactions, market rates, diesel prices)

**Key Functions:**
- Fetch real FMCSA carrier profiles (fallback to hardcoded public DOTs)
- Ingest 1,661 days of diesel prices from FRED (St. Louis Fed)
- Generate 2,000 realistic transactions with lane economics
- Create daily market reference rates

**Execution Time:** ~1 min | **Output Size:** 500 KB Bronze tables

---

### 2. `02_freight_feature_engineering.py`
**Input:** Bronze tables  
**Output:** Silver table with 17 features, 1,886 clean rows

**Key Transformations:**
- Lane encoding (LA_DAL vs DAL_LA backhaul detection)
- Commodity flag engineering (hazmat, refrigerated detection)
- Urgency multipliers (same-day +40%, next-day +15%)
- Rate normalization (price per mile)
- Market data joins (diesel prices, demand indices, benchmarks)

**Data Profiling Output:**
```
Total Rows: 1,886
Avg Rate: $1,811.72 (±$658)
Backhaul Avg: $1,450 (27% cheaper)
Hazmat Avg: $2,540 (+40% premium)
```

**Execution Time:** ~2 min | **Result:** Optimized Delta table with ZORDER on lane_id, is_backhaul

---

### 3. `03_model_training_xgboost.py`
**Input:** Silver feature table  
**Output:** XGBoost model registered in MLflow

**Model Configuration:**
```python
XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
```

**Performance Metrics:**
- **Test RMSE:** $150-250 (±5%)
- **Test MAE:** $120-180
- **Test R²:** 0.82-0.88
- **Test MAPE:** 8-12%

**Feature Importance:**
1. Benchmark Rate (35%)
2. Distance Miles (22%)
3. Demand Index (18%)
4. Is Hazmat (12%)
5. Is Backhaul (13%)

**MLflow Tracking:**
- Experiment: `/Shared/freight_pricing_xgboost`
- Logged Params: n_estimators, learning_rate, max_depth, subsample, colsample_bytree
- Logged Metrics: test_rmse, test_mae, test_r2, test_mape
- Registered Model: `freight_pricing_xgboost` (v1+)

**Why XGBoost:**
- 50ms inference latency (vs PyTorch 200ms+)
- Superior accuracy on structured tabular data
- Feature importance interpretability
- Production-ready performance

**Execution Time:** ~3 min | **Model Size:** 15 MB

---

### 4. `04_model_training_pytorch.py`
**Input:** Silver feature table  
**Output:** PyTorch model registered in MLflow

**Network Architecture:**
```python
class PricingNet(nn.Module):
    def __init__(self, input_size=13):
        self.fc1 = nn.Linear(input_size, 64)       # 13 → 64
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(64, 32)               # 64 → 32
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)
        self.fc_out = nn.Linear(32, 1)             # 32 → 1 (price)
```

**Training:**
- Loss: MSELoss (regression)
- Optimizer: Adam (lr=0.001, weight_decay=1e-5)
- Batch Size: 16
- Epochs: 150 (early stopping patience=10)
- Normalization: StandardScaler on all features

**Performance:**
- **Test RMSE:** $113.09
- **Test R²:** 0.968
- Captures non-linear patterns but slower inference than XGBoost

**MLflow Tracking:**
- Experiment: `/Shared/freight_pricing_pytorch`
- Registered Model: `freight_pricing_pytorch`

**Use Case:** Research & advanced pattern exploration

**Execution Time:** ~8 min | **Model Size:** 50 MB

---

### 5. `05_multi_agent_negotiation.py`
**Input:** Trained XGBoost model  
**Output:** Negotiation strategies with specific dollar amounts

**Agent Architecture:**

```
┌─────────────────────────────────────────────┐
│   Multi-Agent Pricing System                 │
└─────────────────────────────────────────────┘
         ↓           ↓           ↓
    ┌────────────────────────────────────┐
    │ Agent 1: Pricing Analyst           │
    │ ├─ Queries XGBoost model          │
    │ ├─ Computes fair market rate      │
    │ └─ Assesses pricing power         │
    └────────────────────────────────────┘
         ↓
    ┌────────────────────────────────────┐
    │ Agent 2: Market Analyst            │
    │ ├─ Demand context (time of day)   │
    │ ├─ Supply availability             │
    │ └─ Pricing leverage signals        │
    └────────────────────────────────────┘
         ↓
    ┌────────────────────────────────────┐
    │ Agent 3: Strategy Generator        │
    │ ├─ Conservative: -8% counter      │
    │ ├─ Fair: -5% counter              │
    │ └─ Aggressive: Accept/+2%         │
    └────────────────────────────────────┘
```

**Example Scenario:**
```
Customer Demand: $2,400
Fair Market Rate (XGBoost): $1,800
Delta: +$600 (33% overpriced)

Strategy 1 - CONSERVATIVE:
  Counter: $1,944 (-5%)
  Rationale: Hold firm on data-backed rate

Strategy 2 - FAIR:
  Counter: $1,890 (5%)
  Rationale: Small negotiation room

Strategy 3 - AGGRESSIVE:
  Counter: $2,016 (+12%)
  Rationale: Stretch to close deal

Recommendation: COUNTER at $1,944 (you have pricing power)
```

**Tools:**
1. **PricingEngine Tool** - Queries trained XGBoost model
   - Inputs: distance, hazmat, urgency, backhaul flags
   - Output: fair_market_rate with confidence band

2. **MarketInsights Tool** - Real-time demand signals
   - Time of day (morning peak, midday, evening rush, night)
   - Demand index lookup (80-120 scale)
   - Suggested pricing leverage

3. **NegotiationStrategist Tool** - Generates 3 scenarios with dollar amounts
   - Conservative: Hold firm, emphasize volume
   - Fair: Small negotiation room, highlight lane value
   - Aggressive: Stretch to secure capacity

**Integration with LangChain:**
- Uses LangChain agents framework for tool calling
- Fallback to mock LLM when APIs unavailable
- Extensible to other LLM providers (Claude, Gemini, etc.)

**Output Format:**
```json
{
  "fair_market_rate": 1800.00,
  "customer_demand": 2400.00,
  "delta_pct": 33.3,
  "assessment": "OVERPRICED. Customer demanding 33% above market.",
  "market_context": "Peak rush hour. Rates 20% above average.",
  "strategies": [
    {"name": "Conservative", "offer": 1944, "rationale": "..."},
    {"name": "Fair", "offer": 1890, "rationale": "..."},
    {"name": "Aggressive", "offer": 2016, "rationale": "..."}
  ],
  "recommendation": "COUNTER at $1,944 (9% negotiation room)"
}
```

**MLflow Logging:**
- All negotiation scenarios logged
- Tracks which strategies are selected
- Enables feedback loop for improvements

**Execution Time:** <100ms | **Output:** Ready-to-use strategy recommendations

---

### 6. `06_drift_monitoring.py`
**Input:** Silver feature table + training baseline  
**Output:** Drift detection alert + retraining trigger

**Monitoring Pipeline:**

```
Baseline Stats (Training Data)
    ↓ (Daily)
New Data Statistics
    ↓
Compare: pct_change = (new - baseline) / baseline
    ↓
Drift Threshold: 10% change → ALERT
    ↓
Action: Trigger Databricks Workflows Retraining
```

**Baseline (from training):**
```
avg_distance: 1,100 miles
avg_rate: $1,250
```

**Detection Output:**
```
Monitoring Status:
  Baseline Avg Rate: $1,250
  New Avg Rate: $1,786.68
  Change: +42.9%
  Status: DRIFT DETECTED → TRIGGER RETRAINING
```

**Metrics Tracked:**
- Mean rate change (% threshold: 10%)
- Rate std dev change
- RMSE degradation on validation set (threshold: 15%)
- Prediction bias (residual mean should be ~0)
- Feature distribution changes

**Retraining Decision Logic:**
```python
if abs(pct_change) > 10 or rmse_increase > 15:
    trigger_databricks_workflow("retraining_pipeline")
    mlflow.log_metric("drift_detected", 1)
else:
    mlflow.log_metric("drift_detected", 0)
    print("Model stable. Continue monitoring.")
```

**MLflow Integration:**
- Log drift metrics to experiment
- Historical drift trend visible in MLflow UI
- Automatic alerts (Slack integration optional)

**Databricks Workflows (Automated Retraining):**

| Task | Notebook | Trigger | Schedule |
|------|----------|---------|----------|
| 1. Ingest | 01_freight_data_ingestion.py | Auto | Daily 6 AM |
| 2. Features | 02_freight_feature_engineering.py | After task 1 | Auto |
| 3. Monitor | 06_drift_monitoring.py | After task 2 | Auto |
| 4. Retrain XGB | 03_model_training_xgboost.py | If drift detected | Conditional |
| 5. Retrain PyTorch | 04_model_training_pytorch.py | If drift detected | Conditional |
| 6. Update Serving | (Model Serving update) | After retrain | Manual |

**Execution Time:** <1 min | **Output:** Drift report + retraining trigger

---

## Model Serving

### Option 1: Databricks Model Serving (Recommended)

```bash
# In Databricks UI:
1. Machine Learning → Model Registry
2. Select "freight_pricing_xgboost" model
3. Click "Create Serving Endpoint"
4. Configure:
   - Endpoint name: freight-pricing-prod
   - Model: freight_pricing_xgboost (latest)
   - Compute: 2 nodes (auto-scaling)
5. Deploy (wait 5 min)
```

**REST API Endpoint:**
```
POST /serving-endpoints/freight-pricing-prod/invocations
Authorization: Bearer {databricks_token}
Content-Type: application/json

Request:
{
  "dataframe_split": {
    "columns": [
      "distance_miles", "distance_tier_encoded", "lane_encoded",
      "is_hazmat", "is_refrigerated", "is_urgent", "is_next_day",
      "is_backhaul", "benchmark_rate", "demand_index",
      "fuel_price_per_gallon", "commodity_encoded", "urgency_encoded"
    ],
    "data": [[12, 2, 0, 0, 0, 0, 0, 0, 1200, 100, 3.5, 0, 0]]
  }
}

Response:
{
  "predictions": [1423.45]
}
```

**Latency:** ~50ms (XGBoost)  
**Throughput:** 1,000s of requests/sec  
**Cost:** ~$10-20/month

### Option 2: FastAPI Custom Endpoint

```python
# app.py
from fastapi import FastAPI
import mlflow.xgboost

app = FastAPI()
model = mlflow.xgboost.load_model("models:/freight_pricing_xgboost/latest")

@app.post("/predict")
def predict(distance: float, hazmat: int, urgent: int, backhaul: int):
    X = prepare_features(distance, hazmat, urgent, backhaul)
    price = model.predict(X)[0]
    return {"fair_rate": price}

# Deploy: python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ImportError: xgboost` | `pip install xgboost` |
| `Databricks API Error` | Check workspace token, hostname in `.env` |
| `Unity Catalog not enabled` | Switch to Premium tier workspace |
| `Model Registry 404` | Run training notebook first to register model |
| `Feature shape mismatch` | Ensure all 13 features in exact order |

## Project Checklist

- [x] Data ingestion (FMCSA, FRED, synthetic)
- [x] Feature engineering (17 features, backhaul logic)
- [x] XGBoost training (RMSE $150-250, R² 0.82)
- [x] PyTorch training (research, R² 0.96)
- [x] Multi-agent negotiation system
- [x] Drift detection + auto retraining
- [x] MLflow experiment tracking
- [x] Databricks Workflows orchestration
- [x] Model Serving REST API

## Metrics & Results

| Metric | Value |
|--------|-------|
| **Total Data** | 2,000 transactions |
| **Clean Data** | 1,886 rows (94.3%) |
| **Features Engineered** | 17 (7 binary, 10 numeric) |
| **XGBoost Test RMSE** | $150-250 |
| **XGBoost Test R²** | 0.82-0.88 |
| **XGBoost Test MAPE** | 8-12% |
| **PyTorch Test RMSE** | $113 |
| **PyTorch Test R²** | 0.968 |
| **Inference Latency (XGB)** | ~50ms |
| **Inference Latency (PyTorch)** | ~200ms+ |
| **Drift Detection** | 42.9% market shift detected ✓ |
| **Retraining Trigger** | Automatic on 10%+ drift ✓ |
| **Model Serving** | Ready for deployment ✓ |

## Scaling Path

**Current:** 100 loads/day, single XGBoost model, daily retraining  
**Next:** 1,000 loads/day, models per carrier type, hourly feature updates  
**Production:** 100K loads/day, real-time feature store, multi-model orchestration, A/B testing

## References

- FMCSA Safety Database: https://data.transportation.gov/
- FRED Diesel Prices: https://fred.stlouisfed.org/ (GASDESW)
- Databricks best practices: https://databricks.com/blog/
- LangChain agents: https://python.langchain.com/
- XGBoost documentation: https://xgboost.readthedocs.io/

## License

MIT License - See LICENSE file

---

**Last Updated:** Jan 28, 2026
