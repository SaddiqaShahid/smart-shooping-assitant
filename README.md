# 🛍️ Intelligent Shopping Advisor

An AI-powered multi-agent shopping recommendation system built with LangGraph, Claude API, and Streamlit.

---

## 🏗️ Architecture

```
User Query → [Preference Agent] → [Retrieval Agent] → [Comparison Agent] → [Recommendation Agent]
                 ↓ (LangGraph StateGraph with conditional edges & error handling)
                    Streamlit UI with Interactive Avatar (Zara)
```

### Agent Pipeline

| Agent | Role |
|---|---|
| **Preference Agent** | Extracts budget, category, features from natural language |
| **Retrieval Agent** | Filters products from dataset by budget, category, feature relevance |
| **Comparison Agent** | Multi-criteria scoring: rating, value, features, relevance |
| **Recommendation Agent** | Generates ranked top-5 with AI explanations |

---

## 🚀 Setup & Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your open ai API Key

The app uses the open ai  API. Set your key as an environment variable:

set OPENAI_API_KEY=your_api_key_here



### 3. Run the app

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📁 Project Structure

```
shopping_advisor/
│
├── app.py                          # Streamlit UI with avatar
├── agents/
│   ├── __init__.py
│   ├── preference_agent.py         # NLP preference extraction
│   ├── retrieval_agent.py          # Product filtering & scoring
│   ├── comparison_agent.py         # Multi-criteria ranking
│   └── recommendation_agent.py    # AI explanation generation
│
├── graph/
│   └── workflow.py                 # LangGraph StateGraph orchestration
│
├── data/
│   └── products.json               # 15 realistic products (phones, laptops, audio)
│
├── utils/
│   └── helpers.py                  # Shared utilities
│
├── requirements.txt
└── README.md
```

---

## 💬 Example Queries

- `"Best smartphone under 100,000 PKR"`
- `"Gaming laptop under 200,000 PKR with RTX GPU"`
- `"Laptop for programming and design under 3 lakh"`
- `"Noise cancelling headphones under 50,000 PKR"`
- `"Best value phone with good camera and battery"`

---

## 🎨 Features

- **Multi-agent LangGraph pipeline** with state management and conditional routing
- **Avatar assistant "Zara"** with dynamic states (thinking, happy, concerned)
- **Structured comparison table** with scores and links
- **AI-generated explanations** personalized to user preferences
- **Pros/cons cards** for each recommendation
- **Debug tab** showing intermediate agent outputs
- **Fallback logic** for missing/ambiguous inputs
- **15 product dataset** covering smartphones, laptops, and headphones

---

## ⚙️ How the Scoring Works

The Comparison Agent uses weighted multi-criteria scoring:

| Criterion | Weight (default) | Description |
|---|---|---|
| Rating score | 25% | Normalized product rating |
| Price value | 25% | Lower price = higher value score |
| Feature match | 30% | How well features match preferences |
| Relevance | 20% | From retrieval-stage semantic matching |

Weights adjust dynamically based on user's stated priority (performance, battery, camera, price, etc.)

---

## 🔧 Configuration

Edit `data/products.json` to add more products. Each product requires:

```json
{
  "id": "P001",
  "name": "Product Name",
  "brand": "Brand",
  "price": 99999,
  "category": "smartphone|laptop|headphones|tablet|camera",
  "rating": 4.5,
  "specifications": {},
  "key_features": ["Feature 1", "Feature 2"],
  "pros": ["Pro 1", "Pro 2"],
  "cons": ["Con 1"],
  "url": "https://...",
  "image_url": "https://...",
  "tags": ["budget", "gaming", "camera"]
}
```
