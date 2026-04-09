# 🛍️ Intelligent Shopping Advisor

**An AI-powered multi-agent shopping recommendation system built with LangGraph, OpenAI API, and Streamlit.**

---

## 🏗️ Architecture


User Query → Preference Agent → Retrieval Agent → Comparison Agent → Recommendation Agent
↓
LangGraph StateGraph (conditional routing + error handling)
↓
Streamlit UI (Avatar Assistant: Zara)


---

## 🤖 Agent Pipeline

| Agent | Role |
|------|------|
| **Preference Agent** | Extracts budget, category, and user preferences from natural language |
| **Retrieval Agent** | Filters relevant products from dataset |
| **Comparison Agent** | Performs multi-criteria scoring (rating, price, features) |
| **Recommendation Agent** | Generates ranked recommendations with explanations |

---

## 🚀 Setup & Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
2. Set OpenAI API Key
set OPENAI_API_KEY=your_api_key_here
3. Run the application
streamlit run app.py

Open browser:

http://localhost:8501
```
---

## 📁 Project Structure
shopping_advisor/
│
├── app.py
├── agents/
│   ├── preference_agent.py
│   ├── retrieval_agent.py
│   ├── comparison_agent.py
│   └── recommendation_agent.py
│   └── rainforest_agent.py
│   └── scraping agent.py
│
├── graph/
│   └── workflow.py
│
├── data/
│   └── products.json
│   └── products.db
│
├── utils/
│   └── helpers.py
│
├── requirements.txt
└── README.md

---

## 💬 Example Queries
Best smartphone under 100,000 PKR
Gaming laptop under 200,000 PKR with RTX GPU
Laptop for programming and design under 3 lakh
Noise cancelling headphones under 50,000 PKR
Best camera phone with strong battery
---

## 🎨 Features
Multi-agent LangGraph workflow
Interactive Streamlit UI
Avatar assistant (Zara) with dynamic states
AI-generated explanations
Structured comparison table
Pros & cons analysis
Debugging panel for intermediate outputs
Fallback handling for unclear queries
Expandable product dataset


Add or edit products in:

data/products.json

Example:

{
  "id": "P001",
  "name": "Product Name",
  "brand": "Brand",
  "price": 99999,
  "category": "smartphone",
  "rating": 4.5,
  "specifications": {},
  "key_features": ["Feature 1", "Feature 2"],
  "pros": ["Pro 1", "Pro 2"],
  "cons": ["Con 1"],
  "url": "https://example.com",
  "image_url": "https://example.com/image.jpg",
  "tags": ["budget", "gaming"]
}



---

## 🔗 Technologies Used
LangGraph
LangChain
OpenAI API
Streamlit
Python
JSON (Dataset storage)
