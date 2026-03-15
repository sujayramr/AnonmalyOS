# AnomalyOS — MERN + FastAPI Stack

## Architecture

```
React (port 3000)
    ↓ HTTP
Node.js / Express (port 5000)  ←→  MongoDB (port 27017)
    ↓ HTTP
Python / FastAPI (port 8000)
    ↓
ML Pipeline (Drain3, SBERT, IF, Autoencoder, SHAP, LangGraph)
```

## Project Structure

```
AnomalyOS_MERN/
├── backend-python/
│   ├── main.py              ← FastAPI ML server
│   └── requirements.txt
├── backend-node/
│   ├── server.js            ← Express gateway + MongoDB
│   ├── package.json
│   └── .env
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── index.js
│   │   ├── index.css
│   │   ├── components/
│   │   │   ├── ui/
│   │   │   │   ├── Layout.jsx
│   │   │   │   ├── Primitives.jsx
│   │   │   │   └── DropZone.jsx
│   │   │   ├── charts/
│   │   │   │   └── Charts.jsx
│   │   │   └── pages/
│   │   │       ├── Dashboard.jsx
│   │   │       └── History.jsx
│   │   └── ...
│   ├── public/index.html
│   ├── package.json
│   ├── tailwind.config.js
│   └── postcss.config.js
└── README.md
```

## Setup — Step by Step

### 1. Python backend

```powershell
cd backend-python
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Copy your existing `src/` folder and `models/` folder and `drain3.ini`
from your AnomalyOS_v2 project into the root of this folder:

```
AnomalyOS_MERN/
├── src/           ← copy from AnomalyOS_v2/src
├── models/        ← copy from AnomalyOS_v2/models
├── drain3.ini     ← copy from AnomalyOS_v2/drain3.ini
├── output/        ← created automatically
```

Set your Groq API key in `src/agents/rca_agent.py`:
```python
GROQ_API_KEY = "gsk_your_key_here"
```

Start Python server:
```powershell
cd backend-python
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. MongoDB

Download and install MongoDB Community from https://www.mongodb.com/try/download/community

Start MongoDB (it starts automatically on Windows after install).
Default URI: `mongodb://localhost:27017/anomalyos`

### 3. Node.js backend

```powershell
cd backend-node
npm install
npm run dev
```

### 4. React frontend

```powershell
cd frontend
npm install
npm start
```

Open http://localhost:3000

## All libraries to install

### Python (pip)
```
fastapi uvicorn[standard] python-multipart
numpy pandas scipy drain3
sentence-transformers transformers huggingface_hub tokenizers
scikit-learn torch river shap matplotlib
langgraph langchain langchain-community langchain-groq groq
```

### Node.js (npm) — backend-node
```
express cors multer axios mongoose form-data dotenv
```
Dev: `nodemon`

### React (npm) — frontend
```
react react-dom react-router-dom
framer-motion lucide-react
recharts react-dropzone
axios
```
Dev: `tailwindcss postcss autoprefixer react-scripts`

## How the flow works

1. User uploads `.log` file in React → POST to Node `/api/analyse`
2. Node forwards the file to Python FastAPI `/analyse`
3. Python runs the 7-step ML pipeline and returns full JSON
4. Node saves result to MongoDB and returns JSON to React
5. React renders charts, tables, and incident report
