# Frontend - Docker Application

Repository

git clone https://gitlab.aezion.com/Kambala.Jathin/esther-integrated-chatbot.git
cd esther-integrated-chatbot


## Build Docker Image

docker build -t integrated-chatbot .


## Run Docker Container docker run -d -- rm -p 5137:80 integrated-chatbot


## Ports to Expose

· 5137 -> 80 (Frontend Application)


# RAG Agent

Repository

git clone https://gitlab.aezion.com/ester-ai/ai-document-agent.git
cd ai-document-agent

Create & Activate Virtual Environment

python -m venv venv
source venv/bin/activate


# Install Dependencies

pip install -r requirements.txt


# Start FastAPI Server

uvicorn api:app -- host 0.0.0.0 -- port 8000

<!-- PageBreak -->


# Ports to Expose

· 8000 (RAG Agent API)
☒


# SQL Agent


## Ports to Expose

The SQL Agent requires the following ports:

☒

· 5000

☒
· 5001

· 5022
☒

· 5030
☒

· 5003
☒
