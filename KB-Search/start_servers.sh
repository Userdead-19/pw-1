#!/bin/bash

# Start FastAPI KB Search service
gnome-terminal -- bash -c "uvicorn kb-search:app --host 127.0.0.1 --port 8080; exec bash"

# Start LLM model service
gnome-terminal -- bash -c "cd LLM && uvicorn model:app --host 127.0.0.1 --port 8081; exec bash"

# Start ngrok tunnel for port 8081
gnome-terminal -- bash -c "ngrok http 8081; exec bash"
