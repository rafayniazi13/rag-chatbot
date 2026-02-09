#!/bin/bash

echo "🎨 Starting Streamlit Frontend..."
echo ""
echo "Make sure the API server is running first!"
echo "If not, run ./run.sh in another terminal"
echo ""

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

streamlit run streamlit_app.py
