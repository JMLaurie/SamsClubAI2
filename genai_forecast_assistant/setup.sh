#!/bin/bash
set -e
echo "==> Installing Python dependencies..."
pip install -r requirements.txt

echo ""
echo "==> Setup complete!"
echo ""
echo "Optional: Install Ollama for AI mode:"
echo "  curl -fsSL https://ollama.ai/install.sh | sh"
echo "  ollama pull llama3.2"
echo ""
echo "Run the app:"
echo "  streamlit run app.py"
