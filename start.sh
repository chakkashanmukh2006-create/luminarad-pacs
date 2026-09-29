#!/usr/bin/env bash
# ==============================================================================
# LuminaRad PACS - Clinical Diagnostics & 5-Year Prognosis Suite
# Full-Stack Localhost Startup Script (FastAPI Backend + Vite React Frontend)
# ==============================================================================

set -e

# Change to script directory
cd "$(dirname "$0")"

echo ""
echo "🩻 ======================================================"
echo "   LuminaRad PACS - Connected Localhost Environment"
echo "=========================================================="
echo ""

# Verify Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is required but not found in PATH."
    exit 1
fi

# Verify Node
if ! command -v node &> /dev/null; then
    echo "❌ Node.js is required but not found in PATH."
    exit 1
fi

echo "🟢 Environment Check Passed:"
echo "   • Python: $(python3 --version)"
echo "   • Node:   $(node --version)"
echo ""
echo "🚀 Starting Full-Stack Application..."
echo "   • Backend API:        http://localhost:8008"
echo "   • Swagger API Docs:   http://localhost:8008/docs"
echo "   • Frontend PACS App:  http://localhost:5173"
echo ""
echo "Press Ctrl+C at any time to cleanly stop both servers."
echo "----------------------------------------------------------"
echo ""

# Run both concurrent processes
npm run dev:all
