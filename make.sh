#!/bin/bash

# ================================================
# Project Structure Creator for phishing-intelligence
# Run this script to automatically create the full folder structure + all files
# ================================================

PROJECT_DIR="phishing-intelligence"

echo "🚀 Creating project structure in: $(pwd)/${PROJECT_DIR}"

# Create all directories (using -p to avoid errors if they already exist)
mkdir -p "${PROJECT_DIR}/data/raw"
mkdir -p "${PROJECT_DIR}/data/processed"
mkdir -p "${PROJECT_DIR}/notebooks"
mkdir -p "${PROJECT_DIR}/src"
mkdir -p "${PROJECT_DIR}/results/plots"
mkdir -p "${PROJECT_DIR}/results/metrics"
mkdir -p "${PROJECT_DIR}/app"

# Create all files (empty files are fine for initial setup)
touch "${PROJECT_DIR}/notebooks/01_data_cleaning.ipynb"
touch "${PROJECT_DIR}/notebooks/02_eda.ipynb"
touch "${PROJECT_DIR}/notebooks/03_preprocessing.ipynb"
touch "${PROJECT_DIR}/notebooks/04_modeling.ipynb"

touch "${PROJECT_DIR}/src/preprocessing.py"
touch "${PROJECT_DIR}/src/feature_engineering.py"
touch "${PROJECT_DIR}/src/model.py"
touch "${PROJECT_DIR}/src/matcher.py"

touch "${PROJECT_DIR}/app/main.py"

touch "${PROJECT_DIR}/requirements.txt"
touch "${PROJECT_DIR}/README.md"

# Optional but recommended: .gitkeep files so empty directories are tracked in Git
touch "${PROJECT_DIR}/data/raw/.gitkeep"
touch "${PROJECT_DIR}/data/processed/.gitkeep"
touch "${PROJECT_DIR}/results/plots/.gitkeep"
touch "${PROJECT_DIR}/results/metrics/.gitkeep"

echo "✅ Project structure created successfully!"
echo ""
echo "📁 Your folder is ready at: $(pwd)/${PROJECT_DIR}"
echo "Next steps:"
echo "   1. cd ${PROJECT_DIR}"
echo "   2. code .                  # opens the project in VS Code"
echo "   3. Open requirements.txt and add your packages"
echo "   4. Start Jupyter: jupyter notebook"