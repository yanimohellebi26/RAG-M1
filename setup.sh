#!/usr/bin/env bash
# setup.sh — Script d'installation pour RAG-M1
set -euo pipefail

echo "🎓 RAG-M1 — Installation"
echo "========================"

# 1. Vérifier Python
echo ""
echo "1️⃣  Vérification de Python..."
if ! command -v python &>/dev/null && ! command -v python3 &>/dev/null; then
    echo "❌ Python 3.11+ requis. Installez-le depuis https://python.org"
    exit 1
fi
PYTHON=$(command -v python3 || command -v python)
PY_VERSION=$($PYTHON --version 2>&1 | grep -oP '\d+\.\d+')
echo "   ✅ Python $PY_VERSION détecté"

# 2. Créer l'environnement virtuel
echo ""
echo "2️⃣  Création de l'environnement virtuel..."
if [ ! -d ".venv" ]; then
    $PYTHON -m venv .venv
    echo "   ✅ .venv créé"
else
    echo "   ✅ .venv existe déjà"
fi

# Activer
source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate 2>/dev/null

# 3. Installer les dépendances
echo ""
echo "3️⃣  Installation des dépendances..."
pip install --upgrade pip -q
pip install -e ".[dev]" -q
echo "   ✅ Dépendances installées"

# 4. Copier .env si nécessaire
echo ""
echo "4️⃣  Configuration..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "   ✅ .env créé depuis .env.example"
    echo "   ⚠️  Éditez .env pour ajouter vos clés API"
else
    echo "   ✅ .env existe déjà"
fi

# 5. Vérifier Docker
echo ""
echo "5️⃣  Vérification de Docker..."
if command -v docker &>/dev/null; then
    echo "   ✅ Docker détecté"
    echo "   Lancez Qdrant avec: docker compose up -d qdrant"
else
    echo "   ⚠️  Docker non détecté. Installez Docker pour Qdrant."
    echo "   Ou lancez Qdrant manuellement: https://qdrant.tech/documentation/quick-start/"
fi

# 6. Vérifier Node.js (pour les MCP servers)
echo ""
echo "6️⃣  Vérification de Node.js (pour les serveurs MCP)..."
if command -v node &>/dev/null; then
    NODE_VERSION=$(node --version)
    echo "   ✅ Node.js $NODE_VERSION détecté"
else
    echo "   ⚠️  Node.js non détecté. Nécessaire pour les serveurs MCP."
    echo "   Installez depuis https://nodejs.org"
fi

# 7. Vérifier Copilot CLI
echo ""
echo "7️⃣  Vérification de Copilot CLI (facultative avec une clé Vertex AI ou OpenAI)..."
if command -v copilot &>/dev/null; then
    COPILOT_VERSION=$(copilot --version)
    echo "   ✅ Copilot CLI $COPILOT_VERSION détecté"
    echo "   Assurez-vous d'être connecté : copilot login"
else
    echo "   ⚠️  Copilot CLI non détecté. Mettez une clé Vertex AI ou OpenAI dans .env, ou installez-le via :"
    echo "   https://docs.github.com/en/copilot/how-tos/set-up/install-copilot-cli"
fi

echo ""
echo "✅ Installation terminée !"
echo ""
echo "Prochaines étapes :"
echo "  1. Éditez .env avec vos clés API"
echo "  2. Lancez Qdrant : docker compose up -d qdrant"
echo "  3. Indexez les cours : rag-m1 index"
echo "  4. Lancez le chat : rag-m1 chat"
echo "  5. Ou lancez l'API : rag-m1 serve"
