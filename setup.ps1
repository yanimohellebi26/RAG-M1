# setup.ps1 — Script d'installation pour RAG-M1 (Windows PowerShell)

Write-Host "🎓 RAG-M1 — Installation" -ForegroundColor Cyan
Write-Host "========================" -ForegroundColor Cyan

# 1. Vérifier Python
Write-Host "`n1️⃣  Vérification de Python..." -ForegroundColor Yellow
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Write-Host "   ❌ Python 3.11+ requis. Installez-le depuis https://python.org" -ForegroundColor Red
    exit 1
}
$pyVersion = & python --version 2>&1
Write-Host "   ✅ $pyVersion détecté" -ForegroundColor Green

# 2. Créer l'environnement virtuel
Write-Host "`n2️⃣  Création de l'environnement virtuel..." -ForegroundColor Yellow
if (-not (Test-Path ".venv")) {
    python -m venv .venv
    Write-Host "   ✅ .venv créé" -ForegroundColor Green
} else {
    Write-Host "   ✅ .venv existe déjà" -ForegroundColor Green
}

# Activer
& .\.venv\Scripts\Activate.ps1

# 3. Installer les dépendances
Write-Host "`n3️⃣  Installation des dépendances..." -ForegroundColor Yellow
pip install --upgrade pip -q
pip install -e ".[dev]" -q
Write-Host "   ✅ Dépendances installées" -ForegroundColor Green

# 4. Copier .env si nécessaire
Write-Host "`n4️⃣  Configuration..." -ForegroundColor Yellow
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "   ✅ .env créé depuis .env.example" -ForegroundColor Green
    Write-Host "   ⚠️  Éditez .env pour ajouter vos clés API" -ForegroundColor DarkYellow
} else {
    Write-Host "   ✅ .env existe déjà" -ForegroundColor Green
}

# 5. Vérifier Docker
Write-Host "`n5️⃣  Vérification de Docker..." -ForegroundColor Yellow
$docker = Get-Command docker -ErrorAction SilentlyContinue
if ($docker) {
    Write-Host "   ✅ Docker détecté" -ForegroundColor Green
    Write-Host "   Lancez Qdrant avec: docker compose up -d qdrant" -ForegroundColor Gray
} else {
    Write-Host "   ⚠️  Docker non détecté. Installez Docker pour Qdrant." -ForegroundColor DarkYellow
}

# 6. Vérifier Node.js
Write-Host "`n6️⃣  Vérification de Node.js (pour les serveurs MCP)..." -ForegroundColor Yellow
$node = Get-Command node -ErrorAction SilentlyContinue
if ($node) {
    $nodeVersion = & node --version
    Write-Host "   ✅ Node.js $nodeVersion détecté" -ForegroundColor Green
} else {
    Write-Host "   ⚠️  Node.js non détecté. Nécessaire pour les serveurs MCP." -ForegroundColor DarkYellow
}

# 7. Vérifier Copilot CLI
Write-Host "`n7️⃣  Vérification de Copilot CLI (facultative avec une clé Vertex AI ou OpenAI)..." -ForegroundColor Yellow
$copilot = Get-Command copilot -ErrorAction SilentlyContinue
if ($copilot) {
    $copilotVersion = & copilot --version
    Write-Host "   ✅ Copilot CLI $copilotVersion détecté" -ForegroundColor Green
    Write-Host "   Assurez-vous d'être connecté : copilot login" -ForegroundColor Gray
} else {
    Write-Host "   ⚠️  Copilot CLI non détecté. Mettez une clé Vertex AI ou OpenAI dans .env, ou installez-le via :" -ForegroundColor DarkYellow
    Write-Host "   https://docs.github.com/en/copilot/how-tos/set-up/install-copilot-cli" -ForegroundColor DarkYellow
}

Write-Host "`n✅ Installation terminée !" -ForegroundColor Green
Write-Host ""
Write-Host "Prochaines étapes :" -ForegroundColor Cyan
Write-Host "  1. Éditez .env avec vos clés API"
Write-Host "  2. Lancez Qdrant : docker compose up -d qdrant"
Write-Host "  3. Indexez les cours : rag-m1 index"
Write-Host "  4. Lancez le chat : rag-m1 chat"
Write-Host "  5. Ou lancez l'API : rag-m1 serve"
