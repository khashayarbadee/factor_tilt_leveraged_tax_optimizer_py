$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$python = Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) {
    throw 'Install the Python environment using README.md first.'
}
& $python -m streamlit run app/streamlit_app.py --server.address=127.0.0.1 --server.port=8501
exit $LASTEXITCODE
