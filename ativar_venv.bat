@echo off
cd /d "%~dp0"

REM Verifica se a pasta venv existe, senão cria
if not exist venv (
    echo Criando ambiente virtual...
    python -m venv venv
)

REM Ativa o ambiente virtual
call venv\Scripts\activate.bat


REM Faz a pergunta ao usuário
set /p INSTALAR_REQ=Deseja instalar os requisitos do requirements.txt? (s/n): 

if /i "%INSTALAR_REQ%"=="s" (
    echo Instalando dependencias do requirements.txt...
    pip install -r requirements.txt
	
) else (
    echo Instalacao de dependências ignorada.
)

REM Atualizando pip
call python.exe -m pip install --upgrade pip

REM Mantém o terminal aberto para uso posterior
cmd /k
