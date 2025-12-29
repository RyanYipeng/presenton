@echo off
chcp 65001 >nul
echo ========================================
echo   Presenton - AI Presentation Generator
echo ========================================
echo.

REM 设置工作目录
set SCRIPT_DIR=%~dp0
set APP_DATA_DIRECTORY=%SCRIPT_DIR%app_data
set TEMP_DIRECTORY=%SCRIPT_DIR%temp
set USER_CONFIG_PATH=%SCRIPT_DIR%app_data\user_config.json

REM 创建必要的目录
if not exist "%APP_DATA_DIRECTORY%" mkdir "%APP_DATA_DIRECTORY%"
if not exist "%TEMP_DIRECTORY%" mkdir "%TEMP_DIRECTORY%"

REM 可选：配置 LLM 和图片生成（取消注释并填入你的 API Key）
REM set LLM=openai
REM set OPENAI_API_KEY=your_api_key_here
REM set IMAGE_PROVIDER=pexels
REM set PEXELS_API_KEY=your_pexels_key_here

echo Starting FastAPI backend on port 8000...
start "Presenton Backend" cmd /k "cd /d %SCRIPT_DIR%servers\fastapi && set APP_DATA_DIRECTORY=%APP_DATA_DIRECTORY% && set TEMP_DIRECTORY=%TEMP_DIRECTORY% && set USER_CONFIG_PATH=%USER_CONFIG_PATH% && .venv\Scripts\python.exe server.py --port 8000"

echo Waiting for backend to start...
timeout /t 10 /nobreak > nul

echo Starting Next.js frontend on port 3000...
start "Presenton Frontend" cmd /k "cd /d %SCRIPT_DIR%servers\nextjs && set USER_CONFIG_PATH=%USER_CONFIG_PATH% && npm run dev"

echo.
echo ========================================
echo   Presenton is starting...
echo   Backend: http://localhost:8000
echo   Frontend: http://localhost:3000
echo ========================================
echo.
echo Press any key to open the browser...
pause > nul
start http://localhost:3000
