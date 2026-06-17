@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "CONDA_EXE=C:\ProgramData\anaconda3\Scripts\conda.exe"
set "TEX_FILE=%SCRIPT_DIR%CS340_Final_Project_PreSlides.tex"
set "OUT_DIR=%SCRIPT_DIR%build_slides"
set "PDF_NAME=CS340_Final_Project_PreSlides.pdf"

if not exist "%CONDA_EXE%" (
  echo Cannot find conda: %CONDA_EXE%
  exit /b 1
)

if not exist "%TEX_FILE%" (
  echo Cannot find tex file: %TEX_FILE%
  exit /b 1
)

if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

"%CONDA_EXE%" run -n ce tectonic "%TEX_FILE%" --outdir "%OUT_DIR%"
if errorlevel 1 (
  echo Beamer PDF compilation failed.
  exit /b 1
)

copy /Y "%OUT_DIR%\%PDF_NAME%" "%SCRIPT_DIR%%PDF_NAME%" >nul 2>nul
if errorlevel 1 (
  copy /Y "%OUT_DIR%\%PDF_NAME%" "%SCRIPT_DIR%CS340_Final_Project_PreSlides_updated.pdf" >nul
  echo Main PDF may be open. Wrote "%SCRIPT_DIR%CS340_Final_Project_PreSlides_updated.pdf"
) else (
  echo Wrote "%SCRIPT_DIR%%PDF_NAME%"
)
endlocal
