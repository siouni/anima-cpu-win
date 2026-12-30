@echo off
setlocal
set "PSModulePath=%SystemRoot%\System32\WindowsPowerShell\v1.0\Modules;%ProgramFiles%\WindowsPowerShell\Modules"
pushd "%~dp0"
if errorlevel 1 exit /b 1
if "%~1"=="" (
  "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0package-win.ps1" -OutputDirectory "%~dp0dist"
) else (
  "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0package-win.ps1" %*
)
set "rc=%errorlevel%"
popd
if not "%rc%"=="0" echo Failed with exit code %rc%.
if "%~1"=="" pause
exit /b %rc%
