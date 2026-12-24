@echo off
chcp 65001 >nul
setlocal
set "SRC=%~dp0"
set "JUNC=D:\_fleetface_build"
if exist "%JUNC%" rmdir "%JUNC%"
mklink /J "%JUNC%" "%SRC:~0,-1%" >nul

for /d %%D in ("C:\Program Files\Eclipse Adoptium\jdk-17*") do set "JAVA_HOME=%%D"
set "ANDROID_HOME=%LOCALAPPDATA%\Android\Sdk"
set "PATH=%JAVA_HOME%\bin;%PATH%"
set "GRADLE=%USERPROFILE%\.gradle-dist\gradle-8.10.2\bin\gradle.bat"

cd /d "%JUNC%"
call "%GRADLE%" :app-android-box:assembleDebug :app-owner-mobile:assembleDebug --no-daemon
set "ERR=%ERRORLEVEL%"

cd /d "%SRC%"
rmdir "%JUNC%" >nul 2>&1

if %ERR% EQU 0 (
    if not exist "..\releases" mkdir "..\releases"
    copy /Y "app-android-box\build\outputs\apk\debug\app-android-box-debug.apk" "..\releases\1_AndroidBox_DriverMonitor.apk" >nul
    copy /Y "app-owner-mobile\build\outputs\apk\debug\app-owner-mobile-debug.apk" "..\releases\2_OwnerPhone_MonitorApp.apk" >nul
    echo.
    echo BUILD THANH CONG! 2 file APK nam tai thu muc releases\
) else (
    echo BUILD LOI! Ma loi: %ERR%
)
pause
