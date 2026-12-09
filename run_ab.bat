@echo off
setlocal
cd /d "%~dp0"

REM ===========================================================================
REM  Builds newton_ab.cpp and generates p{p}a{a}b{b}.h5 for ONE (p, a, b).
REM
REM    run_ab.bat 1009 3 7      generate for p=1009, a=3, b=7
REM    run_ab.bat               ask for p, a, b interactively
REM
REM  ASCII ONLY. Do not put Japanese text in this file - cmd.exe reads .bat
REM  as CP932 and mis-parses UTF-8 bytes as commands.
REM ===========================================================================

REM Set to 1 to run analyze_ab.py automatically after generating.
set RUN_ANALYSIS=1

echo === Newton over F_p : single (p,a,b) ===
echo.

REM --- Prefer MSYS2's g++ if it is installed (it ships HDF5 too) -------------
set "MSYS_BIN="
if exist "C:\msys64\mingw64\bin\g++.exe" set "MSYS_BIN=C:\msys64\mingw64\bin"
if not defined MSYS_BIN if exist "C:\msys64\ucrt64\bin\g++.exe" set "MSYS_BIN=C:\msys64\ucrt64\bin"

if defined MSYS_BIN (
    echo Using MSYS2 at %MSYS_BIN%
    set "PATH=%MSYS_BIN%;%PATH%"
    goto :use_gcc
)

where g++ >nul 2>&1
if %errorlevel%==0 goto :use_gcc

where cl >nul 2>&1
if %errorlevel%==0 goto :use_msvc

echo [ERROR] No C++ compiler found.
goto :help_install

REM ---------------------------------------------------------------------------
:use_gcc
echo [1/3] compiling with g++ ...
g++ -O2 -std=c++17 -o newton_ab.exe newton_ab.cpp -lhdf5
if errorlevel 1 goto :help_install
goto :run

REM ---------------------------------------------------------------------------
:use_msvc
echo [1/3] compiling with MSVC ...
if "%HDF5_DIR%"=="" set "HDF5_DIR=C:\Program Files\HDF_Group\HDF5\1.14.4"
if not exist "%HDF5_DIR%\include\hdf5.h" (
    echo [ERROR] hdf5.h not found under "%HDF5_DIR%"
    echo         Set HDF5_DIR to your HDF5 install folder, or use MSYS2.
    goto :help_install
)
cl /nologo /EHsc /O2 /utf-8 /std:c++17 /DH5_BUILT_AS_DYNAMIC_LIB ^
   newton_ab.cpp /I"%HDF5_DIR%\include" /Fe:newton_ab.exe /Fo:newton_ab.obj ^
   /link /LIBPATH:"%HDF5_DIR%\lib" hdf5.lib
if errorlevel 1 goto :help_install
set "PATH=%HDF5_DIR%\bin;%PATH%"
goto :run

REM ---------------------------------------------------------------------------
:help_install
echo.
echo --------------------------------------------------------------------
echo  HDF5 is missing. Easiest fix - install MSYS2 and its HDF5 package.
echo  Run these in an ADMINISTRATOR command prompt, in order:
echo.
echo    winget install -e --id MSYS2.MSYS2
echo.
echo    C:\msys64\msys2_shell.cmd -defterm -no-start -mingw64 -c "pacman -Syu --noconfirm"
echo.
echo    C:\msys64\msys2_shell.cmd -defterm -no-start -mingw64 -c "pacman -S --noconfirm mingw-w64-x86_64-gcc mingw-w64-x86_64-hdf5"
echo.
echo  Then run this run_ab.bat again. It finds MSYS2 automatically.
echo --------------------------------------------------------------------
exit /b 1

REM ---------------------------------------------------------------------------
:run
echo [2/3] generating ...
echo.
REM %* forwards "p a b" if given; with no args the program asks interactively.
newton_ab.exe %*
if errorlevel 1 (
    echo.
    echo [ERROR] newton_ab.exe failed.
    exit /b 1
)

if not "%RUN_ANALYSIS%"=="1" goto :done

echo.
echo [3/3] analysing the newest file ...
echo.
where python >nul 2>&1
if errorlevel 1 (
    echo [skip] python not found on PATH.
    echo        Run it yourself later:  python analyze_ab.py
    goto :done
)
REM No filename argument: analyze_ab.py picks the most recently written .h5
python analyze_ab.py
if errorlevel 1 (
    echo.
    echo [ERROR] analyze_ab.py failed.
    echo         Missing packages?  pip install h5py numpy matplotlib
    exit /b 1
)

:done
echo.
echo Files here:
dir /b *.h5 2>nul
echo.
echo done.
endlocal
