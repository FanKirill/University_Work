@echo off
setlocal
cd /d "%~dp0"
"%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /platform:anycpu /optimize+ /codepage:65001 /out:StudyGPT.exe /resource:weights.bin,weights.bin /r:System.Windows.Forms.dll /r:System.Drawing.dll Net.cs Demo.cs
