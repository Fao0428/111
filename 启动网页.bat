@echo off
chcp 65001 >nul
cd /d "D:\Documents\Trae-CN\temp_20261128_01\quant_rotation"
echo ================================================================
echo   量化交易系统 · 网页版启动中...
echo   稍后会自动打开浏览器（如未自动打开，请手动访问）
echo   浏览器地址：http://127.0.0.1:5000
echo   关闭此黑窗口即可停止服务
echo ================================================================
echo.
"D:\Anaconda\python.exe" web\app.py
pause
