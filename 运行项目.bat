@echo off
chcp 65001 >nul
cd /d "D:\Documents\Trae-CN\temp_20261128_01\quant_rotation"
echo ================================================================
echo   量化交易系统：多因子资产轮动 + 市场择时
echo   正在运行回测，请稍候（约几秒到十几秒）...
echo ================================================================
echo.
"D:\Anaconda\python.exe" run.py
echo.
echo ================================================================
echo   运行完成！
echo   指标表在 results\data\metrics.csv
echo   图表在   results\figures\  （3张PNG）
echo ================================================================
echo.
pause
explorer "D:\Documents\Trae-CN\temp_20261128_01\quant_rotation\results"
