Set sh = CreateObject("WScript.Shell")
sh.Run """" & Replace(WScript.ScriptFullName, "jalankan_dashboard_tersembunyi.vbs", "jalankan_dashboard.bat") & """", 0, False
