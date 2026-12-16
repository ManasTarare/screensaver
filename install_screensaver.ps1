# Installs (or removes) the Lakeside screensaver for the current Windows user.
#
#   powershell -ExecutionPolicy Bypass -File install_screensaver.ps1              # install, 5 minutes
#   powershell -ExecutionPolicy Bypass -File install_screensaver.ps1 -Minutes 10  # install, 10 minutes
#   powershell -ExecutionPolicy Bypass -File install_screensaver.ps1 -Uninstall   # back to no screensaver
#
# It only changes your own screensaver settings (the same ones as Settings >
# Personalization > Lock screen > Screen saver). Build the screensaver first
# with build_screensaver.bat.
param(
    [int]$Minutes = 5,
    [switch]$Uninstall
)

$desktop = 'HKCU:\Control Panel\Desktop'
$scr = Join-Path $PSScriptRoot 'Screensaver\lakeside\lakeside.scr'

Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class ScreenSaverApi {
    [DllImport("user32.dll", SetLastError = true)]
    public static extern bool SystemParametersInfo(uint action, uint param, IntPtr vparam, uint flags);
}
'@
$SPI_SETSCREENSAVETIMEOUT = 0x000F
$SPI_SETSCREENSAVEACTIVE = 0x0011
$UPDATE_AND_TELL = 3          # save to the registry and tell running programs

if ($Uninstall) {
    Remove-ItemProperty -Path $desktop -Name 'SCRNSAVE.EXE' -ErrorAction SilentlyContinue
    Set-ItemProperty -Path $desktop -Name 'ScreenSaveActive' -Value '0'
    [ScreenSaverApi]::SystemParametersInfo($SPI_SETSCREENSAVEACTIVE, 0, [IntPtr]::Zero, $UPDATE_AND_TELL) | Out-Null
    Write-Host 'Lakeside screensaver removed (screen saver set to None).'
    return
}

if (-not (Test-Path $scr)) {
    Write-Host "Not found: $scr"
    Write-Host 'Run build_screensaver.bat first.'
    exit 1
}
if ($Minutes -lt 1) { $Minutes = 1 }

Set-ItemProperty -Path $desktop -Name 'SCRNSAVE.EXE' -Value $scr
Set-ItemProperty -Path $desktop -Name 'ScreenSaveActive' -Value '1'
Set-ItemProperty -Path $desktop -Name 'ScreenSaveTimeOut' -Value ([string]($Minutes * 60))
[ScreenSaverApi]::SystemParametersInfo($SPI_SETSCREENSAVEACTIVE, 1, [IntPtr]::Zero, $UPDATE_AND_TELL) | Out-Null
[ScreenSaverApi]::SystemParametersInfo($SPI_SETSCREENSAVETIMEOUT, [uint32]($Minutes * 60), [IntPtr]::Zero, $UPDATE_AND_TELL) | Out-Null

$now = Get-ItemProperty -Path $desktop
Write-Host 'Lakeside screensaver installed.'
Write-Host ("  screensaver : " + $now.'SCRNSAVE.EXE')
Write-Host ("  active      : " + $now.ScreenSaveActive)
Write-Host ("  starts after: " + ([int]$now.ScreenSaveTimeOut / 60) + " minutes without keyboard or mouse")
Write-Host ("  lock screen on resume: " + $(if ($now.ScreenSaverIsSecure -eq '1') { 'yes' } else { 'no' }))
