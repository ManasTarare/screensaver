# Installs (or removes) the Lakeside screensaver for the current Windows user.
#
#   powershell -ExecutionPolicy Bypass -File install_screensaver.ps1              # start after 1 minute
#   powershell -ExecutionPolicy Bypass -File install_screensaver.ps1 -Minutes 5   # start after 5 minutes
#   powershell -ExecutionPolicy Bypass -File install_screensaver.ps1 -Uninstall   # remove, restore power settings
#
# What it changes:
#   * your screensaver (Settings > Personalization > Lock screen > Screen saver):
#     Lakeside, the wait time, and "On resume, display logon screen" (from 'lock_when_closed' in settings.ini)
#   * if settings.ini turns the laptop off after a while, the power plan's "turn off screen" and
#     "sleep" timers are moved to just after that, so Windows doesn't cut the screensaver short.
#     Your old timers are saved in .power_backup.txt and put back by -Uninstall.
# Build the screensaver first with build_screensaver.bat.
param(
    [int]$Minutes = 1,
    [switch]$Uninstall
)

$desktop = 'HKCU:\Control Panel\Desktop'
$scr = Join-Path $PSScriptRoot 'Screensaver\lakeside\lakeside.scr'
$ini = Join-Path $PSScriptRoot 'settings.ini'
$backup = Join-Path $PSScriptRoot '.power_backup.txt'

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

function Get-PowerSeconds($sub, $setting) {
    $out = powercfg /query SCHEME_CURRENT $sub $setting
    $ac = ($out | Select-String 'Current AC Power Setting Index: (0x[0-9a-fA-F]+)').Matches[0].Groups[1].Value
    $dc = ($out | Select-String 'Current DC Power Setting Index: (0x[0-9a-fA-F]+)').Matches[0].Groups[1].Value
    return @([Convert]::ToInt32($ac, 16), [Convert]::ToInt32($dc, 16))
}

function Set-PowerSeconds($sub, $setting, $ac, $dc) {
    powercfg /setacvalueindex SCHEME_CURRENT $sub $setting $ac
    powercfg /setdcvalueindex SCHEME_CURRENT $sub $setting $dc
}

function Read-Setting($name, $default) {
    if (Test-Path $ini) {
        $line = Get-Content $ini | Where-Object { $_ -match "^\s*$name\s*=" } | Select-Object -First 1
        if ($line) { return ($line -split '=', 2)[1].Split(';')[0].Trim() }
    }
    return $default
}

if ($Uninstall) {
    Remove-ItemProperty -Path $desktop -Name 'SCRNSAVE.EXE' -ErrorAction SilentlyContinue
    Set-ItemProperty -Path $desktop -Name 'ScreenSaveActive' -Value '0'
    [ScreenSaverApi]::SystemParametersInfo($SPI_SETSCREENSAVEACTIVE, 0, [IntPtr]::Zero, $UPDATE_AND_TELL) | Out-Null
    if (Test-Path $backup) {
        $b = (Get-Content $backup -Raw).Trim() -split '\s+'
        Set-PowerSeconds SUB_VIDEO VIDEOIDLE $b[0] $b[1]
        Set-PowerSeconds SUB_SLEEP STANDBYIDLE $b[2] $b[3]
        Set-ItemProperty -Path $desktop -Name 'ScreenSaverIsSecure' -Value $b[4]
        powercfg /setactive SCHEME_CURRENT
        Remove-Item $backup
        Write-Host 'Power timers and lock setting restored.'
    }
    Write-Host 'Lakeside screensaver removed (screen saver set to None).'
    return
}

if (-not (Test-Path $scr)) {
    Write-Host "Not found: $scr"
    Write-Host 'Run build_screensaver.bat first.'
    exit 1
}
if ($Minutes -lt 1) { $Minutes = 1 }
$lock = (Read-Setting 'lock_when_closed' 'no') -match '^(yes|true|on|1)$'
$offAfter = [double](Read-Setting 'off_after_minutes' '60')
$offAction = Read-Setting 'off_action' 'hibernate'

# remember the current power timers once, so -Uninstall can put them back
if (-not (Test-Path $backup)) {
    $video = Get-PowerSeconds SUB_VIDEO VIDEOIDLE
    $sleep = Get-PowerSeconds SUB_SLEEP STANDBYIDLE
    $secure = (Get-ItemProperty -Path $desktop).ScreenSaverIsSecure
    if (-not $secure) { $secure = '0' }
    "$($video[0]) $($video[1]) $($sleep[0]) $($sleep[1]) $secure" | Set-Content $backup
}

# the screensaver itself
Set-ItemProperty -Path $desktop -Name 'SCRNSAVE.EXE' -Value $scr
Set-ItemProperty -Path $desktop -Name 'ScreenSaveActive' -Value '1'
Set-ItemProperty -Path $desktop -Name 'ScreenSaveTimeOut' -Value ([string]($Minutes * 60))
Set-ItemProperty -Path $desktop -Name 'ScreenSaverIsSecure' -Value $(if ($lock) { '1' } else { '0' })
[ScreenSaverApi]::SystemParametersInfo($SPI_SETSCREENSAVEACTIVE, 1, [IntPtr]::Zero, $UPDATE_AND_TELL) | Out-Null
[ScreenSaverApi]::SystemParametersInfo($SPI_SETSCREENSAVETIMEOUT, [uint32]($Minutes * 60), [IntPtr]::Zero, $UPDATE_AND_TELL) | Out-Null

# Windows' own timers: just after the screensaver's turn-off time (a safety net)
if ($offAfter -gt 0) {
    $secs = [int](($Minutes + $offAfter + 2) * 60)
    Set-PowerSeconds SUB_VIDEO VIDEOIDLE $secs $secs
    Set-PowerSeconds SUB_SLEEP STANDBYIDLE $secs $secs
    powercfg /setactive SCHEME_CURRENT
}

$now = Get-ItemProperty -Path $desktop
$video = Get-PowerSeconds SUB_VIDEO VIDEOIDLE
$sleep = Get-PowerSeconds SUB_SLEEP STANDBYIDLE
Write-Host 'Lakeside screensaver installed.'
Write-Host ("  screensaver     : " + $now.'SCRNSAVE.EXE')
Write-Host ("  starts after    : " + ([int]$now.ScreenSaveTimeOut / 60) + " minute(s) without keyboard or mouse")
Write-Host ("  password when you come back: " + $(if ($now.ScreenSaverIsSecure -eq '1') { 'yes' } else { 'no' }))
if ($offAfter -gt 0) {
    Write-Host ("  nobody back      : after $offAfter minutes it locks and the laptop does: $offAction")
}
Write-Host ("  Windows timers  : screen off " + ($video[0] / 60) + "/" + ($video[1] / 60) + " min, sleep " +
    ($sleep[0] / 60) + "/" + ($sleep[1] / 60) + " min (plugged in / battery)")
