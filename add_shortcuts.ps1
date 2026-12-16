# Adds keyboard shortcuts for the screensaver, as Start menu shortcuts (Start > Screensaver):
#   Ctrl+Alt+S   start the screensaver now (the next scene in turn; any key closes it)
#   Ctrl+Alt+1   lakeside, with its song     (keys inside: N next scene, Space pause, M mute, Esc close)
#   Ctrl+Alt+2   terrace, with its song
#   Ctrl+Alt+3   Lord Vishnu, with its song
# Run it again after moving the folder. To remove them, delete Start > Screensaver.
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe  = Join-Path $here "Screensaver\lakeside\lakeside.exe"
$scr  = Join-Path $here "Screensaver\lakeside\lakeside.scr"
if (-not (Test-Path $exe)) { Write-Host "Build it first: build_screensaver.bat"; exit 1 }
$dir = Join-Path ([Environment]::GetFolderPath("Programs")) "Screensaver"
New-Item -ItemType Directory -Force $dir | Out-Null
$sh = New-Object -ComObject WScript.Shell
function Add-Link($name, $target, $arguments, $key) {
    $l = $sh.CreateShortcut((Join-Path $dir "$name.lnk"))
    $l.TargetPath = $target
    $l.Arguments = $arguments
    $l.WorkingDirectory = Split-Path -Parent $target
    $l.IconLocation = "$exe,0"
    $l.Hotkey = $key
    $l.Save()
    Write-Host ("  {0,-12} {1}" -f $key, $name)
}
Add-Link "Start screensaver now" $scr "/s" "CTRL+ALT+S"
Add-Link "Lakeside"    $exe "--scene lakeside" "CTRL+ALT+1"
Add-Link "Terrace"     $exe "--scene terrace"  "CTRL+ALT+2"
Add-Link "Lord Vishnu" $exe "--scene vishnu"   "CTRL+ALT+3"
Write-Host "Shortcuts added in Start > Screensaver."
