# Runs on the build machine only: installs an "older" version, then the new one, and checks the change-over.
#   -Case silent: older version open while the new one installs unattended; then self-test and uninstall
#   -Case visible: clicks through the installer like a person and photographs every step
param([string]$Case, [string]$Old, [string]$New, [string]$Shots)
$ErrorActionPreference = 'Stop'
$app = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{B7D2F0C4-51E9-4C0B-9A36-2E8F4D7A1C93}_is1'
$dir = "$env:LOCALAPPDATA\Programs\PortraitAI Studio"
$exe = "$dir\PortraitAIStudio.exe"
$log = "$env:RUNNER_TEMP\setup.log"
$zip = "$env:USERPROFILE\Downloads\PortraitAIStudio-windows\PortraitAIStudio"   # as unzipped by Explorer
New-Item -Force -ItemType Directory $Shots | Out-Null
function LogHas($text) { (Test-Path $log) -and (Select-String -Path $log -SimpleMatch $text -Quiet) }

$p = Start-Process $Old '/VERYSILENT','/SUPPRESSMSGBOXES' -Wait -PassThru
if ($p.ExitCode -ne 0 -or (Get-ItemProperty $app).DisplayVersion -ne '0.9.0') { throw 'older version did not install' }
Set-Content "$dir\my photo.txt" 'mine'                      # a file the user saved next to the app
Set-Content "$dir\_internal\old-marker.txt" 'x'
New-Item -Force -ItemType Directory "$zip\_internal\models" | Out-Null
Set-Content "$zip\PortraitAIStudio.exe" 'x'; Set-Content "$zip\_internal\models\retouch_unet.onnx" 'x'
Set-Content "$zip\my edit.txt" 'mine'

if ($Case -eq 'silent') {
  Start-Process $exe; Start-Sleep 8
  if (-not (Get-Process PortraitAIStudio -ErrorAction Ignore)) { throw 'the older version did not stay open' }
  $p = Start-Process $New '/VERYSILENT','/SUPPRESSMSGBOXES',"/LOG=`"$log`"" -Wait -PassThru
  if ($p.ExitCode -ne 0) { Get-Content $log -Tail 40; throw 'install failed' }
  if (-not (LogHas 'Closing PortraitAI Studio')) { throw 'the open app was not closed' }
  if (-not (Test-Path "$zip\PortraitAIStudio.exe")) { throw 'unzipped copy deleted without asking' }
} else {
  Add-Type -AssemblyName System.Windows.Forms, System.Drawing
  $shell = New-Object -ComObject WScript.Shell
  $p = Start-Process $New "/LOG=`"$log`"" -PassThru
  $answered = $false; $after = 0; $clock = [Diagnostics.Stopwatch]::StartNew()
  for ($i = 0; $clock.Elapsed.TotalMinutes -lt 6 -and $after -lt 5; $i++) {
    Start-Sleep -Milliseconds 700
    $b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
    $bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height
    $g = [System.Drawing.Graphics]::FromImage($bmp); $g.CopyFromScreen(0, 0, 0, 0, $bmp.Size)
    $bmp.Save(("{0}\{1:d3}.png" -f $Shots, $i)); $g.Dispose(); $bmp.Dispose()
    if (LogHas 'Installation process succeeded') { $after++ }
    elseif (LogHas 'Unzipped copy found') {
      if (-not $answered -and $shell.AppActivate('Setup')) { $shell.SendKeys('%y'); $answered = $true }
    } elseif (-not (LogHas 'Uninstalling version') -and $i % 4 -eq 3 -and $shell.AppActivate('Setup - PortraitAI Studio')) {
      $shell.SendKeys('{ENTER}')
    }
  }
  Get-Process 'PortraitAIStudio-windows-setup*' -ErrorAction Ignore | Stop-Process -Force
  if (-not (LogHas 'Installation process succeeded')) { if (Test-Path $log) { Get-Content $log -Tail 40 }; throw 'install did not finish' }
  if ((Test-Path "$zip\PortraitAIStudio.exe") -or (Test-Path "$zip\_internal")) { throw 'unzipped copy not deleted' }
}
Select-String -Path $log -Pattern 'Closing PortraitAI|Uninstalling version|Unzipped copy|older version is gone' | ForEach-Object Line
if (-not (LogHas 'Uninstalling version 0.9.0')) { throw 'the uninstall step did not run' }
$v = (Get-ItemProperty $app).DisplayVersion
if ($v -eq '0.9.0') { throw 'older version still registered' }
if (Test-Path "$dir\_internal\old-marker.txt") { "note: a file unknown to the uninstaller was left alone" }
if (-not (Test-Path $exe)) { throw 'new version missing' }
if ((Get-Content "$dir\my photo.txt") -ne 'mine' -or (Get-Content "$zip\my edit.txt") -ne 'mine') { throw 'a user file was lost' }
"${Case}: 0.9.0 -> $v, user files kept"

if ($Case -eq 'silent') {
  $p = Start-Process $exe '--selftest','test_media/sample_portrait.jpg','--report','selftest.json' -Wait -PassThru
  Get-Content selftest.json
  if ($p.ExitCode -ne 0) { throw 'the installed app failed its self-test' }
  Start-Process "$dir\unins000.exe" '/VERYSILENT','/SUPPRESSMSGBOXES' -Wait
  for ($i = 0; $i -lt 60 -and (Test-Path $app); $i++) { Start-Sleep 1 }
  if ((Test-Path $exe) -or (Test-Path $app)) { throw 'uninstall left the app behind' }
  if ((Get-Content "$dir\my photo.txt") -ne 'mine') { throw 'uninstall deleted a user file' }
  'uninstalled cleanly'
}
