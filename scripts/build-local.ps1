# Build and run this app on this PC (no GitHub build needed).
#   powershell -ExecutionPolicy Bypass -File scripts\build-local.ps1          # debug-ish fast build, then run
#   powershell -ExecutionPolicy Bypass -File scripts\build-local.ps1 -Release # optimised build, then run
# First run installs Git, Rust and the Visual Studio C++ build tools (a few GB, 10-20 minutes), then
# builds everything once. Later runs only rebuild what changed (usually a few minutes).
param([switch]$Release, [switch]$NoRun)
$ErrorActionPreference = 'Stop'
$Title = 'FilmCraft Pro'; $App = 'filmcraft'; $Pkg = 'filmcraft'; $Features = 'filmcraft/whisper,filmcraft/neural-voices,filmcraft/ai-masks'

function Have($c) { [bool](Get-Command $c -ErrorAction SilentlyContinue) }
function Refresh-Path { $env:Path = [Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User') + ";$env:USERPROFILE\.cargo\bin" }

if (-not (Have winget)) { throw 'winget is missing: update "App Installer" from the Microsoft Store, then run this again.' }
if (-not (Have git))   { winget install --id Git.Git -e --accept-package-agreements --accept-source-agreements; Refresh-Path }
if (-not (Have rustup)){ winget install --id Rustlang.Rustup -e --accept-package-agreements --accept-source-agreements; Refresh-Path }
$vs = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not ((Test-Path $vs) -and (& $vs -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath))) {
  winget install --id Microsoft.VisualStudio.2022.BuildTools -e --accept-package-agreements --accept-source-agreements `
    --override '--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'
}
Refresh-Path

# Run from inside a clone, or clone next to your Documents folder.
if (-not (Test-Path 'Cargo.toml')) {
  $dir = Join-Path $HOME "dev\$App-pro"
  if (-not (Test-Path $dir)) { git clone "https://github.com/holmwy123/$App-pro.git" $dir }
  Set-Location $dir
}
git pull --ff-only
if ($LASTEXITCODE -ne 0) { Write-Warning 'Could not update from GitHub (offline?). Building the code you already have.' }
# One explicit argument list: a one-item list assigned from an if/else collapses to a string in
# Windows PowerShell, and splatting a string passes it one character at a time.
$cargoArgs = @('build', '-p', $Pkg)
if ($Release) { $cargoArgs += '--release' }
if ($Features) { $cargoArgs += @('--features', $Features) }
cargo @cargoArgs
if ($LASTEXITCODE -ne 0) { throw 'The build failed. Copy the last lines above and send them to Claude.' }
$exe = Join-Path (Get-Location) ("target\" + $(if ($Release) { 'release' } else { 'debug' }) + "\$App.exe")
Write-Host "Built: $exe"
# A desktop shortcut to the build you just made, so you can start it without a terminal.
$lnk = Join-Path ([Environment]::GetFolderPath('Desktop')) "$Title.lnk"
$sc = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
$sc.TargetPath = $exe; $sc.WorkingDirectory = Split-Path $exe; $sc.Save()
Write-Host "Desktop shortcut: $lnk"
# Start-Process keeps the app running after this window closes.
if (-not $NoRun) { Start-Process $exe }
