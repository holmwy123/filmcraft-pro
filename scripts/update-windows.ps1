# Downloads the newest successful Windows build of filmcraft-pro from GitHub and unpacks it, replacing the
# previous copy. Needs the GitHub CLI (https://cli.github.com) signed in once with: gh auth login
# Run it from anywhere:  powershell -ExecutionPolicy Bypass -File update-windows.ps1
$ErrorActionPreference = 'Stop'
$repo = 'holmwy123/filmcraft-pro'
$dest = Join-Path $env:USERPROFILE 'Apps\filmcraft-pro'
$run = gh run list -R $repo -w 'Build Windows app' -s success -L 1 --json databaseId,headSha,createdAt | ConvertFrom-Json
if (-not $run) { throw 'No successful Windows build found. Start one from the Actions tab first.' }
$id = $run[0].databaseId
$stamp = Join-Path $dest '.build-id'
if ((Test-Path $stamp) -and ((Get-Content $stamp) -eq "$id")) { Write-Host 'Already up to date.'; exit 0 }
$tmp = Join-Path $env:TEMP "filmcraft-update-$id"
if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
gh run download $id -R $repo -D $tmp
if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Get-ChildItem $tmp -Recurse -File | ForEach-Object { Move-Item $_.FullName $dest -Force }
Set-Content $stamp "$id"
Remove-Item -Recurse -Force $tmp
Write-Host "Updated to build $id (commit $($run[0].headSha.Substring(0,9))) in $dest"
