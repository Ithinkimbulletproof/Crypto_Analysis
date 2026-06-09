$desktop = [Environment]::GetFolderPath('Desktop')
$today   = Get-Date -Format 'yyyyMMdd'
$envFile = Join-Path $PSScriptRoot '.env'
$prefix  = 'crypto_backup_'
$backupFile = Join-Path $desktop "${prefix}${today}.sql"
$tmpFile    = "$backupFile.tmp"

if ((Test-Path $backupFile) -and (Get-Item $backupFile).Length -gt 0) {
    exit 0
}

if (-not (Test-Path $envFile)) { exit 1 }

$vars = @{}
Get-Content -LiteralPath $envFile -Encoding UTF8 | ForEach-Object {
    if ($_ -match '^\s*([^#=\s][^=]*)=(.*)$') {
        $vars[$matches[1].Trim()] = $matches[2].Trim().Trim('"')
    }
}

$h  = if ($vars['DB_HOST']) { $vars['DB_HOST'] } else { 'localhost' }
$p  = if ($vars['DB_PORT']) { $vars['DB_PORT'] } else { '5432' }
$d  = $vars['DB_NAME']
$u  = $vars['DB_USER']
$pw = $vars['DB_PASSWORD']

if (-not $d -or -not $u -or -not $pw) { exit 2 }

$pgDump = $null
foreach ($v in @(18, 17, 16, 15, 14, 13, 12)) {
    $candidate = "C:\Program Files\PostgreSQL\$v\bin\pg_dump.exe"
    if (Test-Path $candidate) { $pgDump = $candidate; break }
}
if (-not $pgDump) {
    $cmd = Get-Command pg_dump -ErrorAction SilentlyContinue
    if ($cmd) { $pgDump = $cmd.Source }
}
if (-not $pgDump) { exit 1 }

if (Test-Path $tmpFile) { Remove-Item -LiteralPath $tmpFile -Force }

$pgpassFile = Join-Path $env:TEMP ("crypto_pgpass_{0}.txt" -f [guid]::NewGuid().ToString('N'))
$esc = $pw -replace '\\', '\\\\' -replace ':', '\:'
[IO.File]::WriteAllText($pgpassFile, "${h}:${p}:${d}:${u}:${esc}")

try {
    $env:PGPASSFILE = $pgpassFile
    $dumpArgs = @('-h', $h, '-p', $p, '-U', $u, '-d', $d, '-F', 'p', '-f', $tmpFile)
    $verOut = & $pgDump --version 2>&1 | Out-String
    if ($verOut -match 'PostgreSQL[^\d]*(\d+)') {
        if ([int]$matches[1] -ge 18) {
            $dumpArgs += '--statistics'
            $dumpArgs += '--sequence-data'
        }
    }
    & $pgDump @dumpArgs
    $code = $LASTEXITCODE
} finally {
    Remove-Item -LiteralPath $pgpassFile -Force -ErrorAction SilentlyContinue
    Remove-Item Env:PGPASSFILE -ErrorAction SilentlyContinue
}

if ($code -ne 0) {
    if (Test-Path $tmpFile) { Remove-Item -LiteralPath $tmpFile -Force }
    exit $code
}

Move-Item -LiteralPath $tmpFile -Destination $backupFile -Force
exit 0
