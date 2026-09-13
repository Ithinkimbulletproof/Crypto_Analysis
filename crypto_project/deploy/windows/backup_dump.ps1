$ErrorActionPreference = 'Stop'

# Скрипт лежит в crypto_project/deploy/windows/ — корень Django-проекта и корень
# репозитория вычисляются от него, чтобы не зависеть от места установки.
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$RepoRoot    = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path

$today   = Get-Date -Format 'yyyyMMdd'
$stamp   = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
$envFile = Join-Path $ProjectRoot '.env'

if (-not (Test-Path $envFile)) { exit 1 }

$vars = @{}
Get-Content -LiteralPath $envFile -Encoding UTF8 | ForEach-Object {
    if ($_ -match '^\s*([^#=\s][^=]*)=(.*)$') {
        $vars[$matches[1].Trim()] = $matches[2].Trim().Trim('"')
    }
}

function Get-Var([string]$name, [string]$default) {
    if ($vars.ContainsKey($name) -and $vars[$name]) { return $vars[$name] }
    return $default
}

$desktop     = [Environment]::GetFolderPath('Desktop')
$backupDir   = Get-Var 'BACKUP_DIR'            (Join-Path $desktop 'crypto_backups')
$secondary   = Get-Var 'BACKUP_SECONDARY_DIR'  ''
$includeExp  = (Get-Var 'BACKUP_INCLUDE_DATA_EXPORTS' '0') -eq '1'

# Регэксп бэкап-файлов для ротации. Группа 2 = дата (yyyyMMdd). Ловит и старое
# именование crypto_backup_*, чтобы чистить ручные дампы. Прочие файлы в папке
# (.env, SSH.txt, планы, png) НЕ трогает.
$backupPattern = '^crypto_(db|backup|artifacts|hyperparams|data_exports)_(\d{8})\.(sql|dump|zip)$'

if (-not (Test-Path $backupDir)) { New-Item -ItemType Directory -Path $backupDir -Force | Out-Null }
$logFile = Join-Path $backupDir 'backup.log'

function Log([string]$msg) {
    Add-Content -LiteralPath $logFile -Value "$stamp  $msg" -Encoding UTF8
}

$dbFile  = Join-Path $backupDir "crypto_db_${today}.sql"
$hpFile  = Join-Path $backupDir "crypto_hyperparams_${today}.zip"
$artFile = Join-Path $backupDir "crypto_artifacts_${today}.zip"
$expFile = Join-Path $backupDir "crypto_data_exports_${today}.zip"

$dbDone  = (Test-Path $dbFile)  -and (Get-Item $dbFile).Length  -gt 0
$dbFailed = $false

# ---------------------------------------------------------------------------
# 1. DB dump (plain SQL -F p; restore через psql < файл.sql). Без сжатия —
#    места достаточно (владелец сознательно выбрал .sql, не .dump).
# ---------------------------------------------------------------------------
if (-not $dbDone) {
    $h  = Get-Var 'DB_HOST' 'localhost'
    $p  = Get-Var 'DB_PORT' '5432'
    $d  = $vars['DB_NAME']
    $u  = $vars['DB_USER']
    $pw = $vars['DB_PASSWORD']

    $pgDump = $null
    foreach ($v in @(18, 17, 16, 15, 14, 13, 12)) {
        $candidate = "C:\Program Files\PostgreSQL\$v\bin\pg_dump.exe"
        if (Test-Path $candidate) { $pgDump = $candidate; break }
    }
    if (-not $pgDump) {
        $cmd = Get-Command pg_dump -ErrorAction SilentlyContinue
        if ($cmd) { $pgDump = $cmd.Source }
    }

    if (-not $d -or -not $u -or -not $pw) {
        Log 'ERROR: DB_NAME/USER/PASSWORD missing - skipping db dump'
        $dbFailed = $true
    } elseif (-not $pgDump) {
        Log 'ERROR: pg_dump not found - skipping db dump'
        $dbFailed = $true
    } else {
        # Падение DB-дампа НЕ должно рвать бэкап невосстановимых hyperparams/
        # artifacts (Optuna-студии, models, .env) — логируем причину (stderr
        # pg_dump), ретраим 1 раз с паузой (postgres/Яндекс могут быть не готовы
        # сразу после старта ПК), при финальном провале ставим $dbFailed и идём
        # дальше; не-ноль вернём в конце скрипта.
        $tmpFile = "$dbFile.tmp"
        $pgpassFile = Join-Path $env:TEMP ("crypto_pgpass_{0}.txt" -f [guid]::NewGuid().ToString('N'))
        $esc = $pw -replace '\\', '\\\\' -replace ':', '\:'
        [IO.File]::WriteAllText($pgpassFile, "${h}:${p}:${d}:${u}:${esc}")

        $code = 1
        try {
            $env:PGPASSFILE = $pgpassFile
            $dumpArgs = @('-h', $h, '-p', $p, '-U', $u, '-d', $d, '-F', 'p', '-f', $tmpFile)
            $verOut = & $pgDump --version 2>&1 | Out-String
            if ($verOut -match 'PostgreSQL[^\d]*(\d+)') {
                if ([int]$matches[1] -ge 18) { $dumpArgs += '--statistics'; $dumpArgs += '--sequence-data' }
            }
            for ($attempt = 1; $attempt -le 2; $attempt++) {
                if (Test-Path $tmpFile) { Remove-Item -LiteralPath $tmpFile -Force -ErrorAction SilentlyContinue }
                try {
                    $dumpLog = & $pgDump @dumpArgs 2>&1 | Out-String
                    $code = $LASTEXITCODE
                } catch {
                    $dumpLog = $_.Exception.Message
                    $code = 1
                }
                if ($code -eq 0) { break }
                $reason = ($dumpLog -replace '\s+', ' ').Trim()
                if ($reason.Length -gt 400) { $reason = $reason.Substring(0, 400) }
                Log "WARN: pg_dump attempt $attempt/2 exit ${code}: $reason"
                if ($attempt -lt 2) { Start-Sleep -Seconds 30 }
            }
        } finally {
            Remove-Item -LiteralPath $pgpassFile -Force -ErrorAction SilentlyContinue
            Remove-Item Env:PGPASSFILE -ErrorAction SilentlyContinue
        }

        if ($code -ne 0) {
            if (Test-Path $tmpFile) { Remove-Item -LiteralPath $tmpFile -Force -ErrorAction SilentlyContinue }
            Log "ERROR: pg_dump failed after retries (exit $code) - continuing to hyperparams/artifacts"
            $dbFailed = $true
        } else {
            try {
                Move-Item -LiteralPath $tmpFile -Destination $dbFile -Force
                $mb = [math]::Round((Get-Item $dbFile).Length / 1MB, 1)
                Log "OK: db dump $mb MB -> $dbFile"
            } catch {
                Log "ERROR: db dump written but move failed: $($_.Exception.Message)"
                $dbFailed = $true
            }
        }
    }
}

# ---------------------------------------------------------------------------
# 2. Hyperparams (crown jewel: Optuna studies + freeze snapshot + best_params) —
#    КОНСИСТЕНТНЫЙ online-бэкап SQLite через sqlite API (безопасно при активном
#    bulk-tune; сырое зазиповка живой .db даёт битую копию) + JSON.
#    Обновляется КАЖДЫЙ запуск (не под идемпотентностью — студия растёт с триалами).
# ---------------------------------------------------------------------------
$hpSrc = Join-Path $ProjectRoot 'hyperparams'
if (Test-Path $hpSrc) {
    $venvPy = Join-Path $RepoRoot '.venv\Scripts\python.exe'
    $helper = Join-Path $ProjectRoot 'toolsackup_hyperparams.py'
    $stage  = Join-Path $env:TEMP ('crypto_hp_' + [guid]::NewGuid().ToString('N'))
    $ok = $false
    if ((Test-Path $venvPy) -and (Test-Path $helper)) {
        & $venvPy $helper $stage
        if ($LASTEXITCODE -eq 0) { $ok = $true }
    }
    if (-not $ok) {
        Log 'WARN: hyperparams online-backup unavailable (venv python?), raw copy'
        New-Item -ItemType Directory -Path $stage -Force | Out-Null
        Copy-Item -Path (Join-Path $hpSrc '*') -Destination $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
    if (Test-Path $stage) {
        $tmpZip = [IO.Path]::ChangeExtension($hpFile, '.partial.zip')
        if (Test-Path $tmpZip) { Remove-Item -LiteralPath $tmpZip -Force }
        try {
            Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $tmpZip -CompressionLevel Optimal -Force
            Move-Item -LiteralPath $tmpZip -Destination $hpFile -Force
            $mb = [math]::Round((Get-Item $hpFile).Length / 1MB, 2)
            Log "OK: hyperparams $mb MB -> $hpFile"
        } catch {
            if (Test-Path $tmpZip) { Remove-Item -LiteralPath $tmpZip -Force }
            Log "WARN: hyperparams zip failed"
        }
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# ---------------------------------------------------------------------------
# 3. Artifacts: models/ + .env — тоже КАЖДЫЙ запуск (мелкие, невосстановимы:
#    модели дорого переобучать, .env = секреты/ключи). hyperparams — отдельно выше.
#    ВНИМАНИЕ: .env с секретами уедет в облако с этим zip.
# ---------------------------------------------------------------------------
$artPaths = @()
foreach ($item in @('models', '.env')) {
    $full = Join-Path $ProjectRoot $item
    if (Test-Path $full) { $artPaths += $full }
}
if ($artPaths.Count -gt 0) {
    $tmpZip = [IO.Path]::ChangeExtension($artFile, '.partial.zip')
    if (Test-Path $tmpZip) { Remove-Item -LiteralPath $tmpZip -Force }
    try {
        Compress-Archive -Path $artPaths -DestinationPath $tmpZip -CompressionLevel Optimal -Force
        Move-Item -LiteralPath $tmpZip -Destination $artFile -Force
        $mb = [math]::Round((Get-Item $artFile).Length / 1MB, 2)
        Log "OK: artifacts $mb MB ($($artPaths.Count) items) -> $artFile"
    } catch {
        if (Test-Path $tmpZip) { Remove-Item -LiteralPath $tmpZip -Force }
        Log "WARN: artifacts zip failed: $($_.Exception.Message)"
    }
}

# ---------------------------------------------------------------------------
# 4. data_exports/ — ОПЦИОНАЛЬНО (по умолчанию off): 12+ GB, регенерируется
#    из БД через prepare_data. Включить: BACKUP_INCLUDE_DATA_EXPORTS=1 в .env.
# ---------------------------------------------------------------------------
if ($includeExp) {
    $expDone = (Test-Path $expFile) -and (Get-Item $expFile).Length -gt 0
    $expSrc  = Join-Path $ProjectRoot 'data_exports'
    if (-not $expDone -and (Test-Path $expSrc)) {
        $tmpZip = [IO.Path]::ChangeExtension($expFile, '.partial.zip')
        if (Test-Path $tmpZip) { Remove-Item -LiteralPath $tmpZip -Force }
        try {
            Compress-Archive -Path $expSrc -DestinationPath $tmpZip -CompressionLevel Optimal -Force
            Move-Item -LiteralPath $tmpZip -Destination $expFile -Force
            $mb = [math]::Round((Get-Item $expFile).Length / 1MB, 1)
            Log "OK: data_exports $mb MB -> $expFile"
        } catch {
            if (Test-Path $tmpZip) { Remove-Item -LiteralPath $tmpZip -Force }
            Log "WARN: data_exports zip failed: $($_.Exception.Message)"
        }
    }
}

# ---------------------------------------------------------------------------
# 5. Ротация: держим ТОЛЬКО актуальный (сегодняшний) бэкап — удаляем все дампы
#    с другой датой. 0 копий не бывает: сегодняшний создан выше по скрипту (или
#    уже был). NB: истории нет — это осознанный выбор владельца («1 актуальный»).
# ---------------------------------------------------------------------------
Get-ChildItem -LiteralPath $backupDir -File |
    Where-Object { $_.Name -match $backupPattern -and $matches[2] -ne $today } |
    ForEach-Object {
        Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue
        Log "PRUNE: $($_.Name)"
    }

# ---------------------------------------------------------------------------
# 6. Off-site копия. Задать BACKUP_SECONDARY_DIR в .env — напр. папку
#    Яндекс.Диска (синхронизируется в облако автоматически). Либо сразу
#    указать BACKUP_DIR = папка Я.Диска, тогда primary уже off-site.
#    NB: .env содержит секреты — попадёт в облако вместе с артефактами.
# ---------------------------------------------------------------------------
if ($secondary) {
    if (-not (Test-Path $secondary)) {
        try { New-Item -ItemType Directory -Path $secondary -Force | Out-Null } catch {}
    }
    if (Test-Path $secondary) {
        foreach ($f in @($dbFile, $hpFile, $artFile, $expFile)) {
            if (Test-Path $f) {
                try {
                    Copy-Item -LiteralPath $f -Destination $secondary -Force
                } catch {
                    Log "WARN: secondary copy failed for $(Split-Path $f -Leaf): $($_.Exception.Message)"
                }
            }
        }
        Get-ChildItem -LiteralPath $secondary -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match $backupPattern -and $matches[2] -ne $today } |
            ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue }
        Log "OK: secondary sync -> $secondary"
    } else {
        Log "WARN: BACKUP_SECONDARY_DIR set but unreachable: $secondary"
    }
} else {
    Log 'INFO: no BACKUP_SECONDARY_DIR (single target = BACKUP_DIR; off-site if BACKUP_DIR is a cloud-synced folder like Yandex.Disk)'
}

if ($dbFailed) {
    Log 'WARN: backup finished but DB dump FAILED (hyperparams/artifacts done; cause above)'
    exit 1
}
exit 0
