<#
Emaki - migration en un clic (Migrer_Emaki.bat)
================================================

Installe cette version d'Emaki (Emaki.exe et ses données, sans sources) dans une installation d'Emaki existante,
même ancienne : son .venv et ses modèles sont gardés.

Étapes :
  1. trouve le dossier Emaki (celui qui contient .venv\Scripts\python.exe), ou le demande ;
  2. vérifie la version de Python du venv (celle pour laquelle Emaki.exe a été construit) ;
  3. sauvegarde ce qui serait remplacé (sauvegarde_avant_migration_<date>\) ;
  4. copie Emaki.exe, templates\, profils\, listes, scripts ;
  5. met le venv à jour (pip install -r requirements.txt) et vérifie torch / CUDA ;
  6. propose de vérifier et télécharger les modèles manquants (telecharger_modeles.ps1, ne retélécharge rien) ;
  7. crée le raccourci « Emaki » sur le Bureau et propose de lancer Emaki.

Les anciens réglages et prompts (rangés autrefois dans le dossier du programme) sont repris par Emaki lui-même au
premier démarrage : une fenêtre propose de les copier dans emaki.data (répondre « Copier »).

Utilisation : double-clic sur Migrer_Emaki.bat, ou
  powershell -ExecutionPolicy Bypass -File .\migrer_emaki.ps1 [-Cible D:\emaki] [-Oui] [-SansPip] [-SansModeles]
    [-SansRaccourci] [-Proxy http://proxy:8080]
#>
param(
    [string]$Cible = "",
    [switch]$Oui,            # aucune question (défauts : oui sauf télécharger les modèles et lancer Emaki)
    [switch]$SansPip,
    [switch]$SansModeles,
    [switch]$SansRaccourci,
    [string]$Proxy = ""
)

$ErrorActionPreference = "Stop"
$Source = $PSScriptRoot
$Journal = Join-Path ([System.IO.Path]::GetTempPath()) "emaki_migration.log"
"Migration d'Emaki - $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Set-Content -Path $Journal -Encoding UTF8

function P([string[]]$Parts) {   # chemin composé (portable)
    $path = $Parts[0]
    foreach ($part in $Parts[1..($Parts.Count - 1)]) { $path = Join-Path $path $part }
    return $path
}
function Info([string]$Text, [string]$Color = "Gray") {
    Write-Host $Text -ForegroundColor $Color
    Add-Content -Path $Journal -Value $Text -Encoding UTF8
}
function Etape([string]$Text) { Info ""; Info "== $Text" "Cyan" }
function Stop-Migration([string]$Text) {
    Info ""
    Info "ARRÊT : $Text" "Red"
    Info "Rien n'a été cassé. Journal : $Journal" "Yellow"
    exit 1
}
function Ask([string]$Question, [bool]$Default) {
    if ($Oui) { return $Default }
    $hint = if ($Default) { "[O/n]" } else { "[o/N]" }
    $answer = Read-Host "$Question $hint"
    if ([string]::IsNullOrWhiteSpace($answer)) { return $Default }
    return $answer.Trim().ToLower().StartsWith("o") -or $answer.Trim().ToLower().StartsWith("y")
}
function Test-Emaki([string]$Dir) {
    return ($Dir -and (Test-Path -LiteralPath (P @($Dir, ".venv", "Scripts", "python.exe")) -PathType Leaf))
}
function Copy-Merge([string]$From, [string]$To) {   # copie récursive : remplace les fichiers, garde le reste
    if (Test-Path -LiteralPath $From -PathType Container) {
        if (-not (Test-Path -LiteralPath $To)) { New-Item -ItemType Directory -Path $To | Out-Null }
        foreach ($child in Get-ChildItem -LiteralPath $From -Force) {
            Copy-Merge $child.FullName (Join-Path $To $child.Name)
        }
    } else {
        Copy-Item -LiteralPath $From -Destination $To -Force
    }
}

Write-Host ""
Write-Host "  Emaki - migration vers cette version" -ForegroundColor White
Write-Host "  ====================================" -ForegroundColor White

# ------------------------------------------------------------------ 0. ce qui est livré
$Exe = Join-Path $Source "Emaki.exe"
$BuildFile = Join-Path $Source "construction.json"
if (-not (Test-Path -LiteralPath $Exe)) {
    Stop-Migration "Emaki.exe est introuvable à côté de ce script ($Source). Lancez Migrer_Emaki.bat depuis le dossier livré."
}
$Build = $null
if (Test-Path -LiteralPath $BuildFile) { $Build = Get-Content -LiteralPath $BuildFile -Raw -Encoding UTF8 | ConvertFrom-Json }
$Wanted = if ($Build) { "$($Build.python[0]).$($Build.python[1])" } else { "" }
Info "Version livrée : Emaki $(if ($Build) { $Build.version } else { '?' }) (Python $(if ($Wanted) { $Wanted } else { '?' }))"

# ------------------------------------------------------------------ 1. dossier Emaki existant
Etape "1/7 Recherche de l'installation d'Emaki"
if ($Cible) {
    if (-not (Test-Emaki $Cible)) { Stop-Migration "$Cible ne contient pas .venv\Scripts\python.exe." }
} else {
    $candidates = New-Object System.Collections.Generic.List[string]
    $dir = $Source
    for ($i = 0; $i -lt 4 -and $dir; $i++) { $candidates.Add($dir); $dir = Split-Path -Parent $dir }
    $homes = @()
    if ($env:USERPROFILE) { $homes = @($env:USERPROFILE, (Join-Path $env:USERPROFILE "Desktop"), (Join-Path $env:USERPROFILE "Documents")) }
    foreach ($base in $homes) {
        if ($base) { foreach ($name in @("emaki", "Emaki", "emaki_sources")) { $candidates.Add((Join-Path $base $name)) } }
    }
    foreach ($drive in Get-PSDrive -PSProvider FileSystem -ErrorAction SilentlyContinue) {
        try {
            foreach ($d in Get-ChildItem -LiteralPath $drive.Root -Directory -ErrorAction SilentlyContinue) {
                if ($d.Name -match "emaki") { $candidates.Add($d.FullName) }
                foreach ($sub in Get-ChildItem -LiteralPath $d.FullName -Directory -ErrorAction SilentlyContinue) {
                    if ($sub.Name -match "emaki") { $candidates.Add($sub.FullName) }
                }
            }
        } catch { }
    }
    $found = @($candidates | Where-Object { Test-Emaki $_ } | ForEach-Object { (Resolve-Path -LiteralPath $_).Path } |
               Select-Object -Unique)
    if ($found.Count -eq 1 -and (Ask "Installation trouvée : $($found[0]). L'utiliser ?" $true)) {
        $Cible = $found[0]
    } elseif ($found.Count -gt 1) {
        Info "Plusieurs installations trouvées :"
        for ($i = 0; $i -lt $found.Count; $i++) { Info "  $($i + 1). $($found[$i])" }
        $choice = if ($Oui) { "1" } else { Read-Host "Numéro de celle à mettre à jour (Entrée : 1)" }
        if ([string]::IsNullOrWhiteSpace($choice)) { $choice = "1" }
        $n = 0
        if (-not [int]::TryParse($choice, [ref]$n) -or $n -lt 1 -or $n -gt $found.Count) { Stop-Migration "Choix invalide." }
        $Cible = $found[$n - 1]
    }
    if (-not $Cible) {
        Info "Choisissez le dossier d'Emaki (celui qui contient le dossier .venv)."
        try {
            Add-Type -AssemblyName System.Windows.Forms
            $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
            $dialog.Description = "Dossier d'Emaki (celui qui contient .venv)"
            if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { $Cible = $dialog.SelectedPath }
        } catch {
            $Cible = Read-Host "Chemin du dossier d'Emaki"
        }
        if (-not $Cible) { Stop-Migration "Aucun dossier choisi." }
        if (-not (Test-Emaki $Cible)) { Stop-Migration "$Cible ne contient pas .venv\Scripts\python.exe : ce n'est pas un dossier d'Emaki installé." }
    }
}
$Cible = (Resolve-Path -LiteralPath $Cible).Path
$Source = (Resolve-Path -LiteralPath $Source).Path
$Python = P @($Cible, ".venv", "Scripts", "python.exe")
Info "Installation : $Cible" "Green"
if ($Source -eq $Cible) { Info "Les fichiers sont déjà dans ce dossier : copie sans objet, le reste continue." }

# ------------------------------------------------------------------ 2. Python du venv
Etape "2/7 Python du venv"
try { $Have = (& $Python -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null | Select-Object -First 1).Trim() }
catch { Stop-Migration "Le Python du venv ne démarre pas ($Python)." }
Info "Python du venv : $Have"
if ($Wanted -and $Have -ne $Wanted) {
    Stop-Migration ("Emaki.exe a été construit pour Python $Wanted, le venv est en Python $Have. Deux solutions : " +
        "reconstruire l'exe pour Python $Have (Construire_exe.bat avec un venv $Have), ou recréer le venv en $Wanted.")
}

# ------------------------------------------------------------------ 3. Emaki fermé + sauvegarde
Etape "3/7 Sauvegarde"
$Items = Get-ChildItem -LiteralPath $Source -Force | Where-Object { $_.Name -notin @(".venv", "models", "outputs") }
$TargetExe = Join-Path $Cible "Emaki.exe"
try {   # Emaki en cours (lancé par Emaki.exe, Emaki.bat ou gui.py) : ses modules seraient remplacés sous lui
    $running = @(Get-CimInstance Win32_Process -Filter "Name='pythonw.exe' OR Name='python.exe'" -ErrorAction Stop |
                 Where-Object { $_.CommandLine -and ($_.CommandLine -like "*$Cible*") -and
                                ($_.CommandLine -match "Emaki\.exe|gui\.py") })
} catch { $running = @() }
if ($running.Count) { Stop-Migration "Emaki est ouvert ($Cible) : fermez-le puis relancez la migration." }
if ($Source -ne $Cible -and (Test-Path -LiteralPath $TargetExe)) {
    try { $stream = [System.IO.File]::Open($TargetExe, "Open", "ReadWrite", "None"); $stream.Close() }
    catch { Stop-Migration "Emaki.exe est ouvert dans $Cible : fermez Emaki puis relancez la migration." }
}
$Backup = Join-Path $Cible ("sauvegarde_avant_migration_" + (Get-Date -Format "yyyyMMdd-HHmmss"))
$saved = 0
if ($Source -ne $Cible) {
    foreach ($item in $Items) {
        $existing = Join-Path $Cible $item.Name
        if (Test-Path -LiteralPath $existing) {
            if (-not (Test-Path -LiteralPath $Backup)) { New-Item -ItemType Directory -Path $Backup | Out-Null }
            Copy-Item -LiteralPath $existing -Destination (Join-Path $Backup $item.Name) -Recurse -Force
            $saved++
        }
    }
}
if ($saved) { Info "$saved élément(s) sauvegardé(s) dans $Backup" } else { Info "Rien à sauvegarder (aucun fichier remplacé)." }

# ------------------------------------------------------------------ 4. copie
Etape "4/7 Copie de la nouvelle version"
if ($Source -ne $Cible) {
    foreach ($item in $Items) { Copy-Merge $item.FullName (Join-Path $Cible $item.Name); Info "  + $($item.Name)" }
}
Info "Emaki.exe installé : $TargetExe" "Green"

# ------------------------------------------------------------------ 5. venv
Etape "5/7 Mise à jour du venv (pip)"
$Requirements = Join-Path $Cible "requirements.txt"
if ($SansPip) {
    Info "Ignoré (-SansPip)."
} elseif (Test-Path -LiteralPath $Requirements) {
    $pipArgs = @("-m", "pip", "install", "-r", $Requirements)
    if ($Proxy) { $pipArgs += @("--proxy", $Proxy) }
    Info "python $($pipArgs -join ' ')"
    & $Python @pipArgs
    if ($LASTEXITCODE -ne 0) {
        Info "pip a signalé une erreur (code $LASTEXITCODE) : Emaki peut manquer d'un paquet. Relancer la migration plus tard, ou avec -Proxy si le réseau passe par un proxy." "Yellow"
    } else { Info "Venv à jour." "Green" }
} else { Info "requirements.txt introuvable : venv laissé tel quel." "Yellow" }
$check = & $Python -c "import importlib.util as u; m=[n for n in ('torch','diffusers','transformers','PIL','numpy') if u.find_spec(n) is None]; print('MANQUE ' + ' '.join(m) if m else 'OK'); import torch; print('CUDA ' + ('oui' if torch.cuda.is_available() else 'non') + ' ' + torch.__version__)" 2>&1
foreach ($line in $check) { Info "  $line" }
if (($check -join " ") -match "MANQUE|Error") { Info "Paquets manquants : relancer pip (étape 5) avant d'utiliser Emaki." "Yellow" }
elseif (($check -join " ") -match "CUDA non") { Info "torch ne voit pas de GPU NVIDIA : la génération sera impossible ou très lente." "Yellow" }

# ------------------------------------------------------------------ 6. modèles
Etape "6/7 Modèles"
$Downloader = Join-Path $Cible "telecharger_modeles.ps1"
if ($SansModeles -or -not (Test-Path -LiteralPath $Downloader)) {
    Info "Ignoré. Plus tard : powershell -ExecutionPolicy Bypass -File `"$Downloader`""
} elseif (Ask "Vérifier et télécharger les modèles manquants maintenant ? (rien n'est retéléchargé ; peut prendre longtemps)" $false) {
    $dlArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $Downloader, "-EmakiDir", $Cible)
    if ($Proxy) { $dlArgs += @("-Proxy", $Proxy) }
    & powershell @dlArgs
} else {
    Info "Plus tard : double-cliquer telecharger_modeles.ps1 (clic droit > Exécuter avec PowerShell) dans $Cible."
}

# ------------------------------------------------------------------ 7. raccourci
Etape "7/7 Raccourci"
if (-not $SansRaccourci) {
    try {
        $desktop = [Environment]::GetFolderPath("Desktop")
        $shell = New-Object -ComObject WScript.Shell
        $link = $shell.CreateShortcut((Join-Path $desktop "Emaki.lnk"))
        $link.TargetPath = $TargetExe
        $link.WorkingDirectory = $Cible
        $link.IconLocation = "$TargetExe,0"
        $link.Description = "Emaki - génération locale texte, image, vidéo"
        $link.Save()
        Info "Raccourci « Emaki » créé sur le Bureau." "Green"
    } catch { Info "Raccourci non créé ($($_.Exception.Message))." "Yellow" }
}

Copy-Item -LiteralPath $Journal -Destination (Join-Path $Cible "migration.log") -Force -ErrorAction SilentlyContinue
Info ""
Info "Migration terminée. Au premier démarrage, si Emaki propose de reprendre les anciennes données, répondre « Copier »." "Green"
Info "Journal : $(Join-Path $Cible 'migration.log')"
if (Ask "Lancer Emaki maintenant ?" $false) { Start-Process -FilePath $TargetExe -WorkingDirectory $Cible }
exit 0
