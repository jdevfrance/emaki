<#
Emaki - téléchargement des modèles
==================================

Télécharge et range les modèles d'Emaki là où il les cherche tout seul :

  models\unet, models\text_encoders, models\vae      Chroma (onglets 2 et 4)
  models\chroma-base, models\wan21-i2v-base           configs et tokenizers (sans poids)
  models\<checkpoint AIO>.safetensors                 Wan 2.2 Rapid AIO (onglet 5, image -> vidéo)
  face_swap\..., %USERPROFILE%\.insightface\...       face swap (onglet 3)
  models\segmentation                                 détourage et zones de la personne (onglet 4)

Mêmes sources que les boutons « Télécharger » d'Emaki (downloads.py). Un fichier déjà présent n'est pas
retéléchargé ; un téléchargement interrompu reprend où il s'était arrêté (relancer simplement le script).

Utilisation (depuis le dossier d'Emaki) :
  powershell -ExecutionPolicy Bypass -File .\telecharger_modeles.ps1
  powershell -ExecutionPolicy Bypass -File .\telecharger_modeles.ps1 -S2V -SDXL
  powershell -ExecutionPolicy Bypass -File .\telecharger_modeles.ps1 -Liste

Options :
  -EmakiDir <dossier>   dossier d'Emaki (défaut : celui du script)
  -ModelsDir <dossier>  dossier des gros modèles (défaut : <Emaki>\models). Ailleurs (ex. D:\ai_models), il faudra
                        indiquer une fois le premier fichier dans l'onglet 2 et le checkpoint dans l'onglet 5.
  -Video i2v|mega|aucun checkpoint Wan 2.2 Rapid AIO : I2V v10 (défaut, fidèle au visage), MEGA v12, ou aucun
  -S2V                  ajoute l'onglet 6 Son -> Vidéo (transformer S2V, wav2vec2, LoRA lightx2v)
  -SDXL                 ajoute les configs SDXL (le checkpoint SDXL reste à choisir vous-même)
  -SansFaceSwap         n'installe pas le face swap
  -SansExtras           n'installe pas le détourage ni l'analyse des vêtements
  -Ollama               télécharge aussi le modèle de vision gemma4:e4b (Ollama doit être installé)
  -Proxy <url>          proxy HTTP(S), ex. http://proxy.entreprise:8080
  -Liste                affiche ce qui serait téléchargé et la place nécessaire, sans rien télécharger
  -Force                continue même si la place libre semble insuffisante
#>

[CmdletBinding()]
param(
    [string]$EmakiDir = $PSScriptRoot,
    [string]$ModelsDir = "",
    [ValidateSet("i2v", "mega", "aucun")]
    [string]$Video = "i2v",
    [switch]$S2V,
    [switch]$SDXL,
    [switch]$SansFaceSwap,
    [switch]$SansExtras,
    [switch]$Ollama,
    [string]$Proxy = "",
    [switch]$Liste,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

if (-not $EmakiDir) { $EmakiDir = (Get-Location).Path }
$EmakiDir = (Resolve-Path $EmakiDir).Path
if (-not (Test-Path (Join-Path $EmakiDir "gui_app.py"))) {
    Write-Host "Dossier d'Emaki introuvable : $EmakiDir (gui_app.py absent). Utilisez -EmakiDir." -ForegroundColor Red
    exit 1
}
$ConfigsDir = Join-Path $EmakiDir "models"
$CustomModels = [bool]$ModelsDir
if (-not $ModelsDir) { $ModelsDir = $ConfigsDir }
if (-not [System.IO.Path]::IsPathRooted($ModelsDir)) { $ModelsDir = Join-Path (Get-Location).Path $ModelsDir }
$ModelsDir = [System.IO.Path]::GetFullPath($ModelsDir)

$Curl = Join-Path $env:SystemRoot "System32\curl.exe"
if (-not (Test-Path $Curl)) {
    Write-Host "curl.exe introuvable (fourni avec Windows 10 1803 et plus récent)." -ForegroundColor Red
    exit 1
}

function HF([string]$repo, [string]$path) { "https://huggingface.co/$repo/resolve/main/$path" }

# ---------------------------------------------------------------------------------------------------------------
# Catalogue : groupe, libellé, adresse, destination, taille attendue (octets, 0 = inconnue), archive zip ou non
# ---------------------------------------------------------------------------------------------------------------
$Items = New-Object System.Collections.ArrayList
# Size : taille exacte attendue (vérifiée à la fin) ; Estimate : taille approximative quand elle n'est pas connue
# d'avance (calcul de la place) ; Quiet : petit fichier de config, sans barre de progression.
function Add-Dl([string]$group, [string]$label, [string]$url, [string]$dest, [long]$size = 0, [switch]$Zip,
                [long]$Estimate = 0, [switch]$Quiet) {
    if ($Estimate -le 0) { $Estimate = $(if ($size -gt 0) { $size } else { 64KB }) }
    [void]$Items.Add([pscustomobject]@{ Group = $group; Label = $label; Url = $url; Dest = $dest; Size = $size;
            Zip = [bool]$Zip; Estimate = $Estimate; Quiet = [bool]$Quiet })
}
function Add-Bundle([string]$group, [string]$label, [string]$repo, [string[]]$paths, [string]$folder) {
    foreach ($p in $paths) {
        $dest = Join-Path $folder ($p -replace "/", "\")
        if ($p -eq "image_encoder/model.safetensors") {   # CLIP vision : le seul gros fichier des configs Wan
            Add-Dl $group "$label : $p" (HF $repo $p) $dest -Estimate 1265MB
        }
        else {
            Add-Dl $group "$label : $p" (HF $repo $p) $dest -Quiet
        }
    }
}

# Chroma (onglets 2 et 4)
Add-Dl "Chroma" "Chroma1-HD Q8_0 (GGUF)" (HF "silveroxides/Chroma1-HD-GGUF" "Chroma1-HD-Q8_0.gguf") `
    (Join-Path $ModelsDir "unet\Chroma1-HD-Q8_0.gguf") 9735409824
Add-Dl "Chroma" "Encodeur T5-XXL fp8" (HF "comfyanonymous/flux_text_encoders" "t5xxl_fp8_e4m3fn_scaled.safetensors") `
    (Join-Path $ModelsDir "text_encoders\t5xxl_fp8_e4m3fn_scaled.safetensors") 5157348688
Add-Dl "Chroma" "VAE Flux (ae)" (HF "Comfy-Org/Lumina_Image_2.0_Repackaged" "split_files/vae/ae.safetensors") `
    (Join-Path $ModelsDir "vae\ae.safetensors") 335304388
Add-Bundle "Chroma" "Configs Chroma" "lodestones/Chroma1-HD" @(
    "model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json", "tokenizer/added_tokens.json",
    "tokenizer/special_tokens_map.json", "tokenizer/spiece.model", "tokenizer/tokenizer_config.json",
    "transformer/config.json", "vae/config.json") (Join-Path $ConfigsDir "chroma-base")

# Wan 2.2 Rapid AIO (onglet 5)
$WanRepo = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
$WanBase = @("model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
    "tokenizer/special_tokens_map.json", "tokenizer/spiece.model", "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json", "transformer/config.json", "vae/config.json")
$WanClip = @("image_encoder/config.json", "image_encoder/model.safetensors", "image_processor/preprocessor_config.json")
$WanBaseDir = Join-Path $ConfigsDir "wan21-i2v-base"
# Sans dossier de modèles personnalisé, le checkpoint va directement dans models\ : Emaki le trouve tout seul.
$AioDir = $(if ($CustomModels) { Join-Path $ModelsDir "checkpoints" } else { $ConfigsDir })
$AioRepo = "Phr00t/WAN2.2-14B-Rapid-AllInOne"
if ($Video -eq "i2v") {
    Add-Dl "Vidéo" "Wan 2.2 Rapid AIO I2V v10" (HF $AioRepo "v10/wan2.2-i2v-rapid-aio-v10.safetensors") `
        (Join-Path $AioDir "wan2.2-i2v-rapid-aio-v10.safetensors") 23387046451
    Add-Bundle "Vidéo" "Configs Wan 2.1 + CLIP vision" $WanRepo ($WanBase + $WanClip) $WanBaseDir
}
elseif ($Video -eq "mega") {
    Add-Dl "Vidéo" "Wan 2.2 Rapid AIO MEGA v12" (HF $AioRepo "Mega-v12/wan2.2-rapid-mega-aio-v12.safetensors") `
        (Join-Path $AioDir "wan2.2-rapid-mega-aio-v12.safetensors") 23284017800
    Add-Bundle "Vidéo" "Configs Wan 2.1" $WanRepo $WanBase $WanBaseDir
}

# Son -> Vidéo (onglet 6, facultatif)
if ($S2V) {
    $Wan22 = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
    $Wan21 = "Comfy-Org/Wan_2.1_ComfyUI_repackaged"
    Add-Dl "Son -> Vidéo" "Transformer Wan 2.2 S2V 14B fp8" (HF $Wan22 "split_files/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors") `
        (Join-Path $ModelsDir "diffusion_models\wan2.2_s2v_14B_fp8_scaled.safetensors") 16394832474
    Add-Dl "Son -> Vidéo" "Encodeur audio wav2vec2" (HF $Wan22 "split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors") `
        (Join-Path $ModelsDir "audio_encoders\wav2vec2_large_english_fp16.safetensors") 630997322
    Add-Dl "Son -> Vidéo" "LoRA lightx2v 4 steps" (HF $Wan22 "split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors") `
        (Join-Path $ModelsDir "loras\wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors") 1226977424
    if ($Video -eq "aucun") {
        # Sans checkpoint AIO, l'encodeur de texte et le VAE de Wan sont nécessaires à part.
        Add-Dl "Son -> Vidéo" "Encodeur UMT5-XXL fp8" (HF $Wan21 "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors") `
            (Join-Path $ModelsDir "text_encoders\umt5_xxl_fp8_e4m3fn_scaled.safetensors") 6735906897
        Add-Dl "Son -> Vidéo" "VAE Wan 2.1" (HF $Wan21 "split_files/vae/wan_2.1_vae.safetensors") `
            (Join-Path $ModelsDir "vae\wan_2.1_vae.safetensors") 253815318
        Add-Bundle "Son -> Vidéo" "Configs Wan 2.1" $WanRepo $WanBase $WanBaseDir
    }
}

# Configs SDXL (onglet 4, facultatif)
if ($SDXL) {
    $tok = @("merges.txt", "special_tokens_map.json", "tokenizer_config.json", "vocab.json")
    $paths = @("model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
        "text_encoder_2/config.json", "unet/config.json", "vae/config.json")
    $paths += $tok | ForEach-Object { "tokenizer/$_" }
    $paths += $tok | ForEach-Object { "tokenizer_2/$_" }
    Add-Bundle "SDXL" "Configs SDXL" "stabilityai/stable-diffusion-xl-base-1.0" $paths (Join-Path $ConfigsDir "sdxl-base")
}

# Face swap (onglet 3)
if (-not $SansFaceSwap) {
    Add-Dl "Face swap" "InsightFace buffalo_l (détection + empreinte)" `
        "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip" `
        (Join-Path $env:USERPROFILE ".insightface\models\buffalo_l") 288000000 -Zip
    Add-Dl "Face swap" "inswapper_128" (HF "ezioruan/inswapper_128.onnx" "inswapper_128.onnx") `
        (Join-Path $EmakiDir "face_swap\inswapper_128.onnx") 554253681
    Add-Dl "Face swap" "GFPGAN v1.4 (restauration)" "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth" `
        (Join-Path $EmakiDir "face_swap\experiments\pretrained_models\GFPGANv1.4.pth") 348632874
}

# Détourage et zones de la personne (onglet 4, facultatif)
if (-not $SansExtras) {
    Add-Dl "Extras" "Détourage BiRefNet" "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx" `
        (Join-Path $ModelsDir "segmentation\BiRefNet-general-epoch_244.onnx") 0 -Estimate 1000MB
    Add-Dl "Extras" "Zones de la personne (SegFormer vêtements)" (HF "mattmdjaga/segformer_b2_clothes" "onnx/model.onnx") `
        (Join-Path $ModelsDir "segmentation\segformer_b2_clothes.onnx") 110039290
}

# ---------------------------------------------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------------------------------------------
function Format-Size([double]$n) {
    if ($n -ge 1GB) { return "{0:N1} Go" -f ($n / 1GB) }
    if ($n -ge 1MB) { return "{0:N0} Mo" -f ($n / 1MB) }
    return "{0:N0} Ko" -f ($n / 1KB)
}

function Test-Done($item) {
    if ($item.Zip) {
        return (Test-Path $item.Dest) -and @(Get-ChildItem $item.Dest -Filter *.onnx -ErrorAction SilentlyContinue).Count -gt 0
    }
    if (-not (Test-Path $item.Dest -PathType Leaf)) { return $false }
    $len = (Get-Item $item.Dest).Length
    if ($item.Size -gt 0) { return $len -eq $item.Size }
    return $len -gt 0
}

function Get-Remaining($item) {
    $part = "$($item.Dest).part"
    $size = [long]$item.Estimate
    if (Test-Path $part) { $size -= [math]::Min((Get-Item $part).Length, $size) }
    return [long]$size
}

function Get-DriveRoot([string]$path) {
    return [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($path))
}

function Invoke-Download([string]$url, [string]$dest, [long]$size, [bool]$quiet = $false) {
    $dir = Split-Path $dest -Parent
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $part = "$dest.part"
    if ((Test-Path $dest -PathType Leaf) -and -not (Test-Path $part)) {
        # fichier incomplet d'une ancienne tentative : on le reprend
        Move-Item $dest $part -Force
    }
    $complete = (Test-Path $part) -and $size -gt 0 -and (Get-Item $part).Length -eq $size
    if (-not $complete) {   # (déjà complet : script interrompu juste avant de renommer)
        $curlArgs = @("-L", "--fail", "--retry", "5", "--retry-delay", "5", "--retry-all-errors", "-C", "-",
            "-A", "Emaki/1.0 (+https://github.com/jdevfrance/emaki)", "-o", $part, $url)
        if ($quiet) { $curlArgs = @("-s", "-S") + $curlArgs } else { $curlArgs = @("--progress-bar") + $curlArgs }
        if ($Proxy) { $curlArgs = @("--proxy", $Proxy) + $curlArgs }
        & $Curl @curlArgs
        if ($LASTEXITCODE -ne 0) { throw "curl a échoué (code $LASTEXITCODE)" }
    }
    $len = (Get-Item $part).Length
    if ($size -gt 0 -and $len -ne $size) {
        throw "taille inattendue : $(Format-Size $len) au lieu de $(Format-Size $size) (relancez le script pour reprendre)"
    }
    Move-Item $part $dest -Force
}

function Install-Zip($item) {
    $tmp = Join-Path $env:TEMP ("emaki_" + [IO.Path]::GetFileName($item.Url))
    if (-not (Test-Path $tmp)) { Invoke-Download $item.Url $tmp 0 $false }
    $unpack = Join-Path $env:TEMP "emaki_unzip"
    if (Test-Path $unpack) { Remove-Item $unpack -Recurse -Force }
    Expand-Archive -Path $tmp -DestinationPath $unpack -Force
    $content = @(Get-ChildItem $unpack)
    $source = $(if ($content.Count -eq 1 -and $content[0].PSIsContainer) { $content[0].FullName } else { $unpack })
    New-Item -ItemType Directory -Force -Path $item.Dest | Out-Null
    Get-ChildItem $source | Move-Item -Destination $item.Dest -Force
    Remove-Item $unpack -Recurse -Force
    Remove-Item $tmp -Force
}

# ---------------------------------------------------------------------------------------------------------------
# Bilan et place disponible
# ---------------------------------------------------------------------------------------------------------------
$Todo = @($Items | Where-Object { -not (Test-Done $_) })
$Present = $Items.Count - $Todo.Count

Write-Host ""
Write-Host "Emaki : $EmakiDir" -ForegroundColor Cyan
Write-Host "Modèles : $ModelsDir" -ForegroundColor Cyan
Write-Host ""
foreach ($group in ($Items | Select-Object -ExpandProperty Group -Unique)) {
    $g = @($Items | Where-Object { $_.Group -eq $group })
    $missing = @($g | Where-Object { -not (Test-Done $_) })
    $bytes = ($missing | ForEach-Object { Get-Remaining $_ } | Measure-Object -Sum).Sum
    if ($missing.Count -eq 0) {
        Write-Host ("  {0,-14} déjà installé" -f $group) -ForegroundColor Green
    }
    else {
        Write-Host ("  {0,-14} {1} fichier(s) à télécharger, ~{2}" -f $group, $missing.Count, (Format-Size $bytes))
    }
}

$Drives = @{}
foreach ($item in $Todo) {
    $root = Get-DriveRoot $item.Dest
    if (-not $Drives.ContainsKey($root)) { $Drives[$root] = 0L }
    $Drives[$root] += (Get-Remaining $item)
}
$Short = $false
Write-Host ""
foreach ($root in $Drives.Keys) {
    $free = (New-Object System.IO.DriveInfo($root)).AvailableFreeSpace
    $need = $Drives[$root]
    $line = "  Disque {0} : ~{1} à télécharger, {2} libres" -f $root, (Format-Size $need), (Format-Size $free)
    if ($need -gt $free) { Write-Host "$line  -> PLACE INSUFFISANTE" -ForegroundColor Red; $Short = $true }
    elseif ($free - $need -lt 10GB) { Write-Host "$line  -> il restera moins de 10 Go" -ForegroundColor Yellow }
    else { Write-Host $line }
}
Write-Host ""

if ($Liste) {
    foreach ($item in $Todo) { Write-Host ("  - {0}`n      -> {1}" -f $item.Label, $item.Dest) }
    exit 0
}
if ($Todo.Count -eq 0) {
    Write-Host "Tout est déjà installé." -ForegroundColor Green
}
elseif ($Short -and -not $Force) {
    Write-Host "Place insuffisante : libérez de l'espace, choisissez un autre disque avec -ModelsDir, ou ajoutez -Force." -ForegroundColor Red
    exit 1
}
if (-not $SansFaceSwap) {
    Write-Host "Modèles InsightFace (buffalo_l, inswapper) : usage non commercial." -ForegroundColor Yellow
    Write-Host ""
}

# ---------------------------------------------------------------------------------------------------------------
# Téléchargements
# ---------------------------------------------------------------------------------------------------------------
$Failed = New-Object System.Collections.ArrayList
$n = 0
foreach ($item in $Todo) {
    $n++
    $sizeText = $(if ($item.Estimate -gt 1MB) { " (~$(Format-Size $item.Estimate))" } else { "" })
    Write-Host ("[{0}/{1}] {2}{3}" -f $n, $Todo.Count, $item.Label, $sizeText) -ForegroundColor Cyan
    try {
        if ($item.Zip) { Install-Zip $item } else { Invoke-Download $item.Url $item.Dest $item.Size $item.Quiet }
    }
    catch {
        Write-Host "      échec : $($_.Exception.Message)" -ForegroundColor Red
        [void]$Failed.Add($item)
    }
}

if ($Ollama) {
    $ollamaExe = Get-Command ollama -ErrorAction SilentlyContinue
    if ($ollamaExe) {
        Write-Host "Ollama : modèle de vision gemma4:e4b" -ForegroundColor Cyan
        & ollama pull gemma4:e4b
    }
    else {
        Write-Host "Ollama n'est pas installé : modèle de vision non téléchargé (facultatif)." -ForegroundColor Yellow
    }
}

# ---------------------------------------------------------------------------------------------------------------
# Résumé
# ---------------------------------------------------------------------------------------------------------------
Write-Host ""
if ($Failed.Count -gt 0) {
    Write-Host "$($Failed.Count) téléchargement(s) en échec :" -ForegroundColor Red
    foreach ($item in $Failed) { Write-Host "  - $($item.Label)" -ForegroundColor Red }
    Write-Host "Relancez le script : les fichiers déjà là sont gardés et les téléchargements interrompus reprennent." -ForegroundColor Yellow
    exit 1
}
Write-Host "Terminé." -ForegroundColor Green
if ($CustomModels) {
    Write-Host "Les modèles sont dans $ModelsDir : au premier lancement d'Emaki, indiquez-y une fois le transformer" -ForegroundColor Yellow
    Write-Host "Chroma (onglet 2) et le checkpoint AIO (onglet 5) ; le reste est retrouvé à partir de là." -ForegroundColor Yellow
}
Write-Host "Lancez Emaki avec Emaki.bat."
