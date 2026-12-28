[CmdletBinding()]
param([switch]$Apply)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$prefix = $root.TrimEnd('\') + '\'
function Inside([string]$relative) {
    $resolved = [IO.Path]::GetFullPath((Join-Path $root $relative))
    if (-not $resolved.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) { throw "Outside workspace: $relative" }
    return $resolved
}
function Digest([string]$path) { return (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Category([IO.FileInfo]$file) {
    $name = $file.Name
    if ($file.Extension -eq '.md') {
        if ($name -match '^README') { return 'docs/overview' }
        if ($name -match '^REPRODUCIBILITY|^INDEPENDENT|^external_') { return 'docs/reproduction' }
        if ($name -match '^UB4_') { return 'docs/history' }
        return 'docs/project'
    }
    if ($file.Extension -eq '.xml') { return 'models' }
    if ($file.Extension -eq '.txt') { return 'environment' }
    if ($file.Extension -eq '.ps1') {
        if ($name -match 'visio') { return 'code/figures' }
        return 'code/scripts'
    }
    if ($file.Extension -eq '.js' -or $name -match 'figure|^publication_tables') { return 'code/figures' }
    if ($name -match '^validate_|^verify_|_acceptance\.py$') { return 'code/validation' }
    if ($name -match '^audit_|^model_freeze|^freeze_|^qualify_|release_audit') { return 'code/audits' }
    if ($name -match '^run_project|^main') { return 'code/entrypoints' }
    if ($name -match '^package_|^reproduce_|^replay_|^controlled_|^capture_|^report_release|^summarize_release|^prepare_ub4') { return 'code/reproduction' }
    if ($name -match '^nav|^execution_navigation|^exact_zero|^strict_parking|^pick_arrival|^pick_navigation|^legacy_body|^departure_|^clearance_|^geometric_') { return 'code/navigation' }
    if ($name -match '^control|^arm_tracking|^manipulation_|^task_manipulation|^grasp_|^pick_feedback|^release_center|^release_pose|^payload_geometry|^transport_policy') { return 'code/manipulation' }
    if ($name -match '^perception|^observation_|^execution_observation|^rgb_|^postplacement_rgb|^state_estimation') { return 'code/perception' }
    if ($name -match '^mechanics|^execution_safety|^execution_boundary|^task_search|^recovery_|^phase_payload') { return 'code/planning' }
    if ($name -in @('config.py','sim.py','failure_taxonomy.py')) { return 'code/core' }
    return 'code/experiments'
}
$manifestPath = Inside 'code/maintenance/layout_manifest.json'
$archiveDir = Inside 'archive/workspace_layout_20261027'
if (Test-Path -LiteralPath $manifestPath) {
    $plan = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
} else {
    $files = @(Get-ChildItem -LiteralPath $root -File -Force | Where-Object { $_.Name -notin @('project.py','运行项目.ps1') })
    $entries = @($files | Sort-Object Name | ForEach-Object {
        [ordered]@{ original=$_.Name; organized=((Category $_) + '/' + $_.Name); sha256=(Digest $_.FullName); bytes=$_.Length; original_attributes=[int]$_.Attributes }
    })
    $plan = [ordered]@{ schema_version=1; created_at=(Get-Date -Format o); original_root=$root; entries=$entries; runtime_overlay_allowlist=@('README.md'); source_content_modified=$false; output_layout_preserved=$true }
    New-Item -ItemType Directory -Path $archiveDir -Force | Out-Null
    $plan | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifestPath -Encoding utf8
    $plan | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $archiveDir 'layout_manifest_before.json') -Encoding utf8
}
$plan.entries | Group-Object { Split-Path -Parent $_.organized } | Select-Object Name,Count | Format-Table -AutoSize
if (-not $Apply) { Write-Output 'Plan saved. No original files moved.'; exit 0 }

# Validate every source and destination before the first move. No wildcard moves.
foreach ($entry in $plan.entries) {
    $from = Inside $entry.original; $to = Inside $entry.organized
    if (Test-Path -LiteralPath $from) {
        if ((Digest $from) -ne $entry.sha256) { throw "Source changed: $($entry.original)" }
        if (Test-Path -LiteralPath $to) { throw "Destination exists: $($entry.organized)" }
    } elseif (-not (Test-Path -LiteralPath $to) -or (Digest $to) -ne $entry.sha256) {
        throw "Missing or changed source: $($entry.original)"
    }
}
$backup = Join-Path $archiveDir 'root_files_before.zip'
if (-not (Test-Path -LiteralPath $backup)) {
    $originalPaths = @($plan.entries | ForEach-Object { Inside $_.original })
    Compress-Archive -LiteralPath $originalPaths -DestinationPath $backup -CompressionLevel Optimal
}
foreach ($entry in $plan.entries) {
    $from = Inside $entry.original; $to = Inside $entry.organized
    if (Test-Path -LiteralPath $from) {
        New-Item -ItemType Directory -Path (Split-Path -Parent $to) -Force | Out-Null
        Move-Item -LiteralPath $from -Destination $to
    }
    if ((Digest $to) -ne $entry.sha256) { throw "Moved file mismatch: $($entry.organized)" }
}

# Junctions provide a single copy of results and images, with their original
# experiment paths intact. No source or result content is rewritten.
function View([string]$name, [string]$target) {
    $link = Inside $name; $source = Inside $target
    if (-not (Test-Path -LiteralPath $source -PathType Container)) { throw "Missing view target: $target" }
    New-Item -ItemType Directory -Path (Split-Path -Parent $link) -Force | Out-Null
    if (-not (Test-Path -LiteralPath $link)) { New-Item -ItemType Junction -Path $link -Target $source | Out-Null }
    $item = Get-Item -LiteralPath $link -Force
    if ($item.LinkType -ne 'Junction' -or [IO.Path]::GetFullPath($item.Target) -ne $source) { throw "Unexpected view: $name" }
}
View 'figures/paper' 'output/research/figures'
View 'figures/assets' 'output/research/figure_assets'
View 'results/current_r6' 'output/research/ub4_r6'
View 'results/comparison_r5' 'output/research/ub4_r5'
View 'results/datasets' 'output/research/data'
View 'results/model_validation' 'output/model_rebuild'
View 'results/hardware_plan_records' 'output/hardware_acceptance'
View 'archive/releases' 'output/research/release'
View 'archive/previous_cleanup' 'output/maintenance'
foreach ($dir in Get-ChildItem -LiteralPath (Inside 'output/research') -Directory) {
    if ($dir.Name -match '^(reports|revalidation|ub4_r[234])') {
        View ('results/history/' + $dir.Name) ('output/research/' + $dir.Name)
    }
}
foreach ($dir in Get-ChildItem -LiteralPath (Inside 'output') -Directory) {
    if ($dir.Name -like 'r6_*') { View ('archive/development_workspaces/' + $dir.Name) ('output/' + $dir.Name) }
}
$resourceName = '数学建模skills  (final）'
$resourceOld = Inside $resourceName
$resourceNew = Inside ('resources/' + $resourceName)
if ((Test-Path -LiteralPath $resourceOld) -and -not (Get-Item -LiteralPath $resourceOld).LinkType) {
    if (Test-Path -LiteralPath $resourceNew) { throw 'Resource destination already exists' }
    New-Item -ItemType Directory -Path (Inside 'resources') -Force | Out-Null
    Move-Item -LiteralPath $resourceOld -Destination $resourceNew
}
View $resourceName ('resources/' + $resourceName)

$receipt = [ordered]@{
    completed_at=(Get-Date -Format o); moved_files=$plan.entries.Count;
    moved_bytes=($plan.entries | Measure-Object bytes -Sum).Sum;
    all_moved_files_match_original_hash=$true;
    root_backup_sha256=(Digest $backup); original_results_moved_or_rewritten=$false;
    next_step='Run project.py check; only hide compatibility directories after verification.'
}
$receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $archiveDir 'organization_receipt.json') -Encoding utf8
Write-Output 'Source organization complete. All original file contents preserved.'
