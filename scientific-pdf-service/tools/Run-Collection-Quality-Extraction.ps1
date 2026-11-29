[CmdletBinding()]
param(
    [string]$BaseUrl = "http://127.0.0.1:8100",
    [int]$PollSeconds = 3,
    [int]$TimeoutMinutes = 180,
    [string]$AuditId = "",
    [string]$OutputPath = "$env:USERPROFILE\Desktop\4SightAI-Collection-Extraction-Summary.json"
)

$ErrorActionPreference = "Stop"
$BaseUrl = $BaseUrl.TrimEnd('/')

function Invoke-Api {
    param([string]$Method, [string]$Uri, $Body = $null)
    if ($null -ne $Body) {
        $json = $Body | ConvertTo-Json -Depth 20
        return Invoke-RestMethod -Method $Method -Uri $Uri -ContentType "application/json" -Body $json -TimeoutSec 120
    }
    return Invoke-RestMethod -Method $Method -Uri $Uri -TimeoutSec 120
}

Write-Host "4SightAI collection-wide equations / tables / figures extraction" -ForegroundColor Cyan
Write-Host "PDF service: $BaseUrl"
Write-Host "Scope: every unambiguously registered PDF; every physical page"
Write-Host "Publish results: enabled (machine candidates remain unverified)"

try {
    $health = Invoke-Api -Method Get -Uri "$BaseUrl/quality-audits/health"
} catch {
    throw "Cannot reach the PDF service at $BaseUrl. Start scientific-pdf-service first. Details: $($_.Exception.Message)"
}

if (-not $health.ok) { throw "PDF quality service health check did not return ok=true." }
if (-not $health.publish_assets_supported) {
    throw "This installed PDF service does not expose the asset publisher. Install the collection upgrade first."
}
if (-not $health.ocr_available) {
    throw "Tesseract OCR is not visible to the PDF service process. Set TESSERACT_CMD or add Tesseract to the service PATH, then restart the service."
}
Write-Host "Quality engine: $($health.quality_engine_version); OCR: available; geometry: $($health.geometry_engine)" -ForegroundColor Green

if ([string]::IsNullOrWhiteSpace($AuditId)) {
    $payload = @{
        profile = "comprehensive"
        ocr_mode = "auto"
        publish_assets = $true
    }
    $job = Invoke-Api -Method Post -Uri "$BaseUrl/quality-audits/run" -Body $payload
    if (-not $job.audit_id) { throw "The service did not return an audit_id." }
    Write-Host ""
    Write-Host "Batch job started: $($job.audit_id)" -ForegroundColor Green
} else {
    $job = Invoke-Api -Method Get -Uri "$BaseUrl/quality-audits/$AuditId"
    if (-not $job.audit_id) { throw "Could not load audit job $AuditId." }
    Write-Host ""
    Write-Host "Resuming status display for existing job: $AuditId" -ForegroundColor Green
}
Write-Host "Registered PDFs: $($job.total_documents); total pages: $($job.total_pages)"
if ($job.expected_filenames) {
    Write-Host "Registered source files:"
    foreach ($name in $job.expected_filenames) { Write-Host "  - $name" }
}
if ($job.registry_warnings -and @($job.registry_warnings).Count -gt 0) {
    Write-Warning "The PDF registry reported warnings; review these before calling the run complete:"
    $job.registry_warnings | ConvertTo-Json -Depth 8 | Write-Host
}

$deadline = (Get-Date).AddMinutes([Math]::Max(1, $TimeoutMinutes))
$lastLine = ""
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds ([Math]::Max(1, $PollSeconds))
    $status = Invoke-Api -Method Get -Uri "$BaseUrl/quality-audits/$($job.audit_id)"
    $line = "{0,6}% | {1}/{2} PDFs | {3}/{4} pages | {5} | {6}" -f `
        [double]$status.percent,
        [int]$status.completed_documents,
        [int]$status.total_documents,
        [int]$status.completed_pages,
        [int]$status.total_pages,
        [string]$status.status,
        [string]$status.current_document
    if ($line -ne $lastLine) { Write-Host $line; $lastLine = $line }

    if ($status.status -in @("completed", "completed_with_gaps")) { break }
    if ($status.status -eq "failed") {
        throw "Collection extraction failed: $($status.error) ($($status.error_type))"
    }
}

if ((Get-Date) -ge $deadline -and $status.status -notin @("completed", "completed_with_gaps")) {
    throw "Timed out waiting for the batch job. It continues in the service. Resume its status without starting a new run: .\tools\Run-Collection-Quality-Extraction.ps1 -AuditId `"$($job.audit_id)`""
}

$summary = Invoke-Api -Method Get -Uri "$BaseUrl/quality-audits/$($job.audit_id)/summary"
$parent = Split-Path -Parent $OutputPath
if ($parent -and -not (Test-Path $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
$summary | ConvertTo-Json -Depth 40 | Set-Content -Path $OutputPath -Encoding UTF8

Write-Host ""
Write-Host "BATCH EXTRACTION FINISHED" -ForegroundColor Green
Write-Host "Status: $($status.status)"
$documentCount = 0
if ($summary.total_documents) { $documentCount = [int]$summary.total_documents }
elseif ($summary.documents) { $documentCount = @($summary.documents).Count }
Write-Host "Documents: $documentCount; pages: $($summary.total_pages); analyzed: $($summary.analyzed_pages); failed pages: $($summary.failed_page_count)"
Write-Host "Detected candidates:"
foreach ($kind in @("equations", "tables", "figures")) {
    $count = 0
    if ($summary.total_candidates -and ($summary.total_candidates.PSObject.Properties.Name -contains $kind)) {
        $count = $summary.total_candidates.$kind
    }
    Write-Host ("  {0}: {1}" -f $kind, $count)
}
Write-Host "Published to chatbot asset store: $($summary.assets_published_to_chatbot_store)"
Write-Host "Published candidate counts: $($summary.published_asset_counts | ConvertTo-Json -Compress)"
Write-Host "Stored candidate counts (includes preserved earlier records): $($summary.stored_asset_counts | ConvertTo-Json -Compress)"
Write-Host "Review queue: $($summary.manual_review_queue | ConvertTo-Json -Compress)"
Write-Host "Summary saved: $OutputPath" -ForegroundColor Cyan
Write-Host "Important: all new machine-detected assets remain unverified and cannot be used as established scientific evidence until reviewed against their source page."
