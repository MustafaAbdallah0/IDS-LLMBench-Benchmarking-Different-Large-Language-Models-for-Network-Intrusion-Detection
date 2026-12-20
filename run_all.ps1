# run_all.ps1 - screen many models in zero-shot, few-shot and retrieval modes.
#
# Usage (PowerShell, in the ids_bench folder, with GENAI_API_KEY set):
#   .\run_all.ps1                      # standard models, 100 test flows each
#   .\run_all.ps1 -Group reasoning     # slow reasoning models (run these separately)
#   .\run_all.ps1 -Modes "retrieval","zeroshot"   # only some modes (faster)
#   .\run_all.ps1 -Limit 0             # all 1009 test flows (very long)
#   .\run_all.ps1 -Models "gemma3:27b","llama3.3:70b"   # your own list
#
# Resumable: re-run the same command and finished flows are skipped.
# Failed models are reported and skipped; the loop carries on.
param(
    [string]$Group = "standard",
    [string[]]$Models = @(),
    [string[]]$Modes = @("zeroshot", "fewshot", "retrieval"),
    [int]$Limit = 100,
    [int]$Rpm = 20,
    [int]$Workers = 2
)

if (-not $env:GENAI_API_KEY) { Write-Host "Set `$env:GENAI_API_KEY first."; exit 1 }

$standard = @(
    "gemma3:1b", "llama3.2:latest", "llama3.1:latest", "mistral:latest", "gemma3:12b",
    "phi4:latest", "gemma4:26b-a4b", "gemma3:27b", "llama4:latest",
    "llama3.1:70b-instruct-q4_K_M", "llama3.3:70b", "qwen2.5:72b"
)
$reasoning = @(
    "qwen3:1.7b", "qwen3:4b", "qwen3:8b", "deepseek-r1:1.5b", "deepseek-r1:7b",
    "qwen3:14b", "deepseek-r1:14b", "qwen3:30b", "qwen3:32b", "qwen3.8:27b",
    "deepseek-r1:32b", "qwq:latest", "gpt-oss:latest", "gpt-oss:120b", "qwq:32b-fp16"
)
# Not included on purpose: llava, qwen3-vl (vision), codellama, qwen3-coder, devstral-small-2
# (code), medgemma (medical). Add them with -Models if you want them.

if ($Models.Count -gt 0) { $list = $Models }
elseif ($Group -eq "reasoning") { $list = $reasoning }
elseif ($Group -eq "all") { $list = $standard + $reasoning }
else { $list = $standard }

python bench.py baseline

foreach ($m in $list) {
    foreach ($mode in $Modes) {
        Write-Host ""
        Write-Host "=== $m | $mode | $(Get-Date -Format HH:mm) ==="
        $cmd = @("bench.py", "run", "--models", $m, "--mode", $mode, "--splits", "test",
                 "--workers", $Workers, "--rpm", $Rpm)
        if ($Limit -gt 0) { $cmd += @("--limit", $Limit) }
        python @cmd
        if ($LASTEXITCODE -ne 0) { Write-Host "!! $m $mode stopped early (message above); continuing" }
    }
}

Write-Host ""
python bench.py report
