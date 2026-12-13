$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    rustc --edition 2021 --crate-name fuqr --crate-type rlib -O furious-qr/src/lib.rs -o libfuqr.rlib
    if ($LASTEXITCODE -ne 0) { throw "fuqr compilation failed" }
    rustc --edition 2021 -O -C debuginfo=0 --extern fuqr=libfuqr.rlib zheng.rs -o zheng.exe
    if ($LASTEXITCODE -ne 0) { throw "Adapter compilation failed" }
    Remove-Item -LiteralPath .\libfuqr.rlib
} finally {
    Pop-Location
}
