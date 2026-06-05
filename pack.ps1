if (Test-Path "dist") {
    Remove-Item -Recurse -Force "dist"
}

New-Item "dist" -ItemType Directory

if (Test-Path "requirements.txt") {
    pip install --target ./deps -r requirements.txt
}

$artifacts = "cn-plugin-granite-embedding.py", "requirements.txt", "manifest.json", "__init__.py", "model"

if (Test-Path "deps") {
    $artifacts += "deps"
}

$compress = @{
LiteralPath = $artifacts
CompressionLevel = "Fastest"
DestinationPath = "dist\cn-plugin-granite-embedding.zip"
}
Compress-Archive @compress
