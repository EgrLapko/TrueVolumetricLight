# Makes the release archive dist\TrueVolumetricLight-<version>.zip from the last build. Its contents go into the game's
# folder as they are (bin\x64_dx12\...), which is also what mod managers expect of a Witcher 3 mod that is not a script
# mod. Run build.bat first. -CompanionOnly makes only the Companion's archive (a fix of the Companion alone), -MainOnly
# only the main one (the Companion unchanged).
param([string]$Version = "0.2.4-beta", [switch]$CompanionOnly, [switch]$MainOnly)

$root = Split-Path -Parent $PSScriptRoot

# The archive of a folder's contents, its entries named with forward slashes as zip wants them (Compress-Archive in
# Windows PowerShell 5.1 writes backslashes: "bin\x64_dx12\TrueVolumetricLight.addon64" as one file name to unzip,
# some mod managers and tools on Linux). Folders without files get an entry of their own.
function New-Zip([string]$dir, [string]$zip) {
	Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
	$base = (Resolve-Path $dir).Path.TrimEnd('\') + '\'
	$archive = [System.IO.Compression.ZipFile]::Open($zip, [System.IO.Compression.ZipArchiveMode]::Create)
	try {
		foreach ($item in Get-ChildItem -Recurse -Force $dir) {
			$name = $item.FullName.Substring($base.Length).Replace('\', '/')
			if ($item.PSIsContainer) {
				if (-not (Get-ChildItem -Force $item.FullName)) { [void]$archive.CreateEntry($name + '/') }
			} else {
				[void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $item.FullName, $name, [System.IO.Compression.CompressionLevel]::Optimal)
			}
		}
	} finally { $archive.Dispose() }
}
if (-not $CompanionOnly) {
$stage = Join-Path $root "dist\TrueVolumetricLight-$Version"
$zip = Join-Path $root "dist\TrueVolumetricLight-$Version.zip"
$bin = Join-Path $stage "bin\x64_dx12"
$folder = Join-Path $bin "TrueVolumetricLight"

if (Test-Path $stage) { Remove-Item -Recurse -Force $stage -Confirm:$false }
New-Item -ItemType Directory -Force $folder | Out-Null

Copy-Item (Join-Path $root "build\TrueVolumetricLight.addon64") $bin
Copy-Item (Join-Path $root "shaders\TrueVolumetricLight.hlsl") $folder
Copy-Item (Join-Path $root "release\README.txt") $folder
Copy-Item (Join-Path $root "release\THIRD_PARTY_NOTICES.txt") $folder

if (Test-Path $zip) { Remove-Item -Force $zip -Confirm:$false }
New-Zip $stage $zip
Get-ChildItem -Recurse $stage | Select-Object FullName, Length
Get-Item $zip | Select-Object FullName, Length
}

# The Companion (optional, an archive of its own: it needs Witcher Native Bridge): TrueVolumetricLight.asi and its script mod
if ($MainOnly) { return }
$cstage = Join-Path $root "dist\TrueVolumetricLight-Companion-$Version"
$czip = Join-Path $root "dist\TrueVolumetricLight-Companion-$Version.zip"
if (Test-Path $cstage) { Remove-Item -Recurse -Force $cstage -Confirm:$false }
$cbin = Join-Path $cstage "bin\x64_dx12"
New-Item -ItemType Directory -Force (Join-Path $cbin "TrueVolumetricLight") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $cstage "mods") | Out-Null
Copy-Item (Join-Path $root "build\TrueVolumetricLight.asi") $cbin
Copy-Item (Join-Path $root "release\README_Companion.txt") (Join-Path $cbin "TrueVolumetricLight")
Copy-Item (Join-Path $root "companion\modTrueVolumetricLight") (Join-Path $cstage "mods") -Recurse
if (Test-Path $czip) { Remove-Item -Force $czip -Confirm:$false }
New-Zip $cstage $czip
Get-ChildItem -Recurse $cstage | Select-Object FullName, Length
Get-Item $czip | Select-Object FullName, Length
