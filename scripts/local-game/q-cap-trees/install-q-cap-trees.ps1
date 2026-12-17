param(
 [ValidateSet('Install','Rollback','Recover')][string]$Action='Install',
 [string]$GameRoot=(Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
)
# 1.4.69: a Q-weight cap (50, 64, 96 or 123) and a choice of search (one shared tree or the 1.4.64 separate trees) for
# each NN seat. Beta, Beta-Plus, Gamma-1 and Gamma-2 get the rebuilt worker (both searches), its source archive, their six
# policies (each cap's c2 map, the separate-trees settings) and build.json; BrassLegacyAI.dll gets the chooser rows and
# the per-seat settings. Models, warm-ups and READMEs stay byte for byte.
# Rollback and Recover restore 1.4.68 (the shared tree, c_scale 0.1 at every count).
# scripts/local-game/q-cap-trees/build-q-cap-trees.py
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot '../../patch-install-common.ps1')
$repo=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$study=Join-Path $repo 'artifacts/q-cap-trees'
$build=Join-Path $study 'release-1.4.69'
$game=(Resolve-Path -LiteralPath $GameRoot).Path
$record=Join-Path $game 'artifacts/patch-installation.json'
$intent=Join-Path $game 'artifacts/q-cap-trees.pending.json'
$backupRoot=Join-Path $game 'artifacts/patch-recovery'
$baseVersion='1.4.68-rust-local'
$version='1.4.69-rust-local'
$managed='BrassBirminghamUnity_Data/Managed'
# The files a 1.4.69 install may replace: the DLL and, in the four packages, the worker, its source archive, build.json
# and the six policies.
$replaceable='^BrassBirminghamUnity_Data/Managed/BrassLegacyAI\.dll$|^BrassNative/(beta-g1290|beta2-g1190|gamma1-g12310|gamma2-g11870)/(brass-ai-local\.exe|native-source\.zip|build\.json|policy(-k8|-k32)?(-t15)?\.json)$'

function Inside([string]$Path,[string]$Parent){
 $full=[IO.Path]::GetFullPath($Path)
 $boundary=[IO.Path]::GetFullPath($Parent).TrimEnd('\')+'\'
 if(-not $full.StartsWith($boundary,[StringComparison]::OrdinalIgnoreCase)){throw 'Q-cap-trees path escaped its directory.'}
 for($node=$full;$node.Length -ge $boundary.Length;$node=[IO.Path]::GetDirectoryName($node)){
  if((Test-Path -LiteralPath $node) -and ([IO.File]::GetAttributes($node) -band [IO.FileAttributes]::ReparsePoint)){throw 'Linked installation path refused.'}
 }
 return $full
}
function Hash([string]$Path){(Get-FileHash -LiteralPath $Path).Hash}
function RuntimePins($Files){foreach($f in $Files){@{path="$managed/$($f.name)";sha256=$f.sha256}}}
function Verify($Pins,[string]$Root){
 foreach($pin in $Pins){if((Hash (Inside (Join-Path $Root $pin.path) $Root)) -ne $pin.sha256){throw ('File changed: '+$pin.path)}}
}
function VerifyNativeExact($Native){
 # Exactly these package files under BrassNative, nothing more.
 $root=Join-Path $game 'BrassNative'
 Verify @(foreach($f in $Native){@{path=$f.path;sha256=$f.sha256}}) $root
 $count=@(Get-ChildItem -LiteralPath $root -Recurse -File).Count
 if($count -ne @($Native).Count){throw 'Unexpected native package file.'}
}
function Restore([string]$Backup){
 $backup=Inside $Backup $backupRoot
 $recovery=Read-BrassJson (Join-Path $backup 'recovery.json')
 $savedReceipt=Join-Path $backup 'patch-installation.json'
 if(-not $recovery -or $recovery.gameRoot -ne $game -or $recovery.version -ne $version -or (Hash $savedReceipt) -ne $recovery.receiptSha256){throw 'Recovery identity changed.'}
 foreach($f in $recovery.files){
  if($f.path -notmatch $replaceable -or -not $f.old){throw 'Recovery scope changed.'}
  if((Hash (Inside (Join-Path $backup $f.path) $backup)) -ne $f.old){throw 'Recovery file changed.'}
  if((Hash (Inside (Join-Path $game $f.path) $game)) -notin @($f.old,$f.new)){throw ('Unrelated runtime change: '+$f.path)}
 }
 foreach($f in $recovery.files){Copy-BrassAtomic (Join-Path $backup $f.path) (Join-Path $game $f.path)}
 $saved=Read-BrassJson $savedReceipt
 Verify (RuntimePins $saved.files) $game
 VerifyNativeExact $recovery.native
 Copy-BrassAtomic $savedReceipt $record
 return $saved.version
}

if($game -ne $repo){[void](Inside $game $study)}
if(Get-Process -Name BrassBirminghamUnity,brass-ai-local -ErrorAction SilentlyContinue){throw 'Close the game and let the native worker retire before patching.'}
$prior=Read-BrassJson $record
if(-not $prior -or $prior.gameRoot -ne $game){throw 'Matching installation receipt required.'}
Assert-BrassNoPendingSaves (Get-BrassSaveDataPaths @($prior))
if($Action -eq 'Recover'){
 $pending=Read-BrassJson $intent
 if(-not $pending -or $pending.gameRoot -ne $game){throw 'No matching interrupted q-cap-trees installation.'}
 $restored=Restore $pending.backup
 Remove-Item -LiteralPath $intent
 Write-Output "Recovered $restored."
 return
}
if(Test-Path -LiteralPath $intent){throw 'Recover the pending q-cap-trees installation first.'}
if($Action -eq 'Rollback'){
 if($prior.version -ne $version -or -not $prior.qCapTrees -or -not $prior.qCapTrees.recovery){throw 'No matching q-cap-trees rollback receipt.'}
 $restored=Restore $prior.qCapTrees.recovery
 Write-Output "Restored $restored."
 return
}

$m=Read-BrassJson (Join-Path $build 'build-manifest.json')
$q=Read-BrassJson (Join-Path $build 'qualification.json')
if(-not $q.passed -or $q.format -ne 'brass-q-cap-trees-release/1.0.0' -or $q.manifest_sha256 -ne (Hash (Join-Path $build 'build-manifest.json')) -or
 $prior.version -ne $baseVersion -or $m.baseVersion -ne $prior.version -or $m.version -ne $version -or $prior.stockSha256 -ne $m.stockSha256){throw 'Qualified q-cap-trees candidate and exact installed base required.'}
if($game -eq $repo -and (Hash $record) -ne $m.installedBaselineReceiptSha256){throw 'Installed baseline receipt changed.'}
if((($m.files.name) -join '|') -ne (($m.baseFiles.name) -join '|')){throw 'Unexpected managed file set.'}
Verify $m.sourcePins $repo
Verify (RuntimePins $m.baseFiles) $game
VerifyNativeExact $m.baseNative
$old=@{}
foreach($pin in $m.baseNative){$old["BrassNative/$($pin.path)"]=$pin.sha256}
foreach($f in $m.baseFiles){$old["$managed/$($f.name)"]=$f.sha256}
$candidate=@(foreach($pin in $m.nativeFiles){@{path="BrassNative/$($pin.path)";sha256=$pin.sha256}})
$candidate+=@(foreach($f in $m.files){@{path="$managed/$($f.name)";sha256=$f.sha256}})
$changes=@(foreach($pin in $candidate){
 $path=$pin.path
 if(-not $old.ContainsKey($path)){throw ('Unexpected runtime member: '+$path)}
 if($old[$path] -ne $pin.sha256){
  if($path -notmatch $replaceable){throw ('Unexpected replaced file: '+$path)}
  if((Hash (Inside (Join-Path $build $path) $build)) -ne $pin.sha256){throw ('Candidate changed: '+$path)}
  @{path=$path;old=$old[$path];new=$pin.sha256}
 }
})
$expected=@("$managed/BrassLegacyAI.dll")+@($m.changedNative|ForEach-Object{"BrassNative/$_"})
if(@($m.addedNative).Count -or (($changes.path|Sort-Object) -join '|') -ne (($expected|Sort-Object) -join '|')){throw 'Unexpected q-cap-trees patch scope.'}
$backup=Inside (Join-Path $backupRoot ('q-cap-trees-'+[Guid]::NewGuid().ToString('N'))) $game
foreach($f in $changes){
 $saved=Inside (Join-Path $backup $f.path) $backup
 [void](New-Item -ItemType Directory -Path (Split-Path -Parent $saved) -Force)
 Copy-Item -LiteralPath (Join-Path $game $f.path) -Destination $saved
}
Copy-Item -LiteralPath $record -Destination (Join-Path $backup 'patch-installation.json')
Write-BrassJsonAtomic (Join-Path $backup 'recovery.json') @{gameRoot=$game;version=$version;files=$changes;native=$m.baseNative;receiptSha256=(Hash $record)}
Write-BrassJsonAtomic $intent @{gameRoot=$game;backup=$backup;version=$version}
try{
 foreach($f in $changes){Copy-BrassAtomic (Join-Path $build $f.path) (Join-Path $game $f.path)}
 VerifyNativeExact $m.nativeFiles
 Verify (RuntimePins $m.files) $game
 $noise=@{installedUtc=[DateTime]::UtcNow.ToString('o');recovery=$backup;qWeightCaps=$m.qWeightCaps;defaultQWeightCap=$m.defaultQWeightCap;
  methods=$m.methods;simulationsPerTree=$m.simulationsPerTree;c2ByQWeightCap=$m.c2ByQWeightCap;nativeSourceSha256=$m.nativeSourceSha256;
  nativeSeconds=$m.nativeSeconds;measuredSecondsSeparate=$m.measuredSecondsSeparate;
  measurementSha256=$m.measurementSha256;qualificationSha256=(Hash (Join-Path $build 'qualification.json'));changedFiles=$changes;status='installed'}
 foreach($entry in @{version=$version;installedUtc=$noise.installedUtc;files=$m.files;qCapTrees=$noise}.GetEnumerator()){
  $prior|Add-Member -NotePropertyName $entry.Key -NotePropertyValue $entry.Value -Force
 }
 Write-BrassJsonAtomic $record $prior
 Remove-Item -LiteralPath $intent
}catch{
 $failure=$_
 try{[void](Restore $backup);Remove-Item -LiteralPath $intent}catch{Write-Warning ('Recovery pending: '+$_.Exception.Message)}
 throw $failure
}
Write-Output "Installed $version. Recovery backup: $backup"
