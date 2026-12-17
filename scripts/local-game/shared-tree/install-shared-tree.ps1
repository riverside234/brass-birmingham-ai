param(
 [ValidateSet('Install','Rollback','Recover')][string]$Action='Install',
 [string]$GameRoot=(Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
)
# 1.4.65: one shared search tree on a thread per performance core, for a fixed number of simulations per turn
# (Easy/Mid/Hard/Max 3000/5000/7000/9000, cap 4 ms per simulation), K 8/16/32, protocol brass-local-native/2.0.0.
# BrassLegacyAI.dll sends the counts and shows them. Rollback and Recover restore 1.4.64.
# ai-research/local-game/performance/LOCAL_SHARED_TREE_SEARCH_PLAN.md
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot '../../patch-install-common.ps1')
$repo=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$study=Join-Path $repo 'artifacts/shared-tree'
$build=Join-Path $study 'release-1.4.65'
$game=(Resolve-Path -LiteralPath $GameRoot).Path
$record=Join-Path $game 'artifacts/patch-installation.json'
$intent=Join-Path $game 'artifacts/shared-tree.pending.json'
$backupRoot=Join-Path $game 'artifacts/patch-recovery'
$baseVersion='1.4.64-rust-local'
$version='1.4.65-rust-local'
$managed='BrassBirminghamUnity_Data/Managed'
$changedPaths=@("$managed/BrassLegacyAI.dll")
foreach($model in 'beta-g1290','beta2-g1190'){
 foreach($name in 'brass-ai-local.exe','native-source.zip','build.json','README.txt','policy.json','policy-k8.json','policy-k32.json','policy-t15.json','policy-k8-t15.json','policy-k32-t15.json'){$changedPaths+="BrassNative/$model/$name"}
}

function Inside([string]$Path,[string]$Parent){
 $full=[IO.Path]::GetFullPath($Path)
 $boundary=[IO.Path]::GetFullPath($Parent).TrimEnd('\')+'\'
 if(-not $full.StartsWith($boundary,[StringComparison]::OrdinalIgnoreCase)){throw 'Shared-tree path escaped its directory.'}
 for($node=$full;$node.Length -ge $boundary.Length;$node=[IO.Path]::GetDirectoryName($node)){
  if((Test-Path -LiteralPath $node) -and ([IO.File]::GetAttributes($node) -band [IO.FileAttributes]::ReparsePoint)){throw 'Linked installation path refused.'}
 }
 return $full
}
function Hash([string]$Path){(Get-FileHash -LiteralPath $Path).Hash}
function RuntimePins($Files,$Native){
 foreach($f in $Files){@{path="$managed/$($f.name)";sha256=$f.sha256}}
 foreach($f in $Native){@{path="BrassNative/$($f.path)";sha256=$f.sha256}}
}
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
function CopyInto([string]$Source,[string]$Destination){
 [void](New-Item -ItemType Directory -Path (Split-Path -Parent $Destination) -Force)
 Copy-BrassAtomic $Source $Destination
}
function Restore([string]$Backup){
 $backup=Inside $Backup $backupRoot
 $recovery=Read-BrassJson (Join-Path $backup 'recovery.json')
 $savedReceipt=Join-Path $backup 'patch-installation.json'
 if(-not $recovery -or $recovery.gameRoot -ne $game -or $recovery.version -ne $version -or (Hash $savedReceipt) -ne $recovery.receiptSha256){throw 'Recovery identity changed.'}
 foreach($f in $recovery.files){
  if((Hash (Inside (Join-Path $backup $f.path) $backup)) -ne $f.old){throw 'Recovery file changed.'}
  if($f.path -notin $changedPaths){throw 'Recovery scope changed.'}
  $live=Inside (Join-Path $game $f.path) $game
  if((Hash $live) -notin @($f.old,$f.new)){throw ('Unrelated runtime change: '+$f.path)}
 }
 foreach($f in $recovery.files){CopyInto (Join-Path $backup $f.path) (Join-Path $game $f.path)}
 $saved=Read-BrassJson $savedReceipt
 Verify (RuntimePins $saved.files @()) $game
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
 if(-not $pending -or $pending.gameRoot -ne $game){throw 'No matching interrupted shared-tree installation.'}
 $restored=Restore $pending.backup
 Remove-Item -LiteralPath $intent
 Write-Output "Recovered $restored."
 return
}
if(Test-Path -LiteralPath $intent){throw 'Recover the pending shared-tree installation first.'}
if($Action -eq 'Rollback'){
 if($prior.version -ne $version -or -not $prior.sharedTree -or -not $prior.sharedTree.recovery){throw 'No matching shared-tree rollback receipt.'}
 $restored=Restore $prior.sharedTree.recovery
 Write-Output "Restored $restored."
 return
}

$m=Read-BrassJson (Join-Path $build 'build-manifest.json')
$q=Read-BrassJson (Join-Path $build 'qualification.json')
if(-not $q.passed -or $q.format -ne 'brass-shared-tree-release/1.0.0' -or $q.manifest_sha256 -ne (Hash (Join-Path $build 'build-manifest.json')) -or
 $prior.version -ne $baseVersion -or $m.baseVersion -ne $prior.version -or $m.version -ne $version -or $prior.stockSha256 -ne $m.stockSha256){throw 'Qualified shared-tree candidate and exact installed base required.'}
if($game -eq $repo -and (Hash $record) -ne $m.installedBaselineReceiptSha256){throw 'Installed baseline receipt changed.'}
Verify $m.sourcePins $repo
Verify (RuntimePins $m.baseFiles @()) $game
VerifyNativeExact $m.baseNative
$old=@{}
foreach($pin in $m.baseNative){$old["BrassNative/$($pin.path)"]=$pin.sha256}
foreach($f in $m.baseFiles){$old["$managed/$($f.name)"]=$f.sha256}
$candidate=@(foreach($pin in $m.nativeFiles){@{path="BrassNative/$($pin.path)";sha256=$pin.sha256}})
if(@($candidate).Count -ne @($m.baseNative).Count){throw 'Unexpected shared-tree package membership.'}
if((($m.files.name) -join '|') -ne (($m.baseFiles.name) -join '|')){throw 'Unexpected managed file set.'}
# Only managed files that change are shipped in the candidate (BrassLegacyAI.dll).
$candidate+=@(foreach($f in $m.files){if($f.sha256 -ne $old["$managed/$($f.name)"]){@{path="$managed/$($f.name)";sha256=$f.sha256}}})
foreach($pin in $candidate){if((Hash (Inside (Join-Path $build $pin.path) $build)) -ne $pin.sha256){throw ('Candidate changed: '+$pin.path)}}
$changes=@(foreach($pin in $candidate){
 if(-not $old.ContainsKey($pin.path)){throw ('Unexpected runtime member: '+$pin.path)}
 if($old[$pin.path] -ne $pin.sha256){@{path=$pin.path;old=$old[$pin.path];new=$pin.sha256}}
})
if((($changes.path|Sort-Object) -join '|') -ne (($changedPaths|Sort-Object) -join '|')){throw 'Unexpected shared-tree patch scope.'}
$backup=Inside (Join-Path $backupRoot ('shared-tree-'+[Guid]::NewGuid().ToString('N'))) $game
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
 Verify (RuntimePins $m.files @()) $game
 $shared=@{installedUtc=[DateTime]::UtcNow.ToString('o');recovery=$backup;protocol=$m.protocol;simulations=$m.simulations;
  deadlineMsPerSimulation=$m.deadlineMsPerSimulation;c2BySimulations=$m.c2BySimulations;holdWeight=$m.holdWeight;search=$m.search;
  measurementSha256=$m.measurementSha256;qualificationSha256=(Hash (Join-Path $build 'qualification.json'));
  changedFiles=$changes;status='installed'}
 foreach($entry in @{version=$version;installedUtc=$shared.installedUtc;files=$m.files;sharedTree=$shared}.GetEnumerator()){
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
