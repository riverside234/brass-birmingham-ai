param(
 [ValidateSet('Install','Rollback','Recover')][string]$Action='Install',
 [string]$GameRoot=(Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
)
# 1.4.66: Gamma-1 (the g12310 checkpoint) as a third NN model in BrassNative/gamma1-g12310, and the redesigned AI
# chooser (BrassLegacyAI.dll). Beta and Beta-Plus stay byte for byte. Install adds the package and replaces the DLL;
# Rollback and Recover restore 1.4.65: the old DLL comes back and the Gamma-1 package is removed.
# scripts/local-game/gamma1/build-gamma1.py
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot '../../patch-install-common.ps1')
$repo=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$study=Join-Path $repo 'artifacts/gamma1'
$build=Join-Path $study 'release-1.4.66'
$game=(Resolve-Path -LiteralPath $GameRoot).Path
$record=Join-Path $game 'artifacts/patch-installation.json'
$intent=Join-Path $game 'artifacts/gamma1.pending.json'
$backupRoot=Join-Path $game 'artifacts/patch-recovery'
$baseVersion='1.4.65-rust-local'
$version='1.4.66-rust-local'
$managed='BrassBirminghamUnity_Data/Managed'
$package='gamma1-g12310'

function Inside([string]$Path,[string]$Parent){
 $full=[IO.Path]::GetFullPath($Path)
 $boundary=[IO.Path]::GetFullPath($Parent).TrimEnd('\')+'\'
 if(-not $full.StartsWith($boundary,[StringComparison]::OrdinalIgnoreCase)){throw 'Gamma-1 path escaped its directory.'}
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
  $live=Inside (Join-Path $game $f.path) $game
  if($f.old){
   if($f.path -ne "$managed/BrassLegacyAI.dll"){throw 'Recovery scope changed.'}
   if((Hash (Inside (Join-Path $backup $f.path) $backup)) -ne $f.old){throw 'Recovery file changed.'}
   if((Hash $live) -notin @($f.old,$f.new)){throw ('Unrelated runtime change: '+$f.path)}
  }else{
   if(-not $f.path.StartsWith("BrassNative/$package/")){throw 'Recovery scope changed.'}
   if((Test-Path -LiteralPath $live) -and (Hash $live) -ne $f.new){throw ('Unrelated runtime change: '+$f.path)}
  }
 }
 foreach($f in $recovery.files){
  if($f.old){CopyInto (Join-Path $backup $f.path) (Join-Path $game $f.path)}
  else{$live=Inside (Join-Path $game $f.path) $game;if(Test-Path -LiteralPath $live){Remove-Item -LiteralPath $live}}
 }
 # The added package's folders, emptied above, go too.
 $folder=Inside (Join-Path $game "BrassNative/$package") $game
 if(Test-Path -LiteralPath $folder){
  if(@(Get-ChildItem -LiteralPath $folder -Recurse -File).Count){throw 'Unexpected file left in the Gamma-1 package.'}
  Remove-Item -LiteralPath $folder -Recurse
 }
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
 if(-not $pending -or $pending.gameRoot -ne $game){throw 'No matching interrupted Gamma-1 installation.'}
 $restored=Restore $pending.backup
 Remove-Item -LiteralPath $intent
 Write-Output "Recovered $restored."
 return
}
if(Test-Path -LiteralPath $intent){throw 'Recover the pending Gamma-1 installation first.'}
if($Action -eq 'Rollback'){
 if($prior.version -ne $version -or -not $prior.gamma1 -or -not $prior.gamma1.recovery){throw 'No matching Gamma-1 rollback receipt.'}
 $restored=Restore $prior.gamma1.recovery
 Write-Output "Restored $restored."
 return
}

$m=Read-BrassJson (Join-Path $build 'build-manifest.json')
$q=Read-BrassJson (Join-Path $build 'qualification.json')
if(-not $q.passed -or $q.format -ne 'brass-gamma1-release/1.0.0' -or $q.manifest_sha256 -ne (Hash (Join-Path $build 'build-manifest.json')) -or
 $prior.version -ne $baseVersion -or $m.baseVersion -ne $prior.version -or $m.version -ne $version -or $prior.stockSha256 -ne $m.stockSha256){throw 'Qualified Gamma-1 candidate and exact installed base required.'}
if($game -eq $repo -and (Hash $record) -ne $m.installedBaselineReceiptSha256){throw 'Installed baseline receipt changed.'}
Verify $m.sourcePins $repo
Verify (RuntimePins $m.baseFiles) $game
VerifyNativeExact $m.baseNative
$old=@{}
foreach($pin in $m.baseNative){$old["BrassNative/$($pin.path)"]=$pin.sha256}
foreach($f in $m.baseFiles){$old["$managed/$($f.name)"]=$f.sha256}
if((($m.files.name) -join '|') -ne (($m.baseFiles.name) -join '|')){throw 'Unexpected managed file set.'}
$candidate=@(foreach($pin in $m.nativeFiles){@{path="BrassNative/$($pin.path)";sha256=$pin.sha256}})
# Only managed files that change are shipped in the candidate (BrassLegacyAI.dll).
$candidate+=@(foreach($f in $m.files){if($f.sha256 -ne $old["$managed/$($f.name)"]){@{path="$managed/$($f.name)";sha256=$f.sha256}}})
foreach($pin in $candidate){if((Hash (Inside (Join-Path $build $pin.path) $build)) -ne $pin.sha256){throw ('Candidate changed: '+$pin.path)}}
$changes=@(foreach($pin in $candidate){
 if($old.ContainsKey($pin.path)){if($old[$pin.path] -ne $pin.sha256){@{path=$pin.path;old=$old[$pin.path];new=$pin.sha256}}}
 else{
  if(-not $pin.path.StartsWith("BrassNative/$package/")){throw ('Unexpected runtime member: '+$pin.path)}
  if(Test-Path -LiteralPath (Join-Path $game $pin.path)){throw ('Already present: '+$pin.path)}
  @{path=$pin.path;old=$null;new=$pin.sha256}
 }
})
$expected=@("$managed/BrassLegacyAI.dll")+@($m.addedNative|ForEach-Object{"BrassNative/$_"})
if((($changes.path|Sort-Object) -join '|') -ne (($expected|Sort-Object) -join '|')){throw 'Unexpected Gamma-1 patch scope.'}
$backup=Inside (Join-Path $backupRoot ('gamma1-'+[Guid]::NewGuid().ToString('N'))) $game
foreach($f in $changes){
 if(-not $f.old){continue}
 $saved=Inside (Join-Path $backup $f.path) $backup
 [void](New-Item -ItemType Directory -Path (Split-Path -Parent $saved) -Force)
 Copy-Item -LiteralPath (Join-Path $game $f.path) -Destination $saved
}
[void](New-Item -ItemType Directory -Path $backup -Force)
Copy-Item -LiteralPath $record -Destination (Join-Path $backup 'patch-installation.json')
Write-BrassJsonAtomic (Join-Path $backup 'recovery.json') @{gameRoot=$game;version=$version;files=$changes;native=$m.baseNative;receiptSha256=(Hash $record)}
Write-BrassJsonAtomic $intent @{gameRoot=$game;backup=$backup;version=$version}
try{
 foreach($f in $changes){CopyInto (Join-Path $build $f.path) (Join-Path $game $f.path)}
 VerifyNativeExact $m.nativeFiles
 Verify (RuntimePins $m.files) $game
 $gamma=@{installedUtc=[DateTime]::UtcNow.ToString('o');recovery=$backup;package=$package;label=$m.gamma1.label;key=$m.gamma1.key;
  generation=$m.gamma1.generation;modelId=$m.gamma1.model_id;trainingModelId=$m.gamma1.training_model_id;checkpointSha256=$m.gamma1.checkpoint_sha256;
  exportSha256=$m.gamma1.export_sha256;rewardId=$m.gamma1.reward_id;qualificationSha256=(Hash (Join-Path $build 'qualification.json'));
  changedFiles=$changes;status='installed'}
 foreach($entry in @{version=$version;installedUtc=$gamma.installedUtc;files=$m.files;gamma1=$gamma}.GetEnumerator()){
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
