param([switch]$Quick)
# 1.4.65 in-game check of the installed release, from the command line (no UI driving). For each case the game
# starts hidden in batch mode and its built-in test runner (LocalAiUnityTests.dll, `--brass-search-v2-test`) plays
# one real NN turn through the production turn bridge: both actions committed, the reply's simulations, K, method
# and cap, the worker on the performance cores and the game off them, then end turn, save and load. Cases: Beta-Plus
# K16 at every difficulty (Max on an early-Canal turn, the widest roots; the others in early Rail), Beta-Plus K32
# Hard and Beta K8 Easy (-Quick: Beta-Plus K16 Easy only).
# The user's save folder and the game's registry key are backed up first and compared afterwards; the test plays in
# its own repository under artifacts/. A batch-mode start rewrites the game's screen settings in the registry
# (windowed, smaller), so the key is restored from the backup afterwards. (Started from the Claude app, the game
# writes to the app's private copy of the key; from a normal shell, to the real one.)
# Results: artifacts/shared-tree/installed-tests/<utc>/.
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot '../../patch-install-common.ps1')
$root=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$study=Join-Path $root 'artifacts/shared-tree'
$build=Join-Path $study 'release-1.4.65'
$out=Join-Path $study ('installed-tests/'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ'))
if(Get-Process -Name BrassBirminghamUnity,brass-ai-local -ErrorAction SilentlyContinue){throw 'Close the game and let the native worker retire first.'}
$installed=Read-BrassJson (Join-Path $root 'artifacts/patch-installation.json')
$m=Read-BrassJson (Join-Path $build 'build-manifest.json')
if($installed.version -ne '1.4.65-rust-local' -or $installed.version -ne $m.version){throw '1.4.65 is not installed.'}
$pins=@($m.files|ForEach-Object{@{path=('BrassBirminghamUnity_Data/Managed/'+$_.name);sha256=$_.sha256}})
$pins+=@($m.nativeFiles|ForEach-Object{@{path=('BrassNative/'+$_.path);sha256=$_.sha256}})
function VerifyRuntime {
 foreach($pin in $pins){if((Get-FileHash -LiteralPath (Join-Path $root $pin.path)).Hash -ne $pin.sha256){throw ('Installed runtime changed: '+$pin.path)}}
}
VerifyRuntime
[void](New-Item -ItemType Directory -Path $out)

# The user's save and settings, before anything starts.
$profile=Join-Path $env:USERPROFILE 'AppData/LocalLow/Cublo/Brass Birmingham'
$key='HKCU\Software\Cublo\Brass Birmingham'
function SaveState([string]$Label){
 $files=@(); if(Test-Path -LiteralPath $profile){$files=@(Get-ChildItem -LiteralPath $profile -Recurse -File|Where-Object {$_.Name -notin 'Player.log','Player-prev.log'}|
  ForEach-Object{[pscustomobject]@{path=$_.FullName.Substring($profile.Length);sha256=(Get-FileHash -LiteralPath $_.FullName).Hash}})}
 $reg=Join-Path $out ("registry-$Label.reg")
 & reg.exe export $key $reg /y | Out-Null
 if($LASTEXITCODE -ne 0){throw 'Registry export failed.'}
 return @{files=$files;registry=(Get-Content -LiteralPath $reg -Raw)}
}
if(Test-Path -LiteralPath $profile){Copy-Item -LiteralPath $profile -Destination (Join-Path $out 'profile-backup') -Recurse}
$before=SaveState 'before'

# The test runner, compiled from the repository's test sources against the installed assemblies.
$managed=Join-Path $root 'BrassBirminghamUnity_Data/Managed'
$dll=Join-Path $out 'LocalAiUnityTests.dll'
$sources=@('tests/BrassLocalAI/LocalAiUnityTests.cs','tests/BrassLocalAI/AiExecutionResourceTests.cs')+@('NativeLocalUnityTests','NativeMatchedUnityTests',
 'NativeReleaseUnityTests','NativeValidationLifecycleTests','ReleaseSegmentUnityTests','SearchV2UnityTests'|ForEach-Object{"tests/RustBackendLocal/$_.cs"})
$rsp=Join-Path $out 'LocalAiUnityTests.rsp'
@('/nologo','/target:library','/langversion:7.3','/nostdlib+','/deterministic+','/optimize+',('/out:"'+$dll+'"'))+
 @(Get-ChildItem -LiteralPath $managed -Filter '*.dll'|ForEach-Object{'/reference:"'+$_.FullName+'"'})+
 @($sources|ForEach-Object{'"'+(Join-Path $root $_)+'"'})|Set-Content -LiteralPath $rsp -Encoding UTF8
& (Join-Path $root 'artifacts/patch-tools/microsoft.net.compilers.toolset.4.12.0/tasks/net472/csc.exe') ('@'+$rsp) | Set-Content -LiteralPath (Join-Path $out 'csc.log')
if($LASTEXITCODE -ne 0){throw 'Test runner compilation failed.'}

$rail='artifacts/rust-backend/20261026-l14-study-v2/trusted-live-fixtures/live-92781-RailEra-2.json'
$canal='artifacts/rust-backend/20261026-l14-study-v2/trusted-live-fixtures/live-92781-CanalEra-2.json'
$cases=@(
 @{model='beta-2';k=16;difficulty='easy';events=$rail},@{model='beta-2';k=16;difficulty='mid';events=$rail},
 @{model='beta-2';k=16;difficulty='hard';events=$rail},@{model='beta-2';k=16;difficulty='max';events=$canal},
 @{model='beta-2';k=32;difficulty='hard';events=$rail},@{model='beta';k=8;difficulty='easy';events=$rail})
if($Quick){$cases=@($cases[0])}
$simulations=@{easy=3000;mid=5000;hard=7000;max=9000}
$testRoot=Join-Path $root 'artifacts/patch-build';$targets=@('Managed/LocalAiUnityTests.dll','local-ai-native.json','local-ai-cold-menu.png');$retained=@()
foreach($name in $targets){
 $path=Join-Path $testRoot $name
 if(Test-Path -LiteralPath $path){$saved=Join-Path $out ('prior-test-artifacts/'+$name);[void](New-Item -ItemType Directory -Path (Split-Path -Parent $saved) -Force);Copy-Item -LiteralPath $path -Destination $saved;$retained+=$name}
}
$variables=@('BRASS_SEARCH_V2_RESULT','BRASS_SEARCH_V2_EVENTS','BRASS_SEARCH_DIFFICULTY','BRASS_SEARCH_V2_SCENARIO','BRASS_SEARCH_K','BRASS_NN_TEMPERATURE','BRASS_L14_TRACE','BRASS_SEARCH_HOLD_UNTIL_MS','BRASS_NN_FOCUS','BRASS_NN_MODEL')
$old=@{};foreach($name in $variables){$old[$name]=[Environment]::GetEnvironmentVariable($name,'Process')}
$rows=@()
try{
 [void](New-Item -ItemType Directory -Path (Join-Path $testRoot 'Managed') -Force)
 Copy-BrassAtomic $dll (Join-Path $testRoot 'Managed/LocalAiUnityTests.dll')
 foreach($case in $cases){
  $label="$($case.model)-k$($case.k)-$($case.difficulty)";$dir=Join-Path $out $label;[void](New-Item -ItemType Directory -Path $dir)
  $sims=$simulations[$case.difficulty];$turnMs=$sims*4+1000
  Write-BrassJsonAtomic (Join-Path $testRoot 'local-ai-native.json') @{passed=$false;status='running-installed-shared-tree-test'}
  foreach($entry in @{BRASS_SEARCH_V2_RESULT=(Join-Path $dir 'result.json');
   BRASS_SEARCH_V2_EVENTS=(Join-Path $root $case.events);
   BRASS_NN_MODEL=$case.model;BRASS_NN_FOCUS='neutral';BRASS_SEARCH_DIFFICULTY=$case.difficulty;BRASS_SEARCH_V2_SCENARIO='normal';
   BRASS_SEARCH_K=([string]$case.k);BRASS_NN_TEMPERATURE='1.0';BRASS_L14_TRACE=$null;BRASS_SEARCH_HOLD_UNTIL_MS='0'}.GetEnumerator()){
   [Environment]::SetEnvironmentVariable($entry.Key,$entry.Value,'Process')}
  $testSaves=@(Get-ChildItem -LiteralPath (Join-Path $root 'artifacts') -Directory -Filter 'a-*'|ForEach-Object{$_.FullName})
  $arguments=@('-batchmode','-logFile',('"'+(Join-Path $dir 'unity.log')+'"'),'--brass-local-ai-test','--brass-native-local-test','--brass-native-matched-test','--brass-search-v2-test')
  $process=Start-Process -FilePath (Join-Path $root 'BrassBirminghamUnity.exe') -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru
  $timer=[Diagnostics.Stopwatch]::StartNew()
  while(-not $process.WaitForExit(1000)){if($timer.Elapsed.TotalSeconds -gt ($turnMs/1000+240)){$process.Kill();$process.WaitForExit();throw "In-game test watchdog: $label"}}
  # The runner keeps its test games in a new artifacts/a-* folder; keep it with this case's results.
  foreach($folder in @(Get-ChildItem -LiteralPath (Join-Path $root 'artifacts') -Directory -Filter 'a-*'|Where-Object{$_.FullName -notin $testSaves})){
   Move-Item -LiteralPath $folder.FullName -Destination (Join-Path $dir ('test-games-'+$folder.Name))}
  Copy-Item -LiteralPath (Join-Path $testRoot 'local-ai-native.json') -Destination (Join-Path $dir 'unity.json')
  $unity=Read-BrassJson (Join-Path $dir 'unity.json');$r=Read-BrassJson (Join-Path $dir 'result.json')
  $log=Get-Content -LiteralPath (Join-Path $dir 'unity.log') -Raw
  $exceptions=@([regex]::Matches($log,'(?m)^.*Exception.*$')|ForEach-Object{$_.Value}|Where-Object{$_ -notmatch 'DOTWEEN'})
  if($process.ExitCode -ne 0 -or -not $unity.passed -or -not $r.passed){throw "In-game test failed: $label $($unity.error)"}
  if($r.difficulty -ne $case.difficulty -or $r.simulations -ne $sims -or $r.search_k -ne $case.k -or $r.nn_model -ne $case.model -or
   $r.search_method -ne 'shared_tree_v1' -or $r.commits.Count -ne 2 -or $r.commits[-1].remaining -ne 0 -or $r.turn_clock_ms -ge $turnMs -or
   $null -eq $r.game_mask -or $r.game_affinity -ne $r.game_mask -or -not $r.readiness.cpu.pinned){throw "In-game turn mismatch: $label"}
  foreach($reply in $r.replies){
   if($reply.method -ne 'shared_tree_v1' -or $reply.simulations -ne $sims -or $reply.requested_k -ne $case.k -or $reply.response_ready_ns -ge $reply.deadline_ns -or
    ($reply.provenance -eq 'search_supported' -and ($reply.completed -ne $sims -or $reply.cap_stopped))){throw "Reply mismatch: $label"}
  }
  $searched=@($r.replies|Where-Object{$_.provenance -eq 'search_supported'})
  $rows+=[pscustomobject]@{case=$label;passed=$true;events=$case.events;checks=$unity.checks;requests=$r.requests;searched=$searched.Count;
   threads=$r.readiness.threads;maxInFlight=$r.readiness.max_in_flight;
   searchSeconds=@($searched|ForEach-Object{[math]::Round(($_.replay.work_stopped_ns-$_.timing.started_ns)/1e9,2)});
   turnClockMs=[math]::Round($r.turn_clock_ms);turnMs=$turnMs;deliveryMs=[math]::Round($r.delivery_ms);
   gameAffinity=$r.game_affinity;workerMask=$r.readiness.cpu.affinity_mask;exceptions=$exceptions.Count;
   resultSha256=(Get-FileHash -LiteralPath (Join-Path $dir 'result.json')).Hash}
  Write-Output ("{0}: passed, {1} request(s), search {2} s, turn clock {3}/{4} ms, game affinity {5}" -f $label,$r.requests,(($rows[-1].searchSeconds) -join '/'),$rows[-1].turnClockMs,$turnMs,$r.game_affinity)
 }
 VerifyRuntime
}finally{
 foreach($name in $variables){[Environment]::SetEnvironmentVariable($name,$old[$name],'Process')}
 foreach($name in $targets){$path=Join-Path $testRoot $name;if($name -in $retained){Copy-BrassAtomic (Join-Path $out ('prior-test-artifacts/'+$name)) $path}elseif(Test-Path -LiteralPath $path){Remove-Item -LiteralPath $path}}
 # The user's save and settings must be as they were.
 $after=SaveState 'after'
 $savesSame=((($before.files|ForEach-Object{$_.path+'='+$_.sha256}) -join '|') -eq (($after.files|ForEach-Object{$_.path+'='+$_.sha256}) -join '|'))
 $registryChanged=($before.registry -ne $after.registry)
 if($registryChanged){
  # Through cmd: Windows PowerShell turns redirected native stderr into errors.
  & cmd.exe /c ('reg import "'+(Join-Path $out 'registry-before.reg')+'" >nul 2>&1')
  if($LASTEXITCODE -ne 0){Write-Warning 'Registry restore failed; the backup is registry-before.reg in the results folder.'}
  $restored=SaveState 'restored'
 }else{$restored=$after}
 $registrySame=($before.registry -eq $restored.registry)
 Write-BrassJsonAtomic (Join-Path $out 'verification.json') @{version=$installed.version;cases=$rows;savesUnchanged=$savesSame;
  registryChangedByTest=$registryChanged;registryAsBefore=$registrySame;
  sources=@($sources|ForEach-Object{@{path=$_;sha256=(Get-FileHash -LiteralPath (Join-Path $root $_)).Hash}});testDllSha256=(Get-FileHash -LiteralPath $dll).Hash}
 Write-Output ("User save files unchanged: {0}; game registry key changed by the run: {1}, as before after restore: {2}" -f $savesSame,$registryChanged,$registrySame)
}
