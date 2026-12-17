param([string]$Game='',[switch]$Ui,[switch]$Turns,[switch]$Quick)
# 1.4.69 checks in the game, from the command line (no UI driving). The game starts hidden in batch mode and its
# built-in test runner (LocalAiUnityTests.dll, compiled from tests/ against that game's assemblies) does the work:
# -Turns  real NN turns through the production turn bridge (--brass-search-v2-test), each seat with its own search and
#         Q-weight cap: Gamma-2 K16 Easy (shared, cap 123), Gamma-2 K16 Ultra (separate, 123), Gamma-2 K32 Hard (shared,
#         50), Gamma-1 K16 Easy (separate, 64) and Gamma-2 K16 Mid (separate, 96) (-Quick: the first only). Each worker
#         must offer both searches and the four caps; each reply must use the seat's search and cap, the cap's c2, all
#         its simulations (separate trees: half in each), random seeds, one search seed per turn, and the turn's first
#         request sampling with that seed.
# -Ui     the chooser test (tests/BrassLocalAI/Gamma2UiUnityTests.cs) with 1.4.69's search and cap rows.
# Neither switch: both. -Game picks the game folder: the installed game (default) or the spare copy that
# `build-q-cap-trees.py candidate` prepared (artifacts/card-tracker-player).
# The user's save folder and the game's registry key are backed up first and compared afterwards; the runner plays in
# its own repository under the game's artifacts/. A batch-mode start rewrites the game's screen settings in the
# registry, so the key is restored from the backup afterwards. Results: artifacts/q-cap-trees/tests/<utc>-<label>/.
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot '../../patch-install-common.ps1')
$root=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
if(-not $Ui -and -not $Turns){$Ui=$true;$Turns=$true}
$installedMode=($Game -eq '')
$gameRoot=if($installedMode){$root}else{(Resolve-Path -LiteralPath $Game).Path}
$study=Join-Path $root 'artifacts/q-cap-trees'
$build=Join-Path $study 'release-1.4.69'
$out=Join-Path $study ('tests/'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')+'-'+$(if($installedMode){'installed'}else{'candidate'}))
if(Get-Process -Name BrassBirminghamUnity,brass-ai-local -ErrorAction SilentlyContinue){throw 'Close the game and let the native worker retire first.'}
$m=Read-BrassJson (Join-Path $build 'build-manifest.json')
if($installedMode){
 $installed=Read-BrassJson (Join-Path $root 'artifacts/patch-installation.json')
 if($installed.version -ne $m.version){throw '1.4.69 is not installed.'}
}
$pins=@($m.files|ForEach-Object{@{path=('BrassBirminghamUnity_Data/Managed/'+$_.name);sha256=$_.sha256}})
$pins+=@($m.nativeFiles|ForEach-Object{@{path=('BrassNative/'+$_.path);sha256=$_.sha256}})
function VerifyRuntime {
 foreach($pin in $pins){if((Get-FileHash -LiteralPath (Join-Path $gameRoot $pin.path)).Hash -ne $pin.sha256){throw ('Runtime differs from the release: '+$pin.path)}}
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

# The test runner, compiled from the repository's test sources against this game's assemblies.
$managed=Join-Path $gameRoot 'BrassBirminghamUnity_Data/Managed'
$dll=Join-Path $out 'LocalAiUnityTests.dll'
$sources=@('tests/BrassLocalAI/LocalAiUnityTests.cs','tests/BrassLocalAI/AiExecutionResourceTests.cs','tests/BrassLocalAI/Gamma2UiUnityTests.cs')+@('NativeLocalUnityTests',
 'NativeMatchedUnityTests','NativeReleaseUnityTests','NativeValidationLifecycleTests','ReleaseSegmentUnityTests','SearchV2UnityTests'|ForEach-Object{"tests/RustBackendLocal/$_.cs"})
$rsp=Join-Path $out 'LocalAiUnityTests.rsp'
@('/nologo','/target:library','/langversion:7.3','/nostdlib+','/deterministic+','/optimize+',('/out:"'+$dll+'"'))+
 @(Get-ChildItem -LiteralPath $managed -Filter '*.dll'|ForEach-Object{'/reference:"'+$_.FullName+'"'})+
 @($sources|ForEach-Object{'"'+(Join-Path $root $_)+'"'})|Set-Content -LiteralPath $rsp -Encoding UTF8
& (Join-Path $root 'artifacts/patch-tools/microsoft.net.compilers.toolset.4.12.0/tasks/net472/csc.exe') ('@'+$rsp) | Set-Content -LiteralPath (Join-Path $out 'csc.log')
if($LASTEXITCODE -ne 0){Get-Content -LiteralPath (Join-Path $out 'csc.log')|Select-Object -Last 20;throw 'Test runner compilation failed.'}

$rail='artifacts/rust-backend/20261026-l14-study-v2/trusted-live-fixtures/live-92781-RailEra-2.json'
$canal='artifacts/rust-backend/20261026-l14-study-v2/trusted-live-fixtures/live-92781-CanalEra-2.json'
$cases=@()
if($Ui){$cases+=@{kind='ui';label='chooser'}}
if($Turns){
 $turnCases=@(@{model='gamma-2';k=16;difficulty='easy';trees='shared';cap=123;events=$rail},
  @{model='gamma-2';k=16;difficulty='ultra';trees='separate';cap=123;events=$canal},
  @{model='gamma-2';k=32;difficulty='hard';trees='shared';cap=50;events=$rail},
  @{model='gamma-1';k=16;difficulty='easy';trees='separate';cap=64;events=$rail},
  @{model='gamma-2';k=16;difficulty='mid';trees='separate';cap=96;events=$canal})
 if($Quick){$turnCases=@($turnCases[0])}
 $cases+=@($turnCases|ForEach-Object{$_.kind='turn';$_.label="$($_.model)-k$($_.k)-$($_.difficulty)-$($_.trees)-q$($_.cap)";$_})
}
$simulations=@{easy=3000;mid=5000;hard=7000;max=9000;ultra=11000}
$testRoot=Join-Path $gameRoot 'artifacts/patch-build';$targets=@('Managed/LocalAiUnityTests.dll','local-ai-native.json','local-ai-cold-menu.png');$retained=@()
foreach($name in $targets){
 $path=Join-Path $testRoot $name
 if(Test-Path -LiteralPath $path){$saved=Join-Path $out ('prior-test-artifacts/'+$name);[void](New-Item -ItemType Directory -Path (Split-Path -Parent $saved) -Force);Copy-Item -LiteralPath $path -Destination $saved;$retained+=$name}
}
$variables=@('BRASS_GAMMA2_UI_TEST','BRASS_SEARCH_V2_RESULT','BRASS_SEARCH_V2_EVENTS','BRASS_SEARCH_DIFFICULTY','BRASS_SEARCH_V2_SCENARIO','BRASS_SEARCH_K','BRASS_NN_TEMPERATURE',
 'BRASS_L14_TRACE','BRASS_SEARCH_HOLD_UNTIL_MS','BRASS_NN_FOCUS','BRASS_NN_MODEL','BRASS_SEARCH_TREES','BRASS_Q_WEIGHT_CAP')
$old=@{};foreach($name in $variables){$old[$name]=[Environment]::GetEnvironmentVariable($name,'Process')}
$rows=@()
try{
 [void](New-Item -ItemType Directory -Path (Join-Path $testRoot 'Managed') -Force)
 Copy-BrassAtomic $dll (Join-Path $testRoot 'Managed/LocalAiUnityTests.dll')
 foreach($case in $cases){
  $label=$case.label;$dir=Join-Path $out $label;[void](New-Item -ItemType Directory -Path $dir)
  foreach($name in $variables){[Environment]::SetEnvironmentVariable($name,$null,'Process')}
  Write-BrassJsonAtomic (Join-Path $testRoot 'local-ai-native.json') @{passed=$false;status='running-q-cap-trees-test'}
  $arguments=@('-batchmode','-logFile',('"'+(Join-Path $dir 'unity.log')+'"'),'--brass-local-ai-test')
  if($case.kind -eq 'ui'){
   [Environment]::SetEnvironmentVariable('BRASS_GAMMA2_UI_TEST','1','Process');$limit=300
  }else{
   $sims=$simulations[$case.difficulty];$turnMs=$sims*4+1000;$limit=$turnMs/1000+240
   foreach($entry in @{BRASS_SEARCH_V2_RESULT=(Join-Path $dir 'result.json');BRASS_SEARCH_V2_EVENTS=(Join-Path $root $case.events);
    BRASS_NN_MODEL=$case.model;BRASS_NN_FOCUS='neutral';BRASS_SEARCH_DIFFICULTY=$case.difficulty;BRASS_SEARCH_V2_SCENARIO='normal';
    BRASS_SEARCH_K=([string]$case.k);BRASS_NN_TEMPERATURE='1.0';BRASS_SEARCH_HOLD_UNTIL_MS='0';
    BRASS_SEARCH_TREES=$case.trees;BRASS_Q_WEIGHT_CAP=([string]$case.cap)}.GetEnumerator()){
    [Environment]::SetEnvironmentVariable($entry.Key,$entry.Value,'Process')}
   $arguments+=@('--brass-native-local-test','--brass-native-matched-test','--brass-search-v2-test')
  }
  $testSaves=@(Get-ChildItem -LiteralPath (Join-Path $gameRoot 'artifacts') -Directory -Filter 'a-*'|ForEach-Object{$_.FullName})
  $process=Start-Process -FilePath (Join-Path $gameRoot 'BrassBirminghamUnity.exe') -ArgumentList $arguments -WorkingDirectory $gameRoot -WindowStyle Hidden -PassThru
  $timer=[Diagnostics.Stopwatch]::StartNew()
  while(-not $process.WaitForExit(1000)){if($timer.Elapsed.TotalSeconds -gt $limit){$process.Kill();$process.WaitForExit();throw "In-game test watchdog: $label"}}
  # The runner keeps its test games in a new artifacts/a-* folder; keep it with this case's results.
  foreach($folder in @(Get-ChildItem -LiteralPath (Join-Path $gameRoot 'artifacts') -Directory -Filter 'a-*'|Where-Object{$_.FullName -notin $testSaves})){
   Move-Item -LiteralPath $folder.FullName -Destination (Join-Path $dir ('test-games-'+$folder.Name))}
  Copy-Item -LiteralPath (Join-Path $testRoot 'local-ai-native.json') -Destination (Join-Path $dir 'unity.json')
  $unity=Read-BrassJson (Join-Path $dir 'unity.json')
  foreach($image in @($unity.images)){if($image -and (Test-Path -LiteralPath $image)){Move-Item -LiteralPath $image -Destination $dir -Force}}
  $layouts=Join-Path $testRoot 'gamma2-ui-layouts.json';if(Test-Path -LiteralPath $layouts){Move-Item -LiteralPath $layouts -Destination $dir -Force}
  $log=Get-Content -LiteralPath (Join-Path $dir 'unity.log') -Raw
  $exceptions=@([regex]::Matches($log,'(?m)^.*Exception.*$')|ForEach-Object{$_.Value}|Where-Object{$_ -notmatch 'DOTWEEN'})
  if($process.ExitCode -ne 0 -or -not $unity.passed){throw "In-game test failed: $label $($unity.error)"}
  if($case.kind -eq 'ui'){
   $rows+=[pscustomobject]@{case=$label;passed=$true;checks=$unity.checks;images=@($unity.images|ForEach-Object{Split-Path -Leaf $_});exceptions=$exceptions.Count}
   Write-Output ("{0}: passed, {1} checks, {2} pictures" -f $label,$unity.checks,@($unity.images).Count)
   continue
  }
  $r=Read-BrassJson (Join-Path $dir 'result.json')
  $method=if($case.trees -eq 'separate'){'separate_trees_v1'}else{'shared_tree_v1'}
  if(-not $r.passed -or $r.difficulty -ne $case.difficulty -or $r.simulations -ne $sims -or $r.search_k -ne $case.k -or $r.nn_model -ne $case.model -or
   $r.search_method -ne $method -or $r.search_trees -ne $case.trees -or $r.q_weight_cap -ne $case.cap -or
   $r.commits.Count -ne 2 -or $r.commits[-1].remaining -ne 0 -or $r.turn_clock_ms -ge $turnMs -or
   $null -eq $r.game_mask -or $r.game_affinity -ne $r.game_mask -or -not $r.readiness.cpu.pinned){throw "In-game turn mismatch: $label"}
  # 1.4.69: the seat's search and cap, the cap's c2 from the policy, every simulation (separate trees: half in each).
  $capC2=$r.readiness.c2_by_q_weight_cap.([string]$case.cap).([string]$sims)
  foreach($reply in $r.replies){
   $searchedReply=($reply.provenance -eq 'search_supported' -or $reply.provenance -eq 'pooled_search_supported')
   if($reply.method -ne $method -or $reply.simulations -ne $sims -or $reply.requested_k -ne $case.k -or $reply.response_ready_ns -ge $reply.deadline_ns -or
    $reply.q_weight_cap -ne $case.cap -or $reply.c2 -ne $capC2 -or ($searchedReply -and ($reply.completed -ne $sims -or $reply.cap_stopped)) -or
    ($case.trees -eq 'separate' -and ($reply.sessions -ne 2 -or $reply.simulations_per_tree -ne $sims/2))){throw "Reply mismatch: $label"}
  }
  # Both searches and the four caps offered; random seeds and c_scale 0.1 kept from 1.4.68; one search seed for the
  # turn, the first request sampling with it.
  $c2=@($r.readiness.c2_by_simulations.PSObject.Properties|ForEach-Object{$_.Value})
  $caps=@($r.readiness.c2_by_q_weight_cap.PSObject.Properties|ForEach-Object{[int]$_.Name}|Sort-Object)
  if($r.readiness.seeds -ne 'random' -or $c2.Count -ne 5 -or @($c2|Where-Object{$_ -ne 0.1}).Count -or ($caps -join ',') -ne '50,64,96,123' -or
   (@($r.readiness.methods) -join ',') -ne 'shared_tree_v1,separate_trees_v1'){throw "Search settings mismatch: $label"}
  $seeds=@($r.replies|ForEach-Object{$_.seeds})
  if(@($seeds|Where-Object{$_.mode -ne 'random'}).Count -or @($seeds|ForEach-Object{[string]$_.search_seed}|Select-Object -Unique).Count -ne 1 -or
   $seeds[0].sample_seed -ne $seeds[0].search_seed -or @($seeds|ForEach-Object{[string]$_.sample_seed}|Select-Object -Unique).Count -ne $seeds.Count){
   throw "Seed mismatch: $label"}
  $searched=@($r.replies|Where-Object{$_.provenance -eq 'search_supported' -or $_.provenance -eq 'pooled_search_supported'})
  $rows+=[pscustomobject]@{case=$label;passed=$true;events=$case.events;checks=$unity.checks;requests=$r.requests;searched=$searched.Count;
   trees=$case.trees;qWeightCap=$case.cap;c2=$capC2;
   searchSeed=[string]$seeds[0].search_seed;sampleSeeds=@($seeds|ForEach-Object{[string]$_.sample_seed});
   modelIds=@($r.replies|ForEach-Object{$_.model_id}|Select-Object -Unique);threads=$r.readiness.threads;
   searchSeconds=@($searched|ForEach-Object{$stop=if($_.method -eq 'separate_trees_v1'){$_.timing.work_stopped_ns}else{$_.replay.work_stopped_ns};[math]::Round(($stop-$_.timing.started_ns)/1e9,2)});
   turnClockMs=[math]::Round($r.turn_clock_ms);turnMs=$turnMs;gameAffinity=$r.game_affinity;workerMask=$r.readiness.cpu.affinity_mask;exceptions=$exceptions.Count;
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
 Write-BrassJsonAtomic (Join-Path $out 'verification.json') @{version=$m.version;game=$gameRoot;installed=$installedMode;cases=$rows;savesUnchanged=$savesSame;
  registryChangedByTest=$registryChanged;registryAsBefore=$registrySame;
  sources=@($sources|ForEach-Object{@{path=$_;sha256=(Get-FileHash -LiteralPath (Join-Path $root $_)).Hash}});testDllSha256=(Get-FileHash -LiteralPath $dll).Hash}
 Write-Output ("Results: {0}" -f $out)
 Write-Output ("User save files unchanged: {0}; game registry key changed by the run: {1}, as before after restore: {2}" -f $savesSame,$registryChanged,$registrySame)
}
