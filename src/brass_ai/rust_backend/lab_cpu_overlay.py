"""Additive CPU-inference patches, applied only to a detached lab-native copy.

The qualified GPU binaries keep building from the untouched ``lab-native`` tree.
These exact-text patches add in-process ONNX Runtime evaluation to a separate
pair of binaries; each anchor must match once, so upstream drift fails loudly.
"""
import hashlib
from pathlib import Path
import shutil

from brass_ai.learning.contracts import SOURCE_ROOT, digest, require

CONTRACT = 'brass-lab-cpu-overlay/1.0.0'
OVERLAY_DIR = 'lab-native-cpu'
ORT = 'ort = { version = "=2.0.0-rc.10", default-features = false, features = ["std", "load-dynamic"] }'
# observation.rs/reward.rs/brass.rs: exact search decision reuse (no per-step
# views, legal sets or full key hashes); see ai-research/ENGINE_SEARCH_SPEED.md.
# g5781: card-independent legal generation (choices.rs, mod.rs), and catalog names borrowed instead of copied in
# every view and choice (dto.rs Name and its readers); see ai-research/G5781_LEAF_AND_VALUE_SPEED.md.
TEACHER_CORE_FILES = tuple('brass-ai-core/src/' + name for name in
                           ('state/mod.rs', 'state/choices.rs', 'state/observation.rs',
                            'search/brass.rs', 'search/reward.rs',
                            'state/dto.rs', 'state/catalog.rs', 'state/belief.rs', 'state/chance.rs',
                            'state/initial.rs', 'state/phases.rs', 'state/simulation.rs', 'state/indexes.rs',
                            'features/mod.rs', 'features/board.rs', 'features/derived.rs',
                            # g9385 teacher waves (ai-research/G9385_TEACHER_WAVES.md): the batch policy, the wave
                            # admission and the cooperative scheduler, which the teacher's copies lacked only in these.
                            'evaluation.rs', 'search/session/clock.rs', 'search/session/cooperative.rs'))
REWARD_FILE = 'brass-ai-core/src/search/reward.rs'
# g9385: exact patches on the teacher's own halving.rs and session/mod.rs, which carry the teacher and cotton
# overlays: the root-distinct wave rule (halving.rs, as in native/), and a session batch policy that sends a
# fixed-count teacher search through cooperative::run with its own root and draws.
TEACHER_CORE_PATCHES = {
    'brass-ai-core/src/search/halving.rs': (
        ('    /// FIFO reservations, round-robin launches, barrier before elimination.\n'
         '    pub fn reserve(&mut self) -> Result<Option<usize>> {\n'
         '        let issued = self.issued.len() as u64;\n',
         '    /// The edge the next `reserve` would issue, without issuing it.\n'
         '    pub fn peek(&self) -> Option<usize> {\n'
         '        let issued = self.issued.len() as u64;\n'),
        ('        if issued >= remaining {\n'
         '            return Ok(None);\n'
         '        }\n'
         '        let edge = self.survivors[(self.round_done + issued) as usize % self.survivors.len()];\n'
         '        self.issued.push_back(edge);\n'
         '        Ok(Some(edge))\n'
         '    }\n',
         '        if issued >= remaining {\n'
         '            return None;\n'
         '        }\n'
         '        Some(self.survivors[(self.round_done + issued) as usize % self.survivors.len()])\n'
         '    }\n'
         '    /// Whether the next reservation repeats an edge still pending (issued, not\n'
         '    /// yet completed): the root-distinct wave rule.\n'
         '    pub fn next_is_pending(&self) -> bool {\n'
         '        self.peek().is_some_and(|next| self.issued.contains(&next))\n'
         '    }\n'
         '    /// FIFO reservations, round-robin launches, barrier before elimination.\n'
         '    pub fn reserve(&mut self) -> Result<Option<usize>> {\n'
         '        let Some(edge) = self.peek() else {\n'
         '            return Ok(None);\n'
         '        };\n'
         '        self.issued.push_back(edge);\n'
         '        Ok(Some(edge))\n'
         '    }\n'),
    ),
    'brass-ai-core/src/search/session/mod.rs': (
        ('    teacher: Option<teacher::Exports>,\n',
         '    teacher: Option<teacher::Exports>,\n'
         '    batch: Option<crate::evaluation::BatchPolicy>,\n'),
        ('            teacher: None,\n            cotton: None,\n',
         '            teacher: None,\n            cotton: None,\n            batch: None,\n'),
        ('    pub fn take_teacher_export(&mut self) -> Option<teacher::Evidence> {\n'
         '        self.teacher.as_mut().and_then(|t| t.current.take())\n'
         '    }\n',
         '    pub fn take_teacher_export(&mut self) -> Option<teacher::Evidence> {\n'
         '        self.teacher.as_mut().and_then(|t| t.current.take())\n'
         '    }\n'
         '    /// g9385 CPU teacher waves: this session\'s searches run through cooperative::run\n'
         '    /// with their own root evaluation and draws, scoring root-distinct leaves together.\n'
         '    pub fn set_teacher_batch(&mut self, policy: crate::evaluation::BatchPolicy) -> Result<()> {\n'
         '        check(self.request == 0 && self.teacher.is_some(), "teacher batch admission")?;\n'
         '        cooperative::validate_policy(policy)?;\n'
         '        check(policy.distinct_roots && policy.untimed, "teacher waves must be root-distinct and untimed")?;\n'
         '        self.batch = Some(policy);\n'
         '        Ok(())\n'
         '    }\n'),
        ('            if let Some((_, policy)) = cooperative {\n',
         '            if let Some(policy) = cooperative.map(|(_, p)| p).or(self.batch) {\n'),
    ),
}

PATCHES = {
    'Cargo.toml': (
        ('[dependencies]\nbrass-ai-core = { path = "../native/brass-ai-core" }\n',
         '[dependencies]\n' + ORT + '\nbrass-ai-core = { path = "../native/brass-ai-core" }\n'),
    ),
    'src/lib.rs': (
        ('pub mod scoring;\n', 'pub mod cpu_autoplay;\npub mod cpu_capture;\npub mod cpu_cotton;\npub mod cpu_eval;\n'
                              'pub mod cpu_group;\npub mod scoring;\n'),
        ('impl Lane {\n    pub fn new(',
         'impl Lane {\n'
         '    /// Tensors of the last `feature_arrays` call, for in-process inference.\n'
         '    pub fn feature_tensors(&self) -> Result<&brass_ai_core::features::FeatureTensors> {\n'
         '        Ok(self.encoder.tensors().ok_or("missing tensors")?)\n'
         '    }\n'
         '    pub fn new('),
    ),
    'src/main.rs': (
        ('    let mut export_cursors = (0usize, 0usize);\n',
         '    let mut export_cursors = (0usize, 0usize);\n'
         '    let mut cpu = brass_lab_collector::cpu_eval::Cache::default();\n'),
        ('"performance_wire":"ordinary-collector-fast/1","export_pages":"ordinary-export-pages/1"}),',
         '"performance_wire":"ordinary-collector-fast/1","export_pages":"ordinary-export-pages/1",\n'
         '                        "cpu_inference":brass_lab_collector::cpu_eval::CONTRACT,\n'
         '                        "autoplay":brass_lab_collector::cpu_autoplay::CONTRACT}),'),
        ('                "checkpoint" => {\n',
         '                "configure_cpu" => cpu.configure(&r),\n'
         '                "load_model" => cpu.load(&r),\n'
         '                "cpu_report" => Ok(cpu.report()),\n'
         '                "infer" => {\n'
         '                    check(revision <= u32::MAX as u64, "invalid revision")?;\n'
         '                    let context: brass_ai_core::features::FeatureContext =\n'
         '                        serde_json::from_value(r["context"].clone())?;\n'
         '                    let model = context.model_id.clone();\n'
         '                    let l = lane.as_mut().ok_or("missing lane")?;\n'
         '                    let mut meta = l.encode_features(token, revision as u32, context)?;\n'
         '                    let (bytes, forward_ns) = cpu.infer(&model, l.feature_tensors()?)?;\n'
         '                    meta["wire"] = json!("ordinary-infer/1");\n'
         '                    meta["bytes"] = json!(bytes.len());\n'
         '                    meta["forward_ns"] = json!(forward_ns);\n'
         '                    arrays = Some(vec![bytes]);\n'
         '                    Ok(meta)\n'
         '                }\n'
         '                // Build step 9: a whole ordinary game in one call, sampler included.\n'
         '                "autoplay" => {\n'
         '                    let l = lane.as_mut().ok_or("missing lane")?;\n'
         '                    l.autoplay(token, &r, &mut cpu)\n'
         '                }\n'
         '                "checkpoint" => {\n'),
    ),
    'src/collection_wire.rs': (
        ('    pub fn feature_arrays(\n',
         '    pub fn feature_arrays(\n'
         '        &mut self, token: &str, revision: u32, context: FeatureContext,\n'
         '    ) -> Result<(Value, Vec<u8>)> {\n'
         '        let mut meta = self.encode_features(token, revision, context)?;\n'
         '        let bytes = self.tensor_bytes()?;\n'
         '        meta["bytes"] = json!(bytes.len());\n'
         '        Ok((meta, bytes))\n'
         '    }\n\n'
         '    pub fn encode_features(\n'),
        ('    ) -> Result<(Value, Vec<u8>)> {\n'
         '        check(self.pending.is_empty(), "forced acknowledgements pending")?;\n',
         '    ) -> Result<Value> {\n'
         '        check(self.pending.is_empty(), "forced acknowledgements pending")?;\n'),
        ('        let t = self.encoder.tensors().ok_or("missing tensors")?;\n'
         '        check(t.legal_mask.iter().all(|x| *x), "ordinary candidate mask")?;\n'
         '        let mut bytes = Vec::with_capacity((t.state.len() + t.actions.len()) * 4 + 32);\n'
         '        for x in t.state.iter().chain(&t.actions) {\n'
         '            bytes.extend_from_slice(&x.to_le_bytes());\n'
         '        }\n'
         '        for x in &t.stable_to_relative {\n'
         '            bytes.extend_from_slice(&x.to_le_bytes());\n'
         '        }\n'
         '        Ok((\n'
         '            json!({"wire":"ordinary-arrays/1",',
         '        Ok(json!({"wire":"ordinary-arrays/1",'),
        ('            "choice_ids":choices.iter().map(|x| &x.id).collect::<Vec<_>>(),"context":context,\n'
         '            "bytes":bytes.len()}),\n'
         '            bytes,\n'
         '        ))\n',
         '            "choice_ids":choices.iter().map(|x| &x.id).collect::<Vec<_>>(),"context":context}))\n'),
    ),
    'src/teacher.rs': (
        # g4288: a group header runs several tables in one process (cpu_group.rs), each on
        # its own thread with the unchanged single-table body below.
        ('pub fn run() -> Result<()> {\n'
         '    let mut input = io::stdin().lock();\n'
         '    let output = io::stdout().lock();\n'
         '    let request: Value = serde_json::from_slice(&read_frame(&mut input)?)?;\n',
         'pub fn run() -> Result<()> {\n'
         '    let mut input = io::stdin().lock();\n'
         '    let request: Value = serde_json::from_slice(&read_frame(&mut input)?)?;\n'
         '    if request["contract"] == crate::cpu_group::CONTRACT {\n'
         '        return crate::cpu_group::run(input, run_request::<io::Empty, crate::cpu_group::Tagged>);\n'
         '    }\n'
         '    run_request(request, input, io::stdout().lock())\n'
         '}\n\n'
         'pub fn run_request<R: Read, W: Write>(request: Value, input: R, output: W) -> Result<()> {\n'),
        ('    let ack: Value = serde_json::from_slice(&read_frame(&mut peer.input)?)?;\n'
         '    let after = peer.clock.now_ns();\n'
         '    check(ack["job"] == peer.expected && ack["index"] == index && ack["status"] == "ok",\n'
         '          "stale/rejected turn verification")?;\n',
         '    if !peer.stream_turns {\n'
         '        let ack: Value = serde_json::from_slice(&read_frame(&mut peer.input)?)?;\n'
         '        check(ack["job"] == peer.expected && ack["index"] == index && ack["status"] == "ok",\n'
         '              "stale/rejected turn verification")?;\n'
         '    }\n'
         '    let after = peer.clock.now_ns();\n'),
        ('    root_stats: Option<Statistics>,\n', '    root_stats: Option<Statistics>,\n    stream_turns: bool,\n'),
        ('search_value:None,root_watch:None,root_stats:None,',
         'search_value:None,root_watch:None,root_stats:None,stream_turns:false,'),
        ('search_value:None,root_watch:Some(info.clone()),root_stats:None };',
         'search_value:None,root_watch:Some(info.clone()),root_stats:None,stream_turns:false };'),
        ('    let initial: StateDto =',
         '    let stream_turns = request["turn_handoff"] == "verified-stream/1";\n'
         '    let initial: StateDto ='),
        ('        root_watch: None, root_stats: None,\n    };',
         '        root_watch: None, root_stats: None, stream_turns,\n    };'),
        ('    let calibration = request["op"] == "calibrate";\n',
         '    crate::cpu_eval::teacher_install(&request, &expected, reward.insolvency.max_cost)?;\n'
         '    check(!stream_turns || (request["op"] == "run" && crate::cpu_eval::teacher_count_mode()),\n'
         '          "streamed turn verification requires a CPU count table")?;\n'
         '    let calibration = request["op"] == "calibrate";\n'),
        ('    let mut values = Vec::new();\n',
         '    let mut values = Vec::new();\n'
         '    let mut value_count = 0;\n'
         '    let mut count_root = |row: &Option<Value>| {\n'
         '        if let Some(value) = row {\n'
         '            value_count += 1;\n'
         '            if !stream_turns { values.push(value.clone()); }\n'
         '        }\n'
         '    };\n'),
        ('                if let Some(value) = &turn_work.value_row { values.push(value.clone()); }\n',
         '                count_root(&turn_work.value_row);\n'),
        ('        if let Some(value) = &turn_work.value_row { values.push(value.clone()); }\n'
         '        turn_reports.push(finish_turn',
         '        count_root(&turn_work.value_row);\n'
         '        turn_reports.push(finish_turn'),
        ('searched_turns == 64 && values.len() == 64', 'searched_turns == 64 && value_count == 64'),
        # g3423 search auxiliary: the table's era-end scoring maps, once, with its finish message.
        # The teacher already feeds this recorder at every transition (ordinary_after); only the emit is new.
        ('"value_rows":values,"final_spent":ledger.spent,',
         '"value_rows":values,"value_count":value_count,"scoring":recorder.finish(&state.export())?,'
         '"search_rows":crate::cpu_capture::finish(),"final_spent":ledger.spent,'),
        # g3471 search rows: a later main action of a searched turn, or a decision the per-era sample keeps,
        # is encoded once before it is applied (cpu_capture; off unless the job's revision asks for it).
        ('        if session.is_some() && view.context.phase == Phase::Action { first_action = false; }\n',
         '        if let Some(capture) = crate::cpu_capture::kind(view.context.era, view.context.revision,\n'
         '            all_seat && session.is_some() && view.context.phase == Phase::Action, first_action,\n'
         '            actual.actions.len(), searched_turns)? {\n'
         '            peer.encoder.encode(&view, &actual.key.choices, &root.context, &mut || Ok(()))?;\n'
         '            let t = peer.encoder.tensors().ok_or("missing captured tensor")?;\n'
         '            crate::cpu_capture::record(capture, json!({"index":searched_turns,"seat":seat,\n'
         '                "revision":view.context.revision,"decision":view.context.phase,"phase":phase(&view),\n'
         '                "legal":actual.actions.len(),"actions_remaining":view.context.actions_remaining,\n'
         '                "state":t.state,"mapping":t.stable_to_relative,"remaining":ledger.remaining(),"spent":ledger.spent,\n'
         '                "turn_key":[view.context.era,view.context.round,view.context.turn,view.context.turn_owner]}))?;\n'
         '        }\n'
         '        if session.is_some() && view.context.phase == Phase::Action { first_action = false; }\n'),
        # The g1190 restart schedule's Stage B moves w in .02 steps (fifty collections):
        # a 1/100 grid keeps every earlier 1/20 weight valid.
        ('            && (w * 20. - (w * 20.).round()).abs() < 1e-8\n',
         '            && (w * 100. - (w * 100.).round()).abs() < 1e-8\n'),
        ('        self.encoding_ns += start.elapsed().as_nanos() as u64;\n'
         '        let mut binding = json!(',
         '        self.encoding_ns += start.elapsed().as_nanos() as u64;\n'
         '        if crate::cpu_eval::teacher_enabled() {\n'
         '            let began = Instant::now();\n'
         '            let (logits, utility) =\n'
         '                crate::cpu_eval::teacher_evaluate(tensors, self.search_value.as_ref())?;\n'
         '            self.wait_ns += began.elapsed().as_nanos() as u64;\n'
         '            self.requests += 1;\n'
         '            check(self.clock.now_ns() < self.deadline, "expired/cancelled CPU reply")?;\n'
         '            check(logits.len() == info.actions.len(), "CPU legal width differs")?;\n'
         '            let stats = Statistics::new(logits, utility)?;\n'
         '            if self.root_watch.as_ref() == Some(info) { self.root_stats = Some(stats.clone()); }\n'
         '            return Ok(stats);\n'
         '        }\n'
         '        let mut binding = json!('),
        ('        let mut game = Brass::new(root.clone(), false)?;\n'
         '        let actual = game.root()?;\n',
         '        // The frozen importer refuses a legal mid-sale develop bonus that still owes beer,\n'
         '        // so search cannot rebuild that root. Build it from the true state; the policy\n'
         '        // then chooses, as it does for any unsearched decision.\n'
         '        let unsearchable = crate::cpu_eval::unimportable_bonus(&state);\n'
         '        let actual = if unsearchable {\n'
         '            crate::cpu_eval::direct_root(&state, &view, &root.recall, &root.context, &ledger)?\n'
         '        } else {\n'
         '            let mut game = Brass::new(root.clone(), false)?;\n'
         '            game.root()?\n'
         '        };\n'),
        ('        let choice = if let Some(owner) = &mut session {\n',
         '        let choice = if let Some(owner) = session.as_mut().filter(|_| !unsearchable) {\n'),
        ('"verification_policy":"sampled-unbounded-verification/3"}),',
         '"verification_policy":"sampled-unbounded-verification/3",\n'
         '        "turn_handoff":if stream_turns {"verified-stream/1"} else {"turn-ack/1"},\n'
         '        "inference":crate::cpu_eval::teacher_receipt()}),'),
        ('    fast: bool,\n}\n\n#[derive(Default,serde::Serialize)]',
         '    fast: bool,\n    c_scale: f64,\n}\n\n#[derive(Default,serde::Serialize)]'),
        ('            turn_work.fast = forced_fast || !scheduled;\n',
         '            turn_work.fast = forced_fast || !scheduled;\n'
         '            turn_work.c_scale = crate::cpu_eval::teacher_c_scale(turn_work.fast);\n'),
        ('                k: if turn_work.fast { 4 } else { 16 },\n',
         '                k: crate::cpu_eval::teacher_k(turn_work.fast, calibration, if turn_work.fast { 4 } else { 16 }),\n'),
        ('                simulations: 8,\n',
         '                simulations: crate::cpu_eval::teacher_simulations(turn_work.fast, calibration),\n'
         '                c2: turn_work.c_scale,\n'),
        ('"profile":if turn_work.fast {"fast"} else {"full"}}));',
         '"profile":if turn_work.fast {"fast"} else {"full"},"c_scale":turn_work.c_scale}));'),
        ('    now: u64,\n) -> Result<Option<Value>> {\n    check(e.info == *actual,',
         '    now: u64,\n) -> Result<Option<Value>> {\n'
         '    label_for_scale(e, actual, expected, played, kind, supported, budget, now, crate::cpu_eval::teacher_c_scale(false))\n'
         '}\n\n'
         'fn label_for_scale(\n'
         '    e: &Evidence, actual: &Info<Key, String>, expected: &Value, played: &str,\n'
         '    kind: &str, supported: bool, budget: Budget, now: u64, c_scale: f64,\n'
         ') -> Result<Option<Value>> {\n    check(e.info == *actual,'),
        ('                        label(\n                            e,',
         '                        label_for_scale(\n                            e,'),
        ('                            out.budget,\n                            clock.now_ns(),\n',
         '                            out.budget,\n                            clock.now_ns(),\n                            turn_work.c_scale,\n'),
        ('                if let Some(mut row) = label(\n',
         '                if let Some(mut row) = label_for_scale(\n'),
        ('                    session.as_ref().unwrap().budget(),\n                    clock.now_ns(),\n',
         '                    session.as_ref().unwrap().budget(),\n                    clock.now_ns(),\n                    turn_work.c_scale,\n'),
        ('    let target: Vec<f32> = e.policy()?.into_iter().map(|v| v as f32).collect();\n',
         '    let target: Vec<f32> = crate::cpu_eval::teacher_policy(&e.stats, e.info.actor, c_scale)?\n'
         '        .into_iter()\n'
         '        .map(|v| v as f32)\n'
         '        .collect();\n'),
        ('"c1":50,"c2":0.1,"max_n":', '"c1":50,"c2":c_scale,"max_n":'),
        ('"requested_k":16,"effective_k":',
         '"requested_k":crate::cpu_eval::teacher_k(false, false, 16),"effective_k":'),
        ('                profile_budget(clock.now_ns(), turn_work.fast)?,\n',
         '                match crate::cpu_eval::teacher_turn_budget(clock.now_ns(), turn_work.fast, calibration)? {\n'
         '                    Some(budget) => budget,\n'
         '                    None => profile_budget(clock.now_ns(), turn_work.fast)?,\n'
         '                },\n'),
        ('            let mode = if calibration {\n                Mode::Count\n',
         '            let mode = if calibration || crate::cpu_eval::teacher_count_mode() {\n                Mode::Count\n'),
        ('                    if all_seat { row["teacher"]["search_value"] = job["search_value"].clone(); }\n',
         '                    if all_seat { row["teacher"]["search_value"] = job["search_value"].clone(); }\n'
         '                    if crate::cpu_eval::teacher_enabled() { row["teacher"]["inference_backend"] = json!("cpu-ort"); }\n'
         '                    crate::cpu_eval::teacher_mark_label(&mut row, turn_work.fast, explored)?;\n'),
        # g1491: a job with the reviewed revision labels its short searches too.
        ('        if session.is_some() && view.context.phase == Phase::Action && !turn_work.fast && !h2h && job["shadow_probe"] != true {\n',
         '        if session.is_some() && view.context.phase == Phase::Action\n'
         '            && (!turn_work.fast || crate::cpu_eval::teacher_short_labels())\n'
         '            && !h2h && job["shadow_probe"] != true {\n'),
        # g1491: the played action may be sampled from the decision root's visit counts.
        ('        let mut evidence = None;\n        let mut supported = false;\n',
         '        let (cotton_limit, cotton_develop, cotton_build, cotton_networks) = crate::cpu_eval::teacher_cotton_prepare(&view, &actual, turn_work.fast);\n'
         '        if let Some(owner) = &mut session { owner.set_teacher_cotton(&view.context, cotton_limit, cotton_develop, cotton_build, cotton_networks)?; }\n'
         '        let mut evidence = None;\n        let mut supported = false;\n        let mut explored = false;\n'),
        ('            supported = out.actions.first().is_some_and(|a| a.support >= 2);\n'
         '            out.action_ids\n'
         '                .first()\n'
         '                .and_then(|a| a.first())\n'
         '                .cloned()\n'
         '                .unwrap_or_else(|| actual.actions[0].clone())\n'
         '        } else if actual.actions.len() == 1 {\n',
         '            supported = out.actions.first().is_some_and(|a| a.support >= 2);\n'
         '            let planned = out.action_ids\n'
         '                .first()\n'
         '                .and_then(|a| a.first())\n'
         '                .cloned()\n'
         '                .unwrap_or_else(|| actual.actions[0].clone());\n'
         '            let (mut played, sampled) = crate::cpu_eval::teacher_explore(\n'
         '                planned,\n'
         '                evidence.as_ref().filter(|e| e.info == actual).map(|e| e.stats.count.as_slice()),\n'
         '                &actual,\n'
         '                &view,\n'
         '                turn_work.fast,\n'
         '                seed,\n'
         '                rows,\n'
         '            )?;\n'
         '            if !sampled && actual.actions.len() > 1 && crate::cpu_eval::teacher_tempered_opening(&view) {\n'
         '                // No visits at this root. Sample the frozen policy at the same temperature.\n'
         '                if peer.root_watch.as_ref() != Some(&actual) {\n'
         '                    peer.root_watch = Some(actual.clone());\n'
         '                    peer.root_stats = None;\n'
         '                }\n'
         '                let (stats, _) = peer.post_search_root_stats(&actual)?;\n'
         '                let logits: Vec<_> = stats.logits.iter().map(|x| x / 2.).collect();\n'
         '                let p = math::softmax(&logits)?;\n'
         '                played = draws.categorical(&actual.actions.iter().cloned().zip(p).collect::<Vec<_>>())?;\n'
         '            }\n'
         '            explored = sampled;\n'
         '            played\n'
         '        } else if actual.actions.len() == 1 {\n'),
        ('        state = ordinary_after(&state, &choice, &rail, &mut recorder)?;\n',
         '        state = ordinary_after(&state, &choice, &rail, &mut recorder)?;\n'
         '        crate::cpu_eval::teacher_action_commit(&view, selected, state.context().revision)?;\n'),
        ('"input_bytes":peer.bytes,"elapsed_ns":clock.now_ns(),"root_value_sources":root_value_sources},',
         '"input_bytes":peer.bytes,"elapsed_ns":clock.now_ns(),"root_value_sources":root_value_sources,\n'
         '            "cpu_inference":crate::cpu_eval::teacher_receipt()},'),
        # g9385 teacher waves: a CPU count search scores each root-distinct wave's leaves in one forward
        # (cpu_eval::teacher_wave_*). Each leaf is encoded as evaluate_inner encodes it; roots stay singletons.
        ('    fn evaluate_inner(&mut self, info: &Info<Key, String>) -> Result<Statistics> {\n',
         '    fn evaluate_wave(&mut self, infos: &[&Info<Key, String>]) -> Result<Vec<Statistics>> {\n'
         '        if infos.len() < 2 || !crate::cpu_eval::teacher_enabled() {\n'
         '            return infos.iter().map(|info| self.evaluate_inner(info)).collect();\n'
         '        }\n'
         '        check(self.clock.now_ns() < self.deadline, "evaluation deadline")?;\n'
         '        let width = infos.iter().map(|info| info.actions.len()).max().unwrap_or(0);\n'
         '        crate::cpu_eval::teacher_wave_start(width, infos.len())?;\n'
         '        for info in infos {\n'
         '            self.sequence += 1;\n'
         '            let start = Instant::now();\n'
         '            let view = info.key.information.observation.view.as_ref().ok_or("missing permitted view")?;\n'
         '            self.encoder.encode(view, &info.key.choices, &info.key.context, &mut || Ok(()))?;\n'
         '            let tensors = self.encoder.tensors().ok_or("missing tensors")?;\n'
         '            check(tensors.legal_mask.len() == info.actions.len(), "CPU wave legal width")?;\n'
         '            crate::cpu_eval::teacher_wave_push(tensors)?;\n'
         '            self.encoding_ns += start.elapsed().as_nanos() as u64;\n'
         '        }\n'
         '        let began = Instant::now();\n'
         '        let replies = crate::cpu_eval::teacher_wave_evaluate(self.search_value.as_ref())?;\n'
         '        self.wait_ns += began.elapsed().as_nanos() as u64;\n'
         '        self.requests += infos.len() as u64;\n'
         '        check(self.clock.now_ns() < self.deadline, "expired/cancelled CPU reply")?;\n'
         '        infos.iter().zip(replies).map(|(info, (logits, utility))| {\n'
         '            check(logits.len() == info.actions.len(), "CPU legal width differs")?;\n'
         '            let stats = Statistics::new(logits, utility)?;\n'
         '            if self.root_watch.as_ref() == Some(*info) { self.root_stats = Some(stats.clone()); }\n'
         '            Ok(stats)\n'
         '        }).collect()\n'
         '    }\n\n'
         '    fn evaluate_inner(&mut self, info: &Info<Key, String>) -> Result<Statistics> {\n'),
        ('        self.evaluate_inner(info)\n'
         '            .map_err(|e| search::invalid(e.to_string()))\n'
         '    }\n'
         '}\n',
         '        self.evaluate_inner(info)\n'
         '            .map_err(|e| search::invalid(e.to_string()))\n'
         '    }\n'
         '    fn evaluate_batch(&mut self, infos: &[&Info<Key, String>]) -> search::Result<Vec<Statistics>> {\n'
         '        self.evaluate_wave(infos)\n'
         '            .map_err(|e| search::invalid(e.to_string()))\n'
         '    }\n'
         '}\n'),
        ('            owner.enable_teacher_exports()?;\n',
         '            owner.enable_teacher_exports()?;\n'
         '            if let Some(policy) = crate::cpu_eval::teacher_batch_policy() { owner.set_teacher_batch(policy)?; }\n'),
    ),
}


def _normalized(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def overlay_files(root=SOURCE_ROOT):
    base = Path(root)/OVERLAY_DIR
    return [p for p in sorted(base.rglob('*'))
            if p.is_file() and 'target' not in p.relative_to(base).parts]


def fingerprint(root=SOURCE_ROOT):
    """Everything that decides the CPU binaries, beyond the sealed native core."""
    root = Path(root)
    names = sorted(['Cargo.toml', 'Cargo.lock', 'src/lib.rs', 'src/main.rs', 'src/teacher.rs', 'src/bin/teacher.rs',
                    'src/collection_wire.rs', 'src/ordinary_delta.rs', 'src/scoring.rs', 'core-overlay/teacher.rs'])
    from .lab_cotton_overlay import PATCHES as cotton_patches
    return digest(dict(contract=CONTRACT, patches=PATCHES, cotton_patches=cotton_patches,
        base={name: _normalized(root/'lab-native'/name) for name in names},
        overlay={p.relative_to(root/OVERLAY_DIR).as_posix(): _normalized(p) for p in overlay_files(root)},
        teacher_core={name: _normalized(root/'native'/name) for name in TEACHER_CORE_FILES},
        teacher_core_patches=TEACHER_CORE_PATCHES))


def apply_teacher_performance(directory, root=SOURCE_ROOT):
    """Add only the measured rules/search changes to the detached CPU teacher."""
    from .lab_contract import native_fingerprint
    directory, root = Path(directory).resolve(), Path(root).resolve()
    require(directory != root/'native', 'Teacher performance overlay requires a detached core')
    # A zero-insolvency teacher core carries an exact reward.rs patch; keep it on the faster file.
    zero_cost = b'post_transfer_reward_tests' in (directory/REWARD_FILE).read_bytes()
    for name in TEACHER_CORE_FILES:
        (directory/name).write_bytes((root/'native'/name).read_bytes().replace(b'\r\n', b'\n'))
    for name, changes in TEACHER_CORE_PATCHES.items():
        path = directory/name
        text = path.read_bytes().replace(b'\r\n', b'\n').decode('utf-8')
        for before, after in changes:
            require(text.count(before) == 1, 'Teacher core drift in '+name+': '+before[:60])
            text = text.replace(before, after)
        path.write_bytes(text.encode('utf-8'))
    if zero_cost:
        from .lab_reward_runtime import patch
        patch(directory)
    return native_fingerprint(directory)


def apply(directory, root=SOURCE_ROOT):
    """Copy the reviewed sources into ``directory`` and apply the exact patches."""
    directory = Path(directory).resolve()
    root = Path(root).resolve()
    require(directory != (root/'lab-native').resolve() and not directory.exists(),
            'CPU overlay requires a new detached build directory')
    shutil.copytree(root/'lab-native', directory, ignore=shutil.ignore_patterns('target'))
    for name, changes in PATCHES.items():
        path = directory/name
        text = path.read_bytes().replace(b'\r\n', b'\n').decode('utf-8')
        for before, after in changes:
            require(text.count(before) == 1, 'CPU overlay drift in '+name+': '+before[:60])
            text = text.replace(before, after)
        path.write_bytes(text.encode('utf-8'))
    shutil.copyfile(root/OVERLAY_DIR/'src/cpu_autoplay.rs', directory/'src/cpu_autoplay.rs')
    shutil.copyfile(root/OVERLAY_DIR/'src/cpu_capture.rs', directory/'src/cpu_capture.rs')
    shutil.copyfile(root/OVERLAY_DIR/'src/cpu_eval.rs', directory/'src/cpu_eval.rs')
    shutil.copyfile(root/OVERLAY_DIR/'src/cpu_cotton.rs', directory/'src/cpu_cotton.rs')
    shutil.copyfile(root/OVERLAY_DIR/'src/cpu_group.rs', directory/'src/cpu_group.rs')
    shutil.copyfile(root/OVERLAY_DIR/'Cargo.lock', directory/'Cargo.lock')
    return dict(contract=CONTRACT, source=fingerprint(root))
