"""B04.5 lifecycle kept outside ordinary replay, PPO and the ordinary PPG pass."""
import copy
import json
import math
import time
from collections import defaultdict

import numpy as np

from brass_ai.learning.contracts import digest, require
from .search_value_config import validate
from .search_value_rows import ValueBuffer, complete_admitted_game, complete_game
from .search_value_schedule import HELDOUT_ITERATIONS, dedicated_holdout
from .search_value_training import Companion, StageMachine, clustered_gate, predict_rows, guarded_pass


def label_snapshot(ages):
    """Detach JSON labels once at publication, rejecting nonfinite values."""
    return json.loads(json.dumps(ages, allow_nan=False, separators=(',', ':')))


class SearchValuePhase:
    def __init__(self, directory, model, options, reward_id, *, saved=None, startup='immediate', trainable=True, pending_files=(), pending_directory=None, defer_install=False,
                 revision=None, rebuild=None):
        self.options = copy.deepcopy(validate(options))
        self.model, self.reward_id = model, reward_id
        # g3270: a 16-iteration training buffer and a rotating 32-game held-out set (dedicated schedule only).
        self.revision = copy.deepcopy(revision)
        require(revision is None or dedicated_holdout(options), 'The rotating search-value held-out set needs the dedicated schedule')
        # g4138: only games collected from origin_generation on train the head, after required_ages such ages.
        self.rebuild = copy.deepcopy(rebuild)
        require(rebuild is None or (revision is not None and rebuild['required_ages'] == 8 and
                                    type(rebuild['origin_generation']) is int), 'Invalid search-value training rebuild')
        saved = saved or {}
        self.machine = StageMachine(saved=saved.get('stage'), startup=startup,options=options)
        if options['stage'] == 'off': self.machine.manual('off')
        self.companion = (Companion(model, saved=saved.get('companion'), hidden=self.options['head']['hidden'])
                          if (trainable and options['stage'] != 'off' and not defer_install) or hasattr(model,'search_value_head') else None)
        self.trainable=trainable
        self.buffer = ValueBuffer(directory, reward_id, receipts=saved.get('buffer', {}).get('receipts', ()),
                                  retired=saved.get('buffer', {}).get('retired', ()),pending_files=pending_files,pending_directory=pending_directory,
                                  heldout_iterations=HELDOUT_ITERATIONS if dedicated_holdout(options) else 8,
                                  train_iterations=revision['buffer_iterations'] if revision is not None else 8)
        # Revised return fitting uses validated numeric value rows directly.
        # Policy staleness still belongs to TeacherTerm; duplicating its full
        # label views here both starved the head and inflated checkpoints.
        self.label_ages = [] if 'schedule' in options else copy.deepcopy(saved.get('label_ages', []))
        self.report = {}
        self.scoring_maps = False  # g3423 search-aux: keep each table's era-end scoring maps on its shard

    def ensure_companion(self):
        if self.companion is None and self.trainable and self.options['stage']!='off':
            self.companion=Companion(self.model,hidden=self.options['head']['hidden'])

    def admit(self, results, jobs, generation, *, post_spent=0., value_verifier=None):
        import time
        began = time.monotonic()
        by_id = {r['job_id']: r for r in results}
        require(len(by_id) == len(results) == len(jobs) and
                set(by_id) == {j['expected']['job_id'] for j in jobs}, 'Missing/duplicate value table')
        spent = post_spent if isinstance(post_spent,dict) else {key:post_spent for key in by_id}
        require(set(spent)==set(by_id) and all(type(v) in (float,int) and math.isfinite(v) and v>=0
                for v in spent.values()), 'Invalid per-table post-search accounting')
        counts = defaultdict(int)
        timings, labels = {}, []
        reused_roots = 0; maps = 0; extra_counts = defaultdict(int)
        self.report.update(rows=counts,value_admission_per_table_seconds=timings)
        # g12002: this iteration's tables only. The report lives as long as the trainer process, so the dict kept every
        # table since the process started (54,000 at g12001: 20.6 of the report's 31.3 MB, deep-copied every iteration).
        # teacher_vp reads each report's own tables, and only for reports without collection.vp.
        self.report.pop('vp_payments_per_table', None)
        for job in jobs:
            table_began = time.monotonic()
            result = by_id[job['expected']['job_id']]
            live = value_verifier is not None and value_verifier.take_value_rows(result, job)
            complete = complete_admitted_game if live else complete_game
            rows = complete(result['value_rows'], result['result'], result['final_spent'], job,
                            lam=self.machine.state['lam'] or 1.)
            if live:reused_roots += len(rows)
            if (job.get('teacher_revision') or {}).get('search_rows') is not None:
                # g3471: the table's extra decision states, checked against its roots, with their own targets.
                from .search_rows import complete as complete_extras, validate as validate_extras
                require(result.get('search_rows') is not None, 'A search-rows table lacks its extra rows')
                extras = validate_extras(result['search_rows'], rows, job)
                rows = rows + complete_extras(rows, extras, result['result'], result['final_spent'], job['search']['reward'],
                                              self.machine.state['lam'] or 1.)
                extra_counts['second'] += sum(r['kind'] == 'second' for r in extras)
                extra_counts['sampled'] += sum(r['kind'] == 'sampled' for r in extras)
            if rows[0].get('vp_payments'):
                self.report.setdefault('vp_payments_per_table',{})[job['expected']['game_id']]=rows[0]['vp_payments']
            # Keep the final utility so all eight ages can be retargeted exactly
            # once lambda is selected. No targets are inferred from policy labels.
            from brass_ai.learning.reward import terminal_utility
            terminal = terminal_utility(result['result'],job['search']['reward']).tolist()
            for row in rows: row['terminal_utility'] = terminal
            if self.scoring_maps and result.get('scoring') is not None:
                # g3423: the finish message's era-end maps, audited against this table's result, sealed and
                # kept once on its first root, so the table can still train after it leaves the held-out set.
                from .search_auxiliary import FIELD, table_envelope
                rows[0][FIELD] = table_envelope(result['scoring'], result['result'], job)
                maps += 1
            # Seal each complete table independently. Charging the entire batch
            # to every final turn makes identical work fail as lane count grows.
            self.buffer.publish(generation,job['split'],rows,game_id=job['expected']['game_id'])
            if job['split'] == 'train' and 'schedule' not in self.options: labels.extend(copy.deepcopy(result['rows']))
            counts[job['split']] += len(rows)
            elapsed = time.monotonic()-table_began
            timings[job['expected']['job_id']] = elapsed
            # Keep attribution and finite accounting, without a per-turn
            # deadline on independently checked label/shard publication.
        self.label_ages = [a for a in self.label_ages if 0 <= generation-a['generation'] < 8 and a['reward_id'] == self.reward_id]
        if 'schedule' not in self.options:
            self.label_ages.append(dict(generation=generation,reward_id=self.reward_id,rows=labels))
        self.report['rows'] = dict(counts)
        self.report['value_admission_seconds'] = time.monotonic()-began
        self.report['live_root_checks_reused'] = reused_roots
        if self.scoring_maps: self.report['scoring_maps'] = dict(tables=len(jobs), with_maps=maps)
        if extra_counts: self.report['extra_rows'] = dict(extra_counts)  # g3471 search rows admitted this iteration
        self.report['value_admission_per_table_seconds'] = timings
        self.report['verification_limit_seconds'] = None

    def stale_ages(self, generation):
        """Same per-age KL rule as the label buffer, including value ages 4–7."""
        from .teacher_labels import LabelRow
        from .encoding import PreparedEncoder
        from .teacher_term import policy_logits, kl, softmax
        stale, report = [], {}
        encoder = PreparedEncoder()
        for age in self.label_ages:
            rows = [LabelRow(r,encoder.encode(r['view'],r['choices'],[0.]*4,[0.]*8)) for r in age['rows']]
            if not rows:
                stale.append(generation-age['generation']); continue
            logits = policy_logits(self.model,rows)
            improve = np.mean([kl(r.label['target'],softmax(r.label['logits'])) for r in rows])
            drift = np.mean([kl(softmax(r.label['logits']),softmax(v)) for r,v in zip(rows,logits,strict=True)])
            n = generation-age['generation']
            if drift > improve: stale.append(n)
            report[str(n)] = dict(improvement=float(improve),drift=float(drift),skipped=n in stale)
        self.report['staleness'] = report
        return stale

    def _targets(self, rows):
        # g3471: a table's extra rows (search_rows) bootstrap at their turn's next root; the roots are unchanged.
        from .search_rows import turn_targets
        lam = self.machine.state['lam'] or 1.
        groups = defaultdict(list)
        for row in rows: groups[row['game_id']].append(row)
        result = []
        for game in groups.values(): result.extend(turn_targets(game, lam))
        return result

    def after_ppg(self, generation, *, mode, ordinary=None, h2h=None, annealing=False, guarded=None):
        require(mode in ('off','shadow','on'), 'Invalid search phase mode')
        if mode != 'on' or self.options['stage']=='off':
            return dict(updated=False,reason='Search value off/shadow; no training')
        self.ensure_companion()
        if 'schedule' in self.options:return self._scheduled_after_ppg(generation,guarded=guarded)
        self.report.pop('update',None)
        state = self.machine.state
        heldout = self.buffer.rows(generation,'heldout')
        train = self._targets(self.buffer.rows(generation,'train',stale_ages=self.stale_ages(generation)))
        if train and state['g0_passed'] and not annealing:
            if state['scale'] > 0:
                require(guarded is not None, 'Trunk pass requires ordinary PPG probes and optimizer')
                self.report['update'] = guarded_pass(self.companion,train,self._targets(heldout),scale=state['scale'],**guarded)
            else:
                self.report['update'] = self.companion.head_only(train,generation=generation)
        main, delta = predict_rows(self.model,heldout)
        gate = clustered_gate(heldout,main,delta,seed=generation,use_root=not state['g0_passed'])
        if gate['full_window'] and state['lam'] is None:
            # On an unbiased final-outcome objective, lambda=1 is the exact
            # candidate target. Report every error, including this zero minimum.
            errors = {}
            for lam in (.5,.8,.95,1.):
                state['lam'] = lam
                candidate = self._targets(heldout)
                errors[str(lam)] = float(np.mean([(np.asarray(r['target'])-r['u'])**2 for r in candidate]))
            state['lam'] = None
            self.machine.choose_lambda(min((.5,.8,.95,1.),key=lambda x:errors[str(x)]))
            self.report['lambda_selection'] = errors
        self.report.update(gate=gate,stage=self.machine.advance(generation,gate,ordinary=ordinary,h2h=h2h,annealing=annealing),
            delta=dict(mean=float(np.abs(delta).mean()) if len(delta) else None,p90=float(np.quantile(np.abs(delta),.9)) if len(delta) else None))
        self.report['updated'] = bool(self.report.get('update',{}).get('steps') or
                                      any(i['accepted'] for i in self.report.get('update',{}).get('intervals',[])))
        return copy.deepcopy(self.report)

    def paused(self, generation):
        """g4475: the head's training is paused. No pass, no predictions and no stage advance; the shards outside
        their windows still retire exactly as `buffer.rows` would retire them, and the era heads read the rest."""
        began = time.perf_counter()
        for key in ('update', 'validation', 'extra_validation', 'gate', 'heldout_rotation', 'retention_holdout',
                    'buffer_rebuild', 'lambda_selection', 'delta', 'stage_guard_rollback'):
            self.report.pop(key, None)
        retired = self.buffer.retire(generation)
        counts = dict.fromkeys(('train', 'heldout'), 0)
        for receipt in self.buffer.receipts: counts[receipt['split']] += 1
        self.report.update(updated=False, paused=dict(contract='search-value-head-paused/1.0.0', generation=generation,
            reason='g4475 teacher training revision: the search-value head does not train; its stage, head and Adam are kept',
            retired_shards=retired, shards=counts),
            stage=copy.deepcopy(self.machine.state), training_scale=0.)
        self.report['timings'] = dict(total_seconds=time.perf_counter() - began)
        return copy.deepcopy(self.report)

    def trunk_scale(self):
        if 'schedule' in self.options:
            from .search_value_schedule import trunk_scale
            return trunk_scale(self.machine.state)
        return self.machine.state['scale']

    def _scheduled_after_ppg(self,generation,*,guarded):
        from .search_value_schedule import diagnostics
        from .search_value_training import unconditional_pass
        began=time.perf_counter()
        if self.machine.state['lam'] is None:self.machine.choose_lambda(1.)
        # No policy-drift filter or validation gate on residual return fitting.
        # In particular current-G data must remain usable after its PPO update.
        buffered=self.buffer.rows(generation,'train')
        scale=self.trunk_scale();self.report.pop('update',None)
        rebuild=self.machine.state.get('buffer_rebuild')
        paused=False
        if rebuild is not None and rebuild['ready_generation'] is None:
            require(rebuild['required_ages']==8 and generation>=rebuild['origin_generation'], 'Invalid return-buffer rebuild')
            ages=sorted({r['generation'] for r in buffered if r['generation']>=rebuild['origin_generation']})
            paused=ages!=list(range(generation-7,generation+1))
            if not paused:rebuild['ready_generation']=generation
            self.report['buffer_rebuild']=dict(rebuild,fresh_ages=len(ages),paused=paused)
        validation = None
        dedicated = dedicated_holdout(self.options)
        heldout = self.buffer.rows(generation, 'heldout') if dedicated else None
        from .search_value_schedule import stage_a_holdout
        holdout_a = self.machine.state['stage']=='A' and stage_a_holdout(self.options)
        gated = scale > 0 or holdout_a
        waiting = False
        rotation = None
        if dedicated and self.revision is not None:
            # g3270: the latest 32 held-out games validate; a game leaving them trains until age 16.
            from .search_value_retention import rotating_holdout
            rotation = rotating_holdout(heldout, generation, games=self.revision['heldout_games'],
                                        minimum=self.revision['heldout_minimum'], train_window=self.buffer.windows['train'])
            buffered = buffered + rotation[1]
            self.report['heldout_rotation'] = dict(rotation[2], buffer_iterations=self.buffer.windows['train'],
                                                   train_rows=len(buffered))
        if self.rebuild is not None:
            # g4138: the short search changed and every return bootstraps from its roots' values, so only games
            # collected from adoption on train the head (rotated held-out games included); it waits for eight ages.
            origin = self.rebuild['origin_generation']
            fresh = [r for r in buffered if r['generation'] >= origin]
            ages = sorted({r['generation'] for r in fresh})
            waiting_ages = len(ages) < self.rebuild['required_ages']
            self.report['buffer_rebuild'] = dict(self.rebuild, scope='games-collected-from-origin', fresh_ages=len(ages),
                                                 kept_rows=len(fresh), excluded_rows=len(buffered) - len(fresh),
                                                 paused=waiting_ages)
            buffered = fresh; paused = paused or waiting_ages
        if gated and dedicated:
            if rotation is not None:
                validation, self.report['retention_holdout'] = rotation[0], rotation[2]
            else:
                from .search_value_retention import recent_holdout
                validation, self.report['retention_holdout'] = recent_holdout(heldout, generation)
            waiting = not validation
        # A gated pass cannot run until its independent validation panel is complete.
        train = [] if paused or waiting else self._targets(buffered)
        if train and gated and not dedicated:
            from .search_value_retention import reserve_games
            train,validation,self.report['retention_holdout']=reserve_games(train,generation,self.companion.seed)
        prepared=time.perf_counter()
        epoch_limit={'one_epoch':True} if self.options.get('max_epochs')==1 else {}
        if paused:self.report['update']=dict(steps=0,reason='Rebuilding eight fresh return-buffer ages; stage counter paused')
        elif waiting:self.report['update']=dict(steps=0,reason='Need 16 dedicated held-out games in the last 20 collections; stage counter paused')
        elif train:
            if scale>0:
                if guarded is not None:
                    self.report['update']=unconditional_pass(self.companion,train,scale=scale,heldout=validation,
                        intervals=self.options['trunk']['intervals'],**epoch_limit,**guarded)
                else:self.report['update']=dict(steps=0,reason='No ordinary PPG probe; trunk update deferred')
            elif holdout_a:
                self.report['update']=self.companion.head_only_heldout(train,validation,generation=generation,
                    intervals=self.options['trunk']['intervals'],interval_steps=self.options['trunk']['interval_steps'],
                    **epoch_limit)
            else:self.report['update']=self.companion.head_only(train,generation=generation,
                steps=self.options['steps_per_iteration'],**epoch_limit)
        else:self.report['update']=dict(steps=0,reason='No admitted training value rows')
        updated=time.perf_counter()
        # Never reuse an older validation as this iteration's observation.
        if heldout is None:heldout=self.buffer.rows(generation,'heldout')
        from .search_rows import kind
        current=[r for r in heldout if r['generation']==generation]
        extras=[r for r in current if kind(r)!='turn']; current=[r for r in current if kind(r)=='turn']
        main,delta=predict_rows(self.model,current) if current else ([],[])
        diagnostic=diagnostics(current,np.asarray(main),np.asarray(delta))
        if extras:
            # g3471: the same check on this iteration's held-out extra rows, by kind (monitoring only).
            main_x,delta_x=predict_rows(self.model,extras);u=np.asarray([r['u'] for r in extras])
            report={}
            for name in ('second','sampled'):
                chosen=np.flatnonzero([kind(r)==name for r in extras])
                if len(chosen):
                    report[name]=dict(rows=int(len(chosen)),main_mse=float(np.mean((main_x[chosen]-u[chosen])**2)),
                                      corrected_mse=float(np.mean((main_x[chosen]+delta_x[chosen]-u[chosen])**2)))
            self.report['extra_validation']=report
        self.report.update(validation=diagnostic,stage=self.machine.advance(generation,diagnostic,pause=paused or waiting),
            updated=bool(self.report['update'].get('steps')),training_scale=scale,
            delta=dict(mean=float(np.abs(delta).mean()) if len(delta) else None,
                p90=float(np.quantile(np.abs(delta),.9)) if len(delta) else None))
        self.report['timings']=dict(value_read_and_target_seconds=prepared-began,update_seconds=updated-prepared,
            validation_seconds=time.perf_counter()-updated,total_seconds=time.perf_counter()-began)
        return copy.deepcopy(self.report)

    def payload(self):
        # Live labels may be FrozenDict/FrozenList. deepcopy deliberately shares
        # those objects; their pickle reducers require constructor globals that
        # the strict weights-only loader rejects. Persist only plain JSON trees,
        # stripping process-local admission identity without changing row values.
        # Keep this conversion at checkpoint publication, outside search/sealing.
        labels = label_snapshot(self.label_ages)
        return dict(stage=copy.deepcopy(self.machine.state),companion=self.companion.snapshot() if self.companion else None,
                    buffer=self.buffer.payload(),label_ages=labels)

    def job_state(self):
        """Small committed scheduling state; Adam stays in the checkpoint only."""
        return copy.deepcopy(self.machine.state)
