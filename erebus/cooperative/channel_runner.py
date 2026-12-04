"""Replay frozen budget packets through seeded synthetic delivery conditions."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import time
import yaml
from ..runtime import path, new_run, sha256, write_json, environment
from ..data import NAMES
from .budget_runner import load_cache, validate_config as validate_budget, cases_for
from .runner import truth_for_selected
from .messages import Detection, encode, HEADER, RECORD
from .views import View
from .policies import METHODS, select_packet
from .replay import receive
from .fusion import as_json
from .evaluation import score_scene, summarize
from .channel import validate_profile, deliver


def validate_config(config):
    if not isinstance(config, dict) or set(config) != {'schema_version', 'split', 'profiles'} or config['schema_version'] != 1 or config['split'] != 'val':
        raise ValueError('Channel engineering runs require schema v1/validation only; test is sealed.')
    profiles = config['profiles']
    if not isinstance(profiles, list) or not profiles:
        raise ValueError('Channel profiles required.')
    for profile in profiles:
        validate_profile(profile)
    if len({p['name'] for p in profiles}) != len(profiles):
        raise ValueError('Duplicate channel profile names.')
    # Require named boundary controls; other profiles are explicit assumptions.
    named = {p['name']: p for p in profiles}
    if not {'ideal', 'total-loss', 'always-late'} <= set(named):
        raise ValueError('Ideal, total-loss and always-late controls required.')
    p = named['ideal']
    if p['loss_probability'] != 0 or p['delay_max_ms'] > p['deadline_ms']:
        raise ValueError('Ideal control must deliver everything by deadline.')
    if named['total-loss']['loss_probability'] != 1:
        raise ValueError('Total-loss control must lose every packet.')
    p = named['always-late']
    if p['loss_probability'] != 0 or p['delay_min_ms'] <= p['deadline_ms']:
        raise ValueError('Always-late control must arrive after deadline.')


def observations_for(cache):
    result = {}
    for scene in cache['scenes']:
        views = {a['view']['agent']: View(a['view']['agent'], a['view']['width'], a['view']['height'], tuple(a['view']['crop'])) for a in scene['agents']}
        local = {a['view']['agent']: [Detection(d['sender'], d['local_id'], d['class_id'], d['confidence'], tuple(d['box'])) for d in a['detections']] for a in scene['agents']}
        result[scene['sample']['id']] = {'frame': scene['frame_id'], 'views': views, 'local': local}
    return result


def load_budget(directory):
    """Validate all source packets against sender-local rules before reading GT."""
    directory = path(directory)
    record = json.loads((directory/'run.json').read_text())
    if record.get('command') != 'cooperative-budget' or record.get('status') != 'complete' or record.get('test_evaluated') is not False:
        raise ValueError('A completed validation budget run is required.')
    validate_budget(record['config'])
    for filename, key in [('metrics.json', 'metrics_sha256'), ('selections.jsonl', 'selection_sha256'), ('packets.bin', 'packets_sha256')]:
        if sha256(directory/filename) != record[key]:
            raise ValueError(f'Modified budget input: {filename}')
    report = json.loads((directory/'metrics.json').read_text())
    if report['split'] != 'val' or report['test_evaluated'] is not False or report['config'] != record['config']:
        raise ValueError('Budget metadata mismatch.')
    cache, origin, root, selected = load_cache(record['cache'])
    if sha256(path(record['cache'])) != record['observations_sha256'] or cache['provenance'] != record['origin_provenance']:
        raise ValueError('Budget/cache provenance mismatch.')
    observations = observations_for(cache)
    cases = cases_for(record['config'])
    if list(report['cases']) != sorted(c['id'] for c in cases):
        raise ValueError('Unexpected budget cases.')
    rows = [json.loads(line) for line in (directory/'selections.jsonl').read_text().splitlines()]
    expected = [(case, sample_id, receiver) for case in cases for sample_id in observations for receiver in range(3)]
    if len(rows) != len(expected):
        raise ValueError('Missing/extra budget trials.')
    blob = (directory/'packets.bin').read_bytes()
    cursor = 0
    traffic = defaultdict(int)
    for row, (case, sample_id, receiver) in zip(rows, expected):
        if (row['case'], row['sample_id'], row['receiver']) != (case['id'], sample_id, receiver):
            raise ValueError('Unexpected trial context/order.')
        if len(row['links']) != 2 or [l['sender'] for l in row['links']] != [s for s in range(3) if s != receiver]:
            raise ValueError('Unexpected link set.')
        obs = observations[sample_id]
        for link in row['links']:
            sender = link['sender']; own = obs['local'][sender]; method = case['method']
            if method in METHODS:
                packet, selection = select_packet(obs['frame'], obs['views'][sender], receiver, own, case['budget'], method,
                    seed=case['seed'] or 0, candidate_min_conf=origin['config']['report_conf'], diversity_weight=record['config']['diversity_weight'])
                if any(link.get(k) != v for k, v in selection.items()):
                    raise ValueError('Policy choice differs from frozen sender-local rule.')
            else:
                chosen = [] if method == 'none' else [d for d in own if method == 'unrestricted' or d.confidence >= origin['config']['report_conf']]
                packet = encode(obs['frame'], obs['views'][sender], receiver, chosen) if chosen or method == 'unrestricted' else None
                if link['selected_ids'] != [d.local_id for d in chosen]:
                    raise ValueError('Invalid reference selection.')
            n = len(packet) if packet is not None else 0
            if link['receiver'] != receiver or link['budget'] != case['budget'] or link['length'] != n or link['offset'] != (cursor if n else None):
                raise ValueError('Invalid packet offset/length/context.')
            if n and blob[cursor:cursor+n] != packet:
                raise ValueError('Payload differs from sender observations.')
            cursor += n; traffic[case['id']] += n
    if cursor != len(blob) or any(traffic[c['id']] != report['cases'][c['id']]['communication']['attempted_bytes'] for c in cases):
        raise ValueError('Budget traffic does not reconcile.')
    return record, report, root, selected, observations, rows, blob


def fused_digest(fused):
    return hashlib.sha256(json.dumps(as_json(fused), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def run(args):
    config = yaml.safe_load(path(args.config).read_text()); validate_config(config)
    source, prior, root, selected, observations, rows, blob = load_budget(args.budget_run)
    settings = json.loads((path(source['cache']).parent/'run.json').read_text())['config']
    output = new_run(args.output); started = time.perf_counter()
    record = {'command': 'cooperative-channel', 'status': 'running', 'split': 'val', 'test_evaluated': False,
              'config': config, 'budget_run': str(path(args.budget_run)), 'cache': source['cache'],
              'input_sha256': {name: sha256(path(args.budget_run)/name) for name in ('run.json', 'metrics.json', 'selections.jsonl', 'packets.bin')},
              'observations_sha256': source['observations_sha256'], 'origin_provenance': source['origin_provenance'],
              'environment': environment(), 'source_sha256': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}}
    write_json(output/'run.json', record)
    write_json(output/'contract.json', {'config': config,
        'scope': 'Synthetic independent unicast packet erasure and inclusive-uniform integer delay; application bytes only. No modem calibration, queues, retries, ACKs, energy or world motion.',
        'clock': 'Single frame, all sends tick_ms=0/sequence=0. Arrival<=deadline usable, later arrivals discarded; local observations always available.',
        'coupling': 'SHA256 seed context: channel seed/sample/sender/receiver; excludes policy/budget/payload. Same latent loss/delay draws across policies and profiles with common seeds.',
        'accounting': 'attempted=lost+late+delivered_by_deadline; arrived=late+delivered_by_deadline. delivered_by_deadline alone reaches fusion. Empty links are not sent, not losses.',
        'labels': 'Frozen budget choices validated without candidate GT. Delivery events frozen before evaluator labels are opened.',
        'replication': '45 source cases retained. Five paired channel seeds for loss/delay/combined, one per boundary control. Policy shuffles and channel seeds are separate factors; receiver roles correlated.',
        'metric': 'Validation fixed confidence/IoU counts from original replay; no AP or final-test evaluation.'})
    try:
        variants = []
        # Freeze delivery outcomes before opening evaluator labels. No payload copies.
        with (output/'delivery.jsonl').open('w') as journal:
            for profile in config['profiles']:
                for seed in profile['seeds']:
                    for case in cases_for(source['config']):
                        vid = len(variants)
                        variants.append({'id': vid, 'profile': profile['name'], 'channel_seed': seed, 'case': case['id']})
                        for row in rows:
                            if row['case'] != case['id']: continue
                            events = [{'sender': link['sender'], 'offset': link['offset'], 'length': link['length'],
                                       **deliver(profile, seed, row['sample_id'], link['sender'], row['receiver'], link['length'])} for link in row['links']]
                            journal.write(json.dumps({'variant': vid, 'case': case['id'], 'sample_id': row['sample_id'], 'receiver': row['receiver'], 'links': events}, separators=(',', ':'))+'\n')
        record['delivery_sha256'] = sha256(output/'delivery.jsonl')
        truth = truth_for_selected(root, selected)
        checks = {'ideal_matches_budget': True, 'total_loss_equals_local': True, 'always_late_equals_local': True,
                  'zero_budget_equals_local': True, 'attempted_bytes_unchanged': True, 'byte_conservation': True,
                  'only_on_time_packets_fused': True, 'delivery_frozen_before_truth': True}
        results = {}; active = None; scores = None; totals = None
        def finish():
            if active is None: return
            variant = variants[active]; case = prior['cases'][variant['case']]
            if totals['attempted_bytes'] != case['communication']['attempted_bytes']:
                raise AssertionError('Channel changed attempted traffic.')
            if totals['attempted_bytes'] != totals['lost_bytes']+totals['late_bytes']+totals['delivered_by_deadline_bytes']:
                raise AssertionError('Byte conservation failed.')
            totals['arrived_bytes'] = totals['late_bytes']+totals['delivered_by_deadline_bytes']
            result = {**variant, 'method': case['method'], 'budget': case['budget'], 'policy_seed': case['seed'],
                      'communication': totals, **{scope: summarize(scores[scope], NAMES) for scope in ('full', 'overlap')}}
            for scope in ('full', 'overlap'):
                if variant['profile'] == 'ideal' and result[scope] != case[scope]:
                    raise AssertionError('Ideal delivery changed baseline counts.')
                if (variant['profile'] in ('total-loss', 'always-late') or case['budget'] == 0 or case['method'] == 'none') and result[scope] != prior['cases']['none'][scope]:
                    raise AssertionError('Undelivered observations reached evaluation.')
            results[str(active)] = result
        with (output/'delivery.jsonl').open() as journal, (output/'replay.jsonl').open('w') as replay:
            for line in journal:
                row = json.loads(line)
                if row['variant'] != active:
                    finish(); active = row['variant']; scores = {'full': [], 'overlap': []}
                    totals = {'attempted_bytes': 0, 'lost_bytes': 0, 'late_bytes': 0, 'delivered_by_deadline_bytes': 0,
                              'attempted_packets': 0, 'lost_packets': 0, 'late_packets': 0, 'on_time_packets': 0, 'not_sent_links': 0, 'receiver_trials': 0}
                    if variants[active]['case'] == 'none': print(f"Replaying {variants[active]['profile']} seed={variants[active]['channel_seed']}", flush=True)
                obs = observations[row['sample_id']]; receiver = row['receiver']; packets = []
                for link in row['links']:
                    n = link['length']; status = link['status']
                    totals['attempted_bytes'] += n; totals['attempted_packets'] += int(n > 0)
                    if status == 'not_sent': totals['not_sent_links'] += 1
                    else:
                        totals[{'lost': 'lost_bytes', 'late': 'late_bytes', 'on_time': 'delivered_by_deadline_bytes'}[status]] += n
                        totals[status+'_packets'] += 1
                    if status == 'on_time': packets.append(blob[link['offset']:link['offset']+n])
                totals['receiver_trials'] += 1
                fused = receive(obs['frame'], receiver, obs['views'], obs['local'][receiver], packets, settings['fusion_iou'])
                if not packets and fused_digest(fused) != fused_digest(receive(obs['frame'], receiver, obs['views'], obs['local'][receiver], [], settings['fusion_iou'])):
                    raise AssertionError('Empty delivery must match local-only fusion.')
                for scope in ('full', 'overlap'):
                    scores[scope].append(score_scene(fused, truth[row['sample_id']], list(obs['views'].values()), settings['report_conf'], settings['match_iou'], settings['min_visible_fraction'], overlap=scope == 'overlap'))
                replay.write(json.dumps({'variant': active, 'case': row['case'], 'sample_id': row['sample_id'], 'receiver': receiver, 'fused_sha256': fused_digest(fused)}, separators=(',', ':'))+'\n')
            finish()
        report = {'engineering_only': True, 'synthetic_channel': True, 'split': 'val', 'test_evaluated': False,
                  'scenes': len(selected), 'receiver_trials_per_variant': 3*len(selected), 'config': config, 'checks': checks, 'variants': results}
        write_json(output/'metrics.json', report)
        record.update(status='complete', elapsed_seconds=time.perf_counter()-started,
                      metrics_sha256=sha256(output/'metrics.json'), replay_sha256=sha256(output/'replay.jsonl'))
        return {'output': str(output), 'status': 'complete', 'variants': len(results), 'checks': checks}
    except Exception as exc:
        record.update(status='failed', error=str(exc)); raise
    finally:
        write_json(output/'run.json', record)
