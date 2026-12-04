"""Synthetic independent unicast delivery; no modem or temporal-world model."""
import hashlib
import json
import math
import random


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def validate_profile(profile):
    keys = {'name', 'loss_probability', 'delay_min_ms', 'delay_max_ms', 'deadline_ms', 'seeds'}
    if not isinstance(profile, dict) or set(profile) != keys:
        raise ValueError('Unexpected channel profile fields.')
    if not isinstance(profile['name'], str) or not profile['name']:
        raise ValueError('Profile requires a name.')
    probability = profile['loss_probability']
    if isinstance(probability, bool) or not isinstance(probability, (float, int)) or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('Loss probability must be finite and in [0,1].')
    for key in ('delay_min_ms', 'delay_max_ms', 'deadline_ms'):
        if not integer(profile[key]) or not 0 <= profile[key] <= 2**32-1:
            raise ValueError('Delays/deadline must be nonnegative uint32 milliseconds.')
    if profile['delay_min_ms'] > profile['delay_max_ms']:
        raise ValueError('Reversed delay bounds.')
    seeds = profile['seeds']
    if not isinstance(seeds, list) or not seeds or any(not integer(s) for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Distinct integer channel seeds required.')


def deliver(profile, seed, sample_id, sender, receiver, length):
    """One send at t=0; arrival==deadline is usable, later arrivals discarded.

    Policy, budget, packet contents and iteration order do not enter the seed.
    The first draw tests loss; the second independently draws integer delay.
    """
    validate_profile(profile)
    if not integer(seed) or seed not in profile['seeds']:
        raise ValueError('Unexpected channel seed.')
    if not isinstance(sample_id, str) or not sample_id or sender not in (0, 1, 2) or receiver not in (0, 1, 2) or sender == receiver:
        raise ValueError('Invalid link context.')
    if not integer(length) or length < 0:
        raise ValueError('Packet length must be nonnegative integer.')
    key = json.dumps(['erebus-channel-v1', seed, sample_id, sender, receiver], separators=(',', ':'))
    rng = random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest(), 'big'))
    loss_draw = rng.random()
    delay = rng.randint(profile['delay_min_ms'], profile['delay_max_ms'])
    if length == 0:
        return {'status': 'not_sent', 'arrival_ms': None}
    if loss_draw < profile['loss_probability']:
        return {'status': 'lost', 'arrival_ms': None}
    return {'status': 'on_time' if delay <= profile['deadline_ms'] else 'late', 'arrival_ms': delay}
