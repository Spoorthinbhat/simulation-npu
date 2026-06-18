#!/usr/bin/env python3
import numpy as np
from simulator.ops.attention import generate_attention_schedule

Q = np.random.randn(4, 8)
K = np.random.randn(4, 8)
V = np.random.randn(4, 8)

sched = generate_attention_schedule(Q, K, V, 8)
sv_cycles = [s for s in sched if s.get('attention_phase') == 'SV']
compute_cycles = [s for s in sv_cycles if s.get('phase') == 'compute']

print(f'SV compute cycles: {len(compute_cycles)}')
for i, s in enumerate(compute_cycles[:2]):
    print(f'Compute {i+1}: {s.get("description")}')
    print(f'  k_step: {s.get("k_step")}')
    print(f'  PE instructions: {len(s.get("pe_instructions", {}))}')
    if s.get('pe_instructions'):
        first_pe_key = list(s['pe_instructions'].keys())[0]
        first_pe_val = s['pe_instructions'][first_pe_key]
        print(f'  Sample PE: {first_pe_key} -> {first_pe_val}')
