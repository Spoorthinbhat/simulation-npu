#!/usr/bin/env python3
import numpy as np
from simulator.ops.attention import generate_attention_schedule

Q = np.random.randn(4, 8)
K = np.random.randn(4, 8)
V = np.random.randn(4, 8)

sched = generate_attention_schedule(Q, K, V, 8)
sv_cycles = [s for s in sched if s.get('attention_phase') == 'SV']

print(f'Total SV cycles: {len(sv_cycles)}')
print('First 5 SV cycles:')
for i, s in enumerate(sv_cycles[:5]):
    print(f'  {i+1}: {s.get("description")[:80]}...')
    if 'pe_instructions' in s:
        print(f'    PE instructions: {len(s["pe_instructions"])} entries')
        # Show first PE instruction as sample
        first_pe = next(iter(s['pe_instructions'].items()))
        print(f'    Sample PE: {first_pe}')
