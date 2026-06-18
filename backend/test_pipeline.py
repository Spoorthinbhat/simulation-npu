#!/usr/bin/env python3
import numpy as np
from simulator.ops.attention import generate_attention_schedule

Q = np.random.randn(4, 8)
K = np.random.randn(4, 8)
V = np.random.randn(4, 8)

sched = generate_attention_schedule(Q, K, V, 8)
softmax_cycles = [s for s in sched if s.get('attention_phase') == 'softmax']

print(f'Total softmax cycles: {len(softmax_cycles)}')
print('\nSoftmax Pipeline Cycles:')
for s in softmax_cycles:
    print(f"Cycle {s.get('softmax_cycle')}: Row {s.get('softmax_row')} Step {s.get('softmax_substep')} - {s.get('description')}")
