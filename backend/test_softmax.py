from simulator.ops.attention import generate_attention_schedule
import numpy as np

# Create sample Q, K, V matrices
Q = np.array([[0.5, 0.2, 0.8, 0.1],
              [0.3, 0.6, 0.4, 0.9],
              [0.7, 0.1, 0.5, 0.3],
              [0.2, 0.8, 0.2, 0.6]], dtype=np.float32)

K = np.array([[0.4, 0.5, 0.2, 0.7],
              [0.6, 0.3, 0.8, 0.1],
              [0.1, 0.7, 0.4, 0.5],
              [0.9, 0.2, 0.6, 0.3]], dtype=np.float32)

V = np.array([[0.3, 0.4, 0.5, 0.6],
              [0.7, 0.8, 0.9, 1.0],
              [0.1, 0.2, 0.3, 0.4],
              [0.5, 0.6, 0.7, 0.8]], dtype=np.float32)

schedule = generate_attention_schedule(Q, K, V, grid_size=8)

# Check softmax cycles
softmax_cycles = [i for i, cycle in enumerate(schedule) if cycle.get('attention_phase') == 'softmax']
print(f'Found {len(softmax_cycles)} softmax cycles')

# Show first 8 softmax cycles with substeps
for i in range(min(8, len(softmax_cycles))):
    cycle_idx = softmax_cycles[i]
    cycle = schedule[cycle_idx]
    print(f'Cycle {cycle_idx}: Row {cycle.get("softmax_row")}, Substep {cycle.get("softmax_substep")}')
