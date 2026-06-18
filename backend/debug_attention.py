from simulator.ops.attention import generate_attention_schedule
import numpy as np
import json
import sys

# Fix encoding for Windows
sys.stdout.reconfigure(encoding='utf-8')

# Create sample Q, K, V matrices (4x4)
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

print("=" * 80)
print("ATTENTION SCHEDULE - CYCLES 11-14")
print("=" * 80)

# Print cycles 11-14
for i, cycle in enumerate(schedule):
    if 10 <= i <= 13:
        print(f'\n{"=" * 80}')
        print(f'CYCLE {i} (Cycle {i+1})')
        print(f'{"=" * 80}')
        print(f'Phase: {cycle.get("phase")}')
        print(f'Attention Phase: {cycle.get("attention_phase")}')
        desc = cycle.get("description", "")
        # Clean up unicode characters
        desc = desc.replace("→", "->").replace("×", "x")
        print(f'Description: {desc}')
        print(f'k_step: {cycle.get("k_step")}')
        print(f'Action Type: {cycle.get("action_type")}')
        
        if cycle.get('pe_instructions'):
            print(f'\nPE Instructions (first 4 PEs):')
            for pe_id, instr in list(cycle.get('pe_instructions', {}).items())[:4]:
                print(f'  PE{pe_id}: {instr}')
        
        if cycle.get('interconnect_flows'):
            print(f'\nData Flows (first 4):')
            for flow in cycle.get('interconnect_flows', [])[:4]:
                print(f'  {flow.get("label")}: {flow.get("src")} -> {flow.get("dst")} = {flow.get("value")}')

