# Attention Mechanism in PE Array - Detailed Explanation

## Overview

Attention is a mechanism that allows a model to focus on different parts of the input sequence when producing an output. In the context of our NPU simulation, Attention is computed using three matrices: **Q (Query)**, **K (Key)**, and **V (Value)**.

## Mathematical Foundation

The standard Attention formula is:

```
Attention(Q, K, V) = softmax(QKᵀ / √d_k) × V
```

Where:
- **Q**: Query matrix (shape: seq_len × d_k)
- **K**: Key matrix (shape: seq_len × d_k)
- **V**: Value matrix (shape: seq_len × d_v)
- **d_k**: Dimension of keys (typically 4 in our simulation)
- **√d_k**: Scaling factor to prevent large dot products

## Three Phases of Attention Computation

### Phase 1: Q × Kᵀ (Query-Key Dot Product)

**Purpose**: Compute attention scores between all pairs of positions in the sequence.

**Computation**:
```
Score[i][j] = Q[i] · K[j]ᵀ = Σ(Q[i][k] × K[j][k]) for k = 0 to d_k-1
```

**PE Array Mapping**:
- Each PE[i][j] computes the dot product between Q[i] and K[j]
- **PE[i][j]** accumulates: `Score[i][j] = Σ(Q[i][k] × K[j][k])`
- This is a **matrix multiplication**: Q (seq_len × d_k) × Kᵀ (d_k × seq_len) → Score (seq_len × seq_len)

**Example with 4×4 matrices**:
```
Q = [[0.5, 0.2, 0.8, 0.1],     K = [[0.4, 0.5, 0.2, 0.7],
     [0.3, 0.6, 0.4, 0.9],          [0.6, 0.3, 0.8, 0.1],
     [0.7, 0.1, 0.5, 0.3],          [0.1, 0.7, 0.4, 0.5],
     [0.2, 0.8, 0.2, 0.6]]          [0.9, 0.2, 0.6, 0.3]]

PE[0][0] computes: Q[0] · K[0] = 0.5×0.4 + 0.2×0.6 + 0.8×0.1 + 0.1×0.9 = 0.2 + 0.12 + 0.08 + 0.09 = 0.49
PE[0][1] computes: Q[0] · K[1] = 0.5×0.5 + 0.2×0.3 + 0.8×0.7 + 0.1×0.2 = 0.25 + 0.06 + 0.56 + 0.02 = 0.89
...
```

**k-step iteration**:
- **k=0**: Multiply Q[0][0] with K[0][0], Q[1][0] with K[1][0], etc.
- **k=1**: Multiply Q[0][1] with K[0][1], Q[1][1] with K[1][1], etc.
- **k=2**: Multiply Q[0][2] with K[0][2], Q[1][2] with K[1][2], etc.
- **k=3**: Multiply Q[0][3] with K[0][3], Q[1][3] with K[1][3], etc.

**PE Computation Detail**:
```
For PE[i][j] at k-step k:
  accumulator += Q[i][k] × K[j][k]
  
After all k-steps (k=0 to d_k-1):
  PE[i][j] = Σ(Q[i][k] × K[j][k]) = Q[i] · K[j]ᵀ
```

### Phase 2: Softmax Normalization

**Purpose**: Convert raw scores to attention weights (probabilities) that sum to 1 for each row.

**Computation**:
```
For each row i:
  1. Subtract max for numerical stability: Score'[i][j] = Score[i][j] - max(Score[i])
  2. Exponentiate: exp_score[i][j] = exp(Score'[i][j])
  3. Sum across row: sum_i = Σ(exp_score[i][j])
  4. Normalize: Attention[i][j] = exp_score[i][j] / sum_i
```

**PE Array Mapping**:
- This phase is typically done **sequentially** or with specialized softmax units
- Each row of PEs computes softmax independently
- PE[i][j] holds the attention weight for position j when attending from position i

**Example**:
```
After Phase 1, PE[0] row has: [0.49, 0.89, 0.45, 0.62]
After softmax: [0.20, 0.38, 0.18, 0.24] (sums to 1.0)
```

### Phase 3: Attention × V (Weighted Sum of Values)

**Purpose**: Compute the final output by taking weighted sum of Value vectors using attention weights.

**Computation**:
```
Output[i][j] = Σ(Attention[i][k] × V[k][j]) for k = 0 to seq_len-1
```

**PE Array Mapping**:
- Each PE[i][j] computes the weighted sum of V's j-th column
- **PE[i][j]** accumulates: `Output[i][j] = Σ(Attention[i][k] × V[k][j])`
- This is another **matrix multiplication**: Attention (seq_len × seq_len) × V (seq_len × d_v) → Output (seq_len × d_v)

**k-step iteration**:
- **k=0**: Multiply Attention[i][0] with V[0][j]
- **k=1**: Multiply Attention[i][1] with V[1][j]
- **k=2**: Multiply Attention[i][2] with V[2][j]
- **k=3**: Multiply Attention[i][3] with V[3][j]

**PE Computation Detail**:
```
For PE[i][j] at k-step k:
  accumulator += Attention[i][k] × V[k][j]
  
After all k-steps (k=0 to seq_len-1):
  PE[i][j] = Σ(Attention[i][k] × V[k][j])
```

## Data Flow in NPU

### Memory Hierarchy

1. **DRAM (External Memory)**:
   - Stores full Q, K, V matrices
   - Large capacity, slow access

2. **SRAM (On-Chip Buffer)**:
   - Stores tiles of Q, K, V being processed
   - Faster access, limited capacity
   - Loaded from DRAM via DMA

3. **PE Registers**:
   - Each PE has local registers for:
     - **Reg A**: Holds Q[i][k] (current element from Q)
     - **Reg B**: Holds K[j][k] or V[k][j] (current element from K or V)
     - **Accumulator**: Holds partial sum being computed

### Execution Timeline

#### Load Phase
```
Cycle 0-10: DMA loads Q tile from DRAM to SRAM
Cycle 11-20: DMA loads K tile from DRAM to SRAM
Cycle 21-30: DMA loads V tile from DRAM to SRAM
```

#### Compute Phase 1 (Q × Kᵀ)
```
Cycle 31: Route Q[0][0] to all PEs in row 0, K[0][0] to all PEs in column 0
Cycle 32: PE[0][0] MAC: acc += Q[0][0] × K[0][0]
Cycle 33: Route Q[0][1] to row 0, K[1][0] to column 0
Cycle 34: PE[0][0] MAC: acc += Q[0][1] × K[1][0]
...
Cycle 46: All PEs complete k=0
Cycle 47: Route Q[0][1] to row 0, K[0][1] to column 0
Cycle 48: PE[0][0] MAC: acc += Q[0][1] × K[0][1]
...
```

#### Softmax Phase
```
Cycle 60-70: Compute row-wise max
Cycle 71-80: Exponentiate and sum
Cycle 81-90: Normalize to get attention weights
```

#### Compute Phase 2 (Attention × V)
```
Cycle 91: Route Attention[0][0] to row 0, V[0][0] to column 0
Cycle 92: PE[0][0] MAC: acc += Attention[0][0] × V[0][0]
...
```

#### Writeback Phase
```
Cycle 120-130: Write results from PE registers to SRAM
```

#### Store Phase
```
Cycle 131-140: DMA write final output from SRAM to DRAM
```

## PE-Level Computation Example

Let's trace **PE[0][0]** through all phases:

### Phase 1: Q × Kᵀ
```
Initial: accumulator = 0

k=0: accumulator += Q[0][0] × K[0][0] = 0.5 × 0.4 = 0.20
k=1: accumulator += Q[0][1] × K[0][1] = 0.2 × 0.5 = 0.10  → total: 0.30
k=2: accumulator += Q[0][2] × K[0][2] = 0.8 × 0.2 = 0.16  → total: 0.46
k=3: accumulator += Q[0][3] × K[0][3] = 0.1 × 0.7 = 0.07  → total: 0.53

Result: PE[0][0] = 0.53 (attention score for position 0 attending to position 0)
```

### Phase 2: Softmax
```
Row 0 scores: [0.53, 0.89, 0.45, 0.62]
Max: 0.89
Subtract max: [-0.36, 0.00, -0.44, -0.27]
Exponentiate: [0.70, 1.00, 0.64, 0.76]
Sum: 3.10
Normalize: [0.23, 0.32, 0.21, 0.25]

PE[0][0] = 0.23 (attention weight)
```

### Phase 3: Attention × V
```
Assume V = [[0.3, 0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9, 1.0],
            [0.1, 0.2, 0.3, 0.4],
            [0.5, 0.6, 0.7, 0.8]]

Initial: accumulator = 0

k=0: accumulator += Attention[0][0] × V[0][0] = 0.23 × 0.3 = 0.069
k=1: accumulator += Attention[0][1] × V[1][0] = 0.32 × 0.7 = 0.224  → total: 0.293
k=2: accumulator += Attention[0][2] × V[2][0] = 0.21 × 0.1 = 0.021  → total: 0.314
k=3: accumulator += Attention[0][3] × V[3][0] = 0.25 × 0.5 = 0.125  → total: 0.439

Result: PE[0][0] = 0.439 (output[0][0])
```

## Key Insights

1. **Parallelism**: All PEs compute simultaneously during MAC operations
2. **Data Reuse**: Each Q[i][k] is reused across all j (columns), each K[j][k] is reused across all i (rows)
3. **Memory Bandwidth**: Tiling reduces DRAM accesses by reusing data in SRAM
4. **Systolic Dataflow**: Data flows through the PE array in a wave-like pattern
5. **Local Computation**: Each PE only needs its local registers to compute

## Visualization in the Simulator

When you run the Attention simulation:

1. **Phase Indicator**: Shows current phase (QKᵀ, softmax, or SV)
2. **PE Grid**: 8×8 array showing active PEs (green) and their accumulator values
3. **Matrix Visualization**:
   - **Matrix A (Q)**: Shows Query matrix with highlighted cells based on PE selection
   - **Matrix B (K)**: Shows Key matrix with highlighted cells based on PE selection
   - **Accumulator**: Shows partial sums during computation
4. **PE Selection**: Click on any PE to see which Q and K cells are being multiplied

**Example**: If you click on PE[0][0] during k-step 1:
- **Q[0][1]** highlights in Matrix A (purple)
- **K[1][0]** highlights in Matrix B (purple)
- This shows exactly which elements are being multiplied at that moment

## Summary

Attention computation in the PE array involves:
1. **Phase 1**: Matrix multiplication Q × Kᵀ to compute attention scores
2. **Phase 2**: Softmax normalization to convert scores to weights
3. **Phase 3**: Matrix multiplication Attention × V to compute weighted output

Each PE handles one element of the output matrix, accumulating partial sums across k-steps. The systolic dataflow enables efficient parallel computation with minimal data movement.
