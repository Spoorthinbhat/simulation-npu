# Softmax in NPU - Detailed Explanation

## Current Implementation Status

In our simulator, **softmax is currently NOT being computed inside the PE array**. Instead, it's:
- Computed on the CPU (host processor)
- Treated as a "black box" annotation cycle
- Marked with empty `pe_instructions` and `interconnect_flows`

This is a **simplification** for visualization purposes, but let me explain how it **should actually work** in real NPU hardware.

## Why Softmax is Challenging in NPU

Softmax is fundamentally different from matrix multiplication:

```
softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
```

**Key challenges**:
1. **Data dependency**: Computing softmax for row i requires:
   - Finding max of entire row (reduction)
   - Computing exp for all elements
   - Computing sum of all exponents (reduction)
   - Dividing each element by the sum
2. **Sequential nature**: Each step depends on previous results
3. **Not a simple MAC operation**: PE array is optimized for multiply-accumulate, not exponential/division

## How Real NPUs Handle Softmax

### Option 1: Specialized Softmax Unit (Most Common)
Modern NPUs (like Intel Gaudi, NVIDIA H100) have **dedicated softmax hardware**:
- Separate from the PE array
- Operates on rows in parallel
- Handles max reduction, exp, and normalization in specialized circuits

**Data Flow**:
```
PE Array Output (Q×K^T scores)
    ↓
SRAM Buffer
    ↓
Softmax Unit (specialized hardware)
    ↓
SRAM Buffer (normalized attention weights)
    ↓
PE Array (for Phase C: scores × V)
```

**PE Usage**: **0 PEs** - Softmax happens outside the PE array

### Option 2: PE Array Implementation (Less Common)
Some NPUs implement softmax using PEs with special instructions:

#### Phase B.1: Find Max (Reduction)
```
For row i:
  - All PEs in row i participate
  - Each PE[i][j] holds score[i][j]
  - Reduction tree: PEs communicate to find max
  - Result: max_val stored in PE[i][0]
  
Example with 4 elements:
  PE[0][0]: 0.5    PE[0][1]: 0.8    PE[0][2]: 0.3    PE[0][3]: 0.6
  
  Step 1: PE[0][0] vs PE[0][1] -> max=0.8 in PE[0][0]
  Step 2: PE[0][2] vs PE[0][3] -> max=0.6 in PE[0][2]
  Step 3: PE[0][0] vs PE[0][2] -> max=0.8 in PE[0][0]
  
  Result: max_val = 0.8 (broadcast to all PEs in row)
```

**PEs Used**: All N PEs in the row (where N = seq_len)

#### Phase B.2: Subtract Max & Exponentiate
```
For row i:
  - All PEs in row i participate
  - Each PE[i][j] computes: exp(score[i][j] - max_val)
  - No communication needed (element-wise operation)
  
Example:
  PE[0][0]: exp(0.5 - 0.8) = exp(-0.3) = 0.741
  PE[0][1]: exp(0.8 - 0.8) = exp(0.0) = 1.000
  PE[0][2]: exp(0.3 - 0.8) = exp(-0.5) = 0.606
  PE[0][3]: exp(0.6 - 0.8) = exp(-0.2) = 0.819
```

**PEs Used**: All N PEs in the row

#### Phase B.3: Sum Reduction
```
For row i:
  - All PEs in row i participate
  - Reduction tree to sum all exp values
  - Result: sum_exp stored in PE[i][0]
  
Example:
  Step 1: PE[0][0] + PE[0][1] -> 1.741 in PE[0][0]
  Step 2: PE[0][2] + PE[0][3] -> 1.425 in PE[0][2]
  Step 3: PE[0][0] + PE[0][2] -> 3.166 in PE[0][0]
  
  Result: sum_exp = 3.166 (broadcast to all PEs in row)
```

**PEs Used**: All N PEs in the row

#### Phase B.4: Normalize
```
For row i:
  - All PEs in row i participate
  - Each PE[i][j] computes: exp_val / sum_exp
  - No communication needed (element-wise operation)
  
Example:
  PE[0][0]: 0.741 / 3.166 = 0.234
  PE[0][1]: 1.000 / 3.166 = 0.316
  PE[0][2]: 0.606 / 3.166 = 0.191
  PE[0][3]: 0.819 / 3.166 = 0.259
  
  Result: attention_weights[0] = [0.234, 0.316, 0.191, 0.259]
```

**PEs Used**: All N PEs in the row

## Data Flow for PE-Based Softmax (Option 2)

### Before Softmax
```
SRAM contains Q×K^T scores:
  scores[0] = [0.5, 0.8, 0.3, 0.6]
  scores[1] = [0.7, 0.4, 0.9, 0.2]
  scores[2] = [0.3, 0.6, 0.5, 0.8]
  scores[3] = [0.4, 0.7, 0.2, 0.6]
```

### Step 1: Load Row 0 into PE Array
```
Cycle N: DMA loads scores[0] into PE row 0
  PE[0][0] <- 0.5
  PE[0][1] <- 0.8
  PE[0][2] <- 0.3
  PE[0][3] <- 0.6
```

### Step 2: Find Max (Reduction)
```
Cycle N+1: Reduction tree
  PE[0][0] and PE[0][1] compare: max=0.8 -> PE[0][0]
  PE[0][2] and PE[0][3] compare: max=0.6 -> PE[0][2]
  
Cycle N+2: Second level
  PE[0][0] and PE[0][2] compare: max=0.8 -> PE[0][0]
  
Cycle N+3: Broadcast max to all PEs in row
  PE[0][0] <- 0.8
  PE[0][1] <- 0.8
  PE[0][2] <- 0.8
  PE[0][3] <- 0.8
```

### Step 3: Subtract Max & Exponentiate
```
Cycle N+4: All PEs compute exp(score - max) in parallel
  PE[0][0]: exp(0.5 - 0.8) = 0.741
  PE[0][1]: exp(0.8 - 0.8) = 1.000
  PE[0][2]: exp(0.3 - 0.8) = 0.606
  PE[0][3]: exp(0.6 - 0.8) = 0.819
```

### Step 4: Sum Reduction
```
Cycle N+5: Reduction tree
  PE[0][0] and PE[0][1] sum: 1.741 -> PE[0][0]
  PE[0][2] and PE[0][3] sum: 1.425 -> PE[0][2]
  
Cycle N+6: Second level
  PE[0][0] and PE[0][2] sum: 3.166 -> PE[0][0]
  
Cycle N+7: Broadcast sum to all PEs in row
  PE[0][0] <- 3.166
  PE[0][1] <- 3.166
  PE[0][2] <- 3.166
  PE[0][3] <- 3.166
```

### Step 5: Normalize
```
Cycle N+8: All PEs compute exp_val / sum_exp in parallel
  PE[0][0]: 0.741 / 3.166 = 0.234
  PE[0][1]: 1.000 / 3.166 = 0.316
  PE[0][2]: 0.606 / 3.166 = 0.191
  PE[0][3]: 0.819 / 3.166 = 0.259
  
Result: attention_weights[0] = [0.234, 0.316, 0.191, 0.259]
```

### Step 6: Write Back to SRAM
```
Cycle N+9: DMA writes normalized weights back to SRAM
  SRAM[0] <- [0.234, 0.316, 0.191, 0.259]
```

### Repeat for Remaining Rows
```
Cycles N+10 to N+17: Process row 1
Cycles N+18 to N+25: Process row 2
Cycles N+26 to N+33: Process row 3
```

## Summary: PE Usage for Softmax

| Phase | PEs Used | Operation | Cycles |
|-------|----------|-----------|--------|
| Find Max | All N in row | Reduction tree | log(N) |
| Subtract Max & Exp | All N in row | Element-wise | 1 |
| Sum Reduction | All N in row | Reduction tree | log(N) |
| Normalize | All N in row | Element-wise | 1 |
| **Total per row** | **All N** | **4 sub-phases** | **2*log(N) + 2** |
| **Total for M rows** | **All N** | **M iterations** | **M * (2*log(N) + 2)** |

## Our Simulator's Approach

Currently, our simulator:
1. **Computes softmax on CPU** (not in PE array)
2. **Shows 1 cycle per row** as an annotation
3. **Does NOT show PE activity** (empty pe_instructions)

**Why this simplification?**
- Softmax is complex to visualize with PE array dataflow
- Most modern NPUs have specialized softmax hardware anyway
- Focusing on matrix multiplication (MAC operations) is the core NPU computation

## How to Improve Our Simulator

To make it more realistic, we could:

1. **Add specialized softmax unit visualization**
   - Show softmax happening in parallel with PE array
   - Display reduction tree operations
   - Show data flow from SRAM -> Softmax Unit -> SRAM

2. **Implement PE-based softmax**
   - Show reduction operations in PE array
   - Animate data movement for max/sum reductions
   - Display element-wise exp and normalize operations

3. **Hybrid approach**
   - Show softmax as a specialized unit (more realistic)
   - But allow toggle to "expand" and see PE-level details

## Key Takeaway

**In real hardware**:
- Softmax either happens in a **specialized unit** (most common) or
- Uses **all PEs in a row** with **reduction operations** (less common)
- Either way, it's **NOT a simple MAC operation** like matrix multiplication

**In our simulator**:
- Currently simplified to 1 cycle per row
- No PE activity shown
- Focuses on the core matrix multiplication phases
