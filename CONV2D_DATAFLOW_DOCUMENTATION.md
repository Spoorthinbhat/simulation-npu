# Conv2D Dataflow Documentation
## Intel NPU Simulator - Pin-to-Pin Data Flow

---

## Table of Contents
1. [Overview](#overview)
2. [Input Data Structure](#input-data-structure)
3. [CPU Preprocessing: im2col Transformation](#cpu-preprocessing-im2col-transformation)
4. [Data Movement: DMA Transfers](#data-movement-dma-transfers)
5. [NPU Compute: Matrix Multiplication](#npu-compute-matrix-multiplication)
6. [Output Generation](#output-generation)
7. [Complete Pin-to-Pin Data Flow](#complete-pin-to-pin-data-flow)

---

## Overview

Conv2D (Convolution 2D) is a fundamental operation in Convolutional Neural Networks (CNNs). In this NPU simulator, Conv2D is implemented using the **im2col (image-to-column)** transformation followed by **matrix multiplication** on the PE array.

### Key Parameters (Current Implementation)
- **Input Tensor**: (C_in=3, H=3, W=3) - 3 channels, 3×3 spatial dimensions
- **Kernel/Filter**: (C_out=2, C_in=3, kH=2, kW=2) - 2 output channels, 3 input channels, 2×2 kernel
- **Stride**: 1
- **Padding**: 0
- **Output Tensor**: (C_out=2, H_out=2, W_out=2)

---

## Input Data Structure

### Original 3D Input Tensor
```
Shape: (C_in=3, H=3, W=3)

Channel 0 (Red):
[[1, 2, 3],
 [4, 5, 6],
 [7, 8, 9]]

Channel 1 (Green):
[[10, 11, 12],
 [13, 14, 15],
 [16, 17, 18]]

Channel 2 (Blue):
[[19, 20, 21],
 [22, 23, 24],
 [25, 26, 27]]
```

### Weights/Filter Tensor
```
Shape: (C_out=2, C_in=3, kH=2, kW=2)

Output Channel 0:
  Input Channel 0: [[w00, w01], [w10, w11]]
  Input Channel 1: [[w00, w01], [w10, w11]]
  Input Channel 2: [[w00, w01], [w10, w11]]

Output Channel 1:
  Input Channel 0: [[w00, w01], [w10, w11]]
  Input Channel 1: [[w00, w01], [w10, w11]]
  Input Channel 2: [[w00, w01], [w10, w11]]
```

---

## CPU Preprocessing: im2col Transformation

### What is im2col?
**im2col** (image-to-column) transforms a 3D input tensor into a 2D matrix where each column represents a flattened patch of the input that the kernel will slide over.

### Transformation Process

#### Step 1: Sliding Window Extraction
- A 2×2 kernel slides across the 3×3 input with stride=1
- At each position, the kernel extracts a patch from ALL channels simultaneously

**Window Positions:**
```
Position (0,0): Top-left 2×2 from each channel
Position (0,1): Top-right 2×2 from each channel
Position (1,0): Bottom-left 2×2 from each channel
Position (1,1): Bottom-right 2×2 from each channel
```

#### Step 2: Patch Flattening
For each window position, values are flattened in channel-major order:
```
Channel 0 values → Channel 1 values → Channel 2 values
```

**Example at Position (0,0):**
```
Channel 0 patch: [[1, 2], [4, 5]] → [1, 2, 4, 5]
Channel 1 patch: [[10, 11], [13, 14]] → [10, 11, 13, 14]
Channel 2 patch: [[19, 20], [22, 23]] → [19, 20, 22, 23]

Flattened column: [1, 2, 4, 5, 10, 11, 13, 14, 19, 20, 22, 23]
```

#### Step 3: im2col Matrix Construction
```
Shape: (C_in × kH × kW, H_out × W_out) = (3×2×2, 2×2) = (12, 4)

Column 0 (Position 0,0): [1, 2, 4, 5, 10, 11, 13, 14, 19, 20, 22, 23]
Column 1 (Position 0,1): [2, 3, 5, 6, 11, 12, 14, 15, 20, 21, 23, 24]
Column 2 (Position 1,0): [4, 5, 7, 8, 13, 14, 16, 17, 22, 23, 25, 26]
Column 3 (Position 1,1): [5, 6, 8, 9, 14, 15, 17, 18, 23, 24, 26, 27]
```

**Row Grouping:**
- Rows 0-3: Channel 0 values (Red)
- Rows 4-7: Channel 1 values (Green)
- Rows 8-11: Channel 2 values (Blue)

#### Step 4: Weights Reshaping
```
Original: (C_out=2, C_in=3, kH=2, kW=2)
Reshaped: (C_out=2, C_in×kH×kW=12)

Output Channel 0: [w0_0, w0_1, ..., w0_11]  (12 weights)
Output Channel 1: [w1_0, w1_1, ..., w1_11]  (12 weights)
```

---

## Data Movement: DMA Transfers

### Phase 1: Load Phase (DMA Load)
Data is transferred from external DRAM to on-chip SRAM buffer.

#### Transfer 1: Weights (A Matrix)
```
Source: DRAM
Destination: SRAM Buffer (A_tile)
Data: Reshaped weights matrix (2×12)
Size: 24 elements
Transfer: DRAM → SRAM
```

#### Transfer 2: im2col Matrix (B Matrix)
```
Source: DRAM
Destination: SRAM Buffer (B_tile)
Data: im2col matrix (12×4)
Size: 48 elements
Transfer: DRAM → SRAM
```

**Timeline:**
- Cycle 0-5: DMA Load A (weights)
- Cycle 6-15: DMA Load B (im2col matrix)
- Progress bar shows transfer completion

### Phase 2: Compute Phase
Data moves from SRAM to PE array registers.

#### Data Flow:
```
SRAM (A_tile) → PE Array (Row broadcast)
SRAM (B_tile) → PE Array (Column broadcast)
PE Array → Accumulators (MAC operations)
```

---

## NPU Compute: Matrix Multiplication

### Matrix Dimensions
```
A (Weights): (M=2, K=12)
B (im2col): (K=12, N=4)
C (Output): (M=2, N=4)
```

### PE Array Configuration
- **Grid Size**: 8×8 PEs (64 total)
- **Active PEs**: 2×4 = 8 PEs (matching output tile size)
- **Mapping**: Each PE computes one output element

### Compute Algorithm: Outer Product

#### k_step Progression (0 to 11)
For each k_step, the simulator:
1. **Broadcast Row k of A** to all PEs in the row
2. **Broadcast Column k of B** to all PEs in the column
3. **Perform MAC**: accumulator += A[row][k] × B[k][col]

**Example: k_step = 0**
```
A[0][0] broadcast to PE(0,0), PE(0,1), PE(0,2), PE(0,3)
A[1][0] broadcast to PE(1,0), PE(1,1), PE(1,2), PE(1,3)
B[0][0] broadcast to PE(0,0), PE(1,0)
B[0][1] broadcast to PE(0,1), PE(1,1)
B[0][2] broadcast to PE(0,2), PE(1,2)
B[0][3] broadcast to PE(0,3), PE(1,3)

PE(0,0): acc += A[0][0] × B[0][0]
PE(0,1): acc += A[0][0] × B[0][1]
PE(0,2): acc += A[0][0] × B[0][2]
PE(0,3): acc += A[0][0] × B[0][3]
PE(1,0): acc += A[1][0] × B[0][0]
PE(1,1): acc += A[1][0] × B[0][1]
PE(1,2): acc += A[1][0] × B[0][2]
PE(1,3): acc += A[1][0] × B[0][3]
```

**Example: k_step = 5**
```
Processing the 6th element of the K dimension
This corresponds to:
- A[row][5]: 6th weight in the flattened kernel
- B[5][col]: 6th value in the im2col column (Channel 1, position (0,1) of kernel)
```

### Accumulation
After all k_steps (0-11), each PE holds the final dot product:
```
PE(m, n) = Σ(A[m][k] × B[k][n]) for k = 0 to 11
```

---

## Output Generation

### Phase 3: Writeback Phase
Results are written from PE accumulators back to SRAM, then to DRAM.

#### Output Matrix
```
Shape: (C_out=2, H_out=2, W_out=2)

Output Channel 0:
[[PE(0,0), PE(0,1)],
 [PE(0,2), PE(0,3)]]

Output Channel 1:
[[PE(1,0), PE(1,1)],
 [PE(1,2), PE(1,3)]]
```

#### Data Flow
```
PE Accumulators → SRAM Output Buffer → DRAM
```

---

## Complete Pin-to-Pin Data Flow

### Timeline Summary

| Cycle | Phase | Operation | Data Movement |
|-------|-------|-----------|---------------|
| 0-5 | DMA Load | Load weights (A) | DRAM → SRAM |
| 6-15 | DMA Load | Load im2col (B) | DRAM → SRAM |
| 16-27 | Compute | k_step 0-11 | SRAM → PE → Accumulators |
| 28-31 | Writeback | Store output | PE → SRAM → DRAM |

### Data Transformation Chain

```
1. INPUT (DRAM)
   └─> 3D Tensor: (3, 3, 3)

2. CPU PREPROCESSING (im2col)
   └─> Sliding window extraction
   └─> Patch flattening
   └─> im2col Matrix: (12, 4)
   └─> Weights Reshape: (2, 12)

3. DMA LOAD (DRAM → SRAM)
   └─> A_tile (weights): (2, 12) in SRAM
   └─> B_tile (im2col): (12, 4) in SRAM

4. NPU COMPUTE (PE Array)
   └─> k_step 0: A[:,0] × B[0,:]
   └─> k_step 1: A[:,1] × B[1,:]
   └─> ...
   └─> k_step 11: A[:,11] × B[11,:]
   └─> Accumulators hold partial sums

5. OUTPUT (PE → SRAM → DRAM)
   └─> Output Matrix: (2, 2, 2)
   └─> Reshaped to: (2, 2, 2) for Conv2D output
```

### Memory Layout

**DRAM (External Memory):**
```
- Input Tensor: (3, 3, 3) @ addresses 0x0000-0x0026
- Weights Tensor: (2, 3, 2, 2) @ addresses 0x0100-0x011F
- Output Tensor: (2, 2, 2) @ addresses 0x0200-0x0207
```

**SRAM (On-Chip Buffer):**
```
- A_tile (weights): (2, 12) @ SRAM[0:23]
- B_tile (im2col): (12, 4) @ SRAM[24:71]
- Output Buffer: (2, 4) @ SRAM[72:79]
```

**PE Array Registers:**
```
- PE(m,n) Registers:
  - A_reg: Stores A[m][k] for current k_step
  - B_reg: Stores B[k][n] for current k_step
  - Acc: Accumulates MAC results
```

---

## Key Insights

### Why im2col?
- **Transforms convolution into matrix multiplication**
- Enables efficient systolic array computation
- Reduces complex sliding window to simple matrix ops

### Data Reuse
- **Weights (A)**: Reused across all output positions (broadcast to columns)
- **im2col (B)**: Each column used for one output position (broadcast to rows)

### Memory Hierarchy
- **DRAM**: Large but slow (stores full tensors)
- **SRAM**: Fast but limited (stores tiles)
- **PE Registers**: Fastest (holds active computation data)

### k_step Significance
- Represents the inner dimension accumulation
- k_step 0-11 = 12 MAC operations per output element
- Each k_step processes one element of the flattened kernel

---

## Visualization Reference

### Color Coding
- **Red**: Channel 0 data
- **Green**: Channel 1 data
- **Blue**: Channel 2 data

### UI Labels
- **Step 1: CPU Preprocessing (im2col)**: Data transformation phase
- **Step 2: NPU Compute Pipeline**: Matrix multiplication phase
- **k_step**: Current inner dimension being accumulated

---

## Summary

Conv2D in this NPU simulator follows this pipeline:
1. **CPU**: Transform 3D input to 2D im2col matrix
2. **DMA**: Load weights and im2col matrix to SRAM
3. **NPU**: Perform systolic matrix multiplication (12 k_steps)
4. **Writeback**: Store results back to DRAM

The im2col transformation is the key preprocessing step that enables efficient hardware acceleration of convolution operations using systolic arrays.
