from __future__ import annotations
import numpy as np
from .matmul import generate_matmul_schedule


def im2col(
    input_: np.ndarray,
    kernel_h: int,
    kernel_w: int,
    stride: int = 1,
    padding: int = 0,
) -> tuple[np.ndarray, list[dict]]:
    """
    im2col: transform input tensor to column matrix for matmul-based conv.

    input_: (C_in, H, W)
    Returns: (col_matrix, patch_sequence)
      - col_matrix: (C_in * kernel_h * kernel_w, H_out * W_out)
      - patch_sequence: list of patch extraction info for animation
    """
    C, H, W = input_.shape
    H_out = (H + 2 * padding - kernel_h) // stride + 1
    W_out = (W + 2 * padding - kernel_w) // stride + 1

    if padding > 0:
        input_ = np.pad(input_, ((0, 0), (padding, padding), (padding, padding)))

    col = np.zeros((C, kernel_h, kernel_w, H_out, W_out), dtype=input_.dtype)
    patch_sequence = []

    for y in range(kernel_h):
        y_max = y + stride * H_out
        for x in range(kernel_w):
            x_max = x + stride * W_out
            col[:, y, x, :, :] = input_[
                :, y:y_max:stride, x:x_max:stride
            ]

    # Build patch sequence for animation
    for out_y in range(H_out):
        for out_x in range(W_out):
            # Extract patch values from all channels
            patch_values = []
            for c in range(C):
                channel_patch = []
                for ky in range(kernel_h):
                    row_vals = []
                    for kx in range(kernel_w):
                        in_y = out_y * stride + ky
                        in_x = out_x * stride + kx
                        row_vals.append(float(input_[c, in_y, in_x]))
                    channel_patch.append(row_vals)
                patch_values.append(channel_patch)

            # Calculate which im2col row this corresponds to
            im2col_row = out_y * W_out + out_x

            patch_sequence.append({
                "position": (out_y, out_x),
                "im2col_row": im2col_row,
                "values": patch_values,  # [C][kH][kW]
                "channels": C,
                "kernel_size": (kernel_h, kernel_w),
            })

    col_matrix = col.reshape(C * kernel_h * kernel_w, H_out * W_out)
    return col_matrix, patch_sequence


def generate_conv2d_schedule(
    input_: np.ndarray,
    weights: np.ndarray,
    stride: int = 1,
    padding: int = 0,
    grid_size: int = 8,
) -> list[dict]:
    """
    Generate cycle-by-cycle schedule for Conv2D on Intel NPU.

    Uses im2col to transform conv into matmul, then runs dataflow schedule.

    input_:  (C_in, H, W)
    weights: (C_out, C_in, kH, kW)
    Returns: list of cycle descriptors

    Layout:
      col_matrix:    (C_in*kH*kW, H_out*W_out)
      weights_mat:   (C_out, C_in*kH*kW)
      output_mat:    (C_out, H_out*W_out)  → reshaped to (C_out, H_out, W_out)
    """
    assert input_.ndim == 3, "input_ must be (C_in, H, W)"
    assert weights.ndim == 4, "weights must be (C_out, C_in, kH, kW)"

    C_in, H, W = input_.shape
    C_out, _C_in, kH, kW = weights.shape
    assert C_in == _C_in

    H_out = (H + 2 * padding - kH) // stride + 1
    W_out = (W + 2 * padding - kW) // stride + 1

    col_matrix, patch_sequence = im2col(input_, kH, kW, stride, padding)
    weights_mat = weights.reshape(C_out, C_in * kH * kW)

    K_dim = C_in * kH * kW
    N_dim = H_out * W_out

    tile_M = min(C_out, grid_size)
    tile_N = min(N_dim, grid_size)
    # Don't tile K dimension - process all K elements for full accumulation
    tile_K = K_dim

    A_tile = weights_mat[:tile_M, :tile_K].astype(np.float32)
    B_tile = col_matrix[:tile_K, :tile_N].astype(np.float32)

    schedule = generate_matmul_schedule(A_tile, B_tile, grid_size)

    meta = {
        "op_type": "conv2d",
        "input_shape": list(input_.shape),
        "weight_shape": list(weights.shape),
        "output_shape": [C_out, H_out, W_out],
        "kernel_size": [kH, kW],
        "stride": stride,
        "padding": padding,
        "im2col_shape": list(col_matrix.shape),
        "tile_A": list(A_tile.shape),
        "tile_B": list(B_tile.shape),
        "patch_sequence": patch_sequence,
        "im2col_matrix": col_matrix.tolist(),
        "weights_matrix": weights_mat.tolist(),
    }
    for step in schedule:
        step["conv2d_meta"] = meta
        if step.get("description"):
            step["description"] = "[Conv2D via im2col→matmul] " + step["description"]
        # Ensure dma_transfers field exists
        if "dma_transfers" not in step:
            step["dma_transfers"] = []

    return schedule
