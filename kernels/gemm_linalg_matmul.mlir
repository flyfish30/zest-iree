// High-level baseline: one linalg.matmul op.
// This is useful for comparing IREE's own matmul lowering with the explicitly
// tiled linalg.generic implementation in gemm_tiled_generic.mlir.

module {
  func.func @gemm(
      %A: tensor<?x?xf32>,
      %B: tensor<?x?xf32>,
      %C_init: tensor<?x?xf32>
  ) -> tensor<?x?xf32> {
    %C = linalg.matmul
        ins(%A, %B : tensor<?x?xf32>, tensor<?x?xf32>)
        outs(%C_init : tensor<?x?xf32>)
        -> tensor<?x?xf32>
    return %C : tensor<?x?xf32>
  }
}
