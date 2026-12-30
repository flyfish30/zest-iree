// beta=0 form of the linalg.matmul baseline: C = A * B.
// The third argument matches gemm_cli, which always passes A, B and C.

module {
  func.func @gemm_beta0(
      %A: tensor<?x?xf32>,
      %B: tensor<?x?xf32>,
      %C_out: tensor<?x?xf32>
    ) -> tensor<?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %m = tensor.dim %A, %c0 : tensor<?x?xf32>
    %n = tensor.dim %B, %c1 : tensor<?x?xf32>
    %empty = tensor.empty(%m, %n) : tensor<?x?xf32>
    %zero = arith.constant 0.0 : f32
    %C_init = linalg.fill ins(%zero : f32) outs(%empty : tensor<?x?xf32>) -> tensor<?x?xf32>
    %C = linalg.matmul
        ins(%A, %B : tensor<?x?xf32>, tensor<?x?xf32>)
        outs(%C_init : tensor<?x?xf32>)
        -> tensor<?x?xf32>
    return %C : tensor<?x?xf32>
  }
}
