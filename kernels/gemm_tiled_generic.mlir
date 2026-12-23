// Explicitly blocked f32 GEMM expressed with scf.for + tensor slices + linalg.generic.
// C = A * B + C_init
// A: MxK, B: KxN, C_init/C: MxN (row-major)
// The three tile sizes are intentionally visible here for compiler experiments.

#map_a = affine_map<(m, n, k) -> (m, k)>
#map_b = affine_map<(m, n, k) -> (k, n)>
#map_c = affine_map<(m, n, k) -> (m, n)>

module {
  func.func @gemm(
      %A: tensor<?x?xf32>,
      %B: tensor<?x?xf32>,
      %C_init: tensor<?x?xf32>
  ) -> tensor<?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index

    %m = tensor.dim %A, %c0 : tensor<?x?xf32>
    %k = tensor.dim %A, %c1 : tensor<?x?xf32>
    %n = tensor.dim %B, %c1 : tensor<?x?xf32>

    // M/N/K are checked by the host application before invocation.
    // Tile tails are handled by min(tile_size, remaining_dimension).
    %result = scf.for %i = %c0 to %m step %c32
        iter_args(%c_after_i = %C_init) -> tensor<?x?xf32> {
      %m_remaining = arith.subi %m, %i : index
      %tile_m = arith.minsi %c32, %m_remaining : index

      %c_after_j = scf.for %j = %c0 to %n step %c32
          iter_args(%c_after_j_iter = %c_after_i) -> tensor<?x?xf32> {
        %n_remaining = arith.subi %n, %j : index
        %tile_n = arith.minsi %c32, %n_remaining : index

        %c_after_k = scf.for %kk = %c0 to %k step %c32
            iter_args(%c_after_k_iter = %c_after_j_iter) -> tensor<?x?xf32> {
          %k_remaining = arith.subi %k, %kk : index
          %tile_k = arith.minsi %c32, %k_remaining : index

          %a_tile = tensor.extract_slice %A[%i, %kk] [%tile_m, %tile_k] [%c1, %c1]
              : tensor<?x?xf32> to tensor<?x?xf32>
          %b_tile = tensor.extract_slice %B[%kk, %j] [%tile_k, %tile_n] [%c1, %c1]
              : tensor<?x?xf32> to tensor<?x?xf32>
          %c_tile = tensor.extract_slice %c_after_k_iter[%i, %j]
              [%tile_m, %tile_n] [%c1, %c1]
              : tensor<?x?xf32> to tensor<?x?xf32>

          // The reduction iterator covers the K dimension of this tile.
          // The output tile is the accumulator, so successive K tiles accumulate.
          %updated_tile = linalg.generic {
              indexing_maps = [#map_a, #map_b, #map_c],
              iterator_types = ["parallel", "parallel", "reduction"]
            } ins(%a_tile, %b_tile : tensor<?x?xf32>, tensor<?x?xf32>)
              outs(%c_tile : tensor<?x?xf32>) {
            ^bb0(%a: f32, %b: f32, %acc: f32):
              %product = arith.mulf %a, %b : f32
              %sum = arith.addf %acc, %product : f32
              linalg.yield %sum : f32
            } -> tensor<?x?xf32>

          %c_next = tensor.insert_slice %updated_tile into %c_after_k_iter[%i, %j]
              [%tile_m, %tile_n] [%c1, %c1]
              : tensor<?x?xf32> into tensor<?x?xf32>
          scf.yield %c_next : tensor<?x?xf32>
        }

        scf.yield %c_after_k : tensor<?x?xf32>
      }

      scf.yield %c_after_j : tensor<?x?xf32>
    }

    return %result : tensor<?x?xf32>
  }
}
