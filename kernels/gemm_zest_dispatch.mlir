// Zero-allocation single-dispatch IREE custom dispatch calling f32 Zest pack +
// SME2 GEMM.
// - {iree.abi.output = 0 : index} on @gemm_beta0 writes directly into the
//   caller's pre-allocated C buffer (zero hal.device.queue.alloca).
// - 32 MB static .bss scratch (SHT_NOBITS, zero VMFB size overhead) covers
//   shapes up to 2048x2048x2048 with zero scratch allocation.

#arm_64_target = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {
  cpu = "apple-m4",
  cpu_features = "+v8.7a,+fp-armv8,+neon,+sme,+sme2,+reserve-x18",
  data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32",
  native_vector_size = 16 : index,
  target_triple = "arm64-unknown-unknown-eabi-elf"
}>

#cpu_target = #hal.device.target<"local", [#arm_64_target]> : !hal.device

module attributes {hal.device.targets = [#cpu_target]} {
  stream.executable private @zest_gemm_exec attributes {
    hal.executable.objects = #hal.executable.objects<{
      #arm_64_target = [
        #hal.executable.object<{path = "pack_sme_f32.o"}>,
        #hal.executable.object<{path = "gemm_sme_packed_f32.o"}>,
        #hal.executable.object<{path = "iree_zest_shim.o"}>,
        #hal.executable.object<{path = "sme_abi.o"}>
      ]
    }>
  } {
    stream.executable.export public @zest_gemm_static workgroups(
        %m: index, %n: index, %k: index, %a_elems: index
    ) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c31 = arith.constant 31 : index
      %c32 = arith.constant 32 : index
      %c512 = arith.constant 512 : index
      %m_pad = arith.addi %m, %c31 : index
      %tiles = arith.divui %m_pad, %c32 : index
      %is_mt = arith.cmpi uge, %m, %c512 : index
      %max_threads = arith.select %is_mt, %c2, %c1 : index
      %threads = arith.minui %tiles, %max_threads : index
      %wg = arith.maxui %threads, %c1 : index
      stream.return %wg, %c1, %c1 : index, index, index
    }

    stream.executable.export public @zest_gemm_beta0_static workgroups(
        %m: index, %n: index, %k: index, %a_elems: index
    ) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c31 = arith.constant 31 : index
      %c32 = arith.constant 32 : index
      %c512 = arith.constant 512 : index
      %m_pad = arith.addi %m, %c31 : index
      %tiles = arith.divui %m_pad, %c32 : index
      %is_mt = arith.cmpi uge, %m, %c512 : index
      %max_threads = arith.select %is_mt, %c2, %c1 : index
      %threads = arith.minui %tiles, %max_threads : index
      %wg = arith.maxui %threads, %c1 : index
      stream.return %wg, %c1, %c1 : index, index, index
    }

    builtin.module {
      func.func private @iree_zest_gemm_static_f32(
          %a: memref<f32>, %a_offset: index,
          %b: memref<f32>, %b_offset: index,
          %c_init: memref<f32>, %c_init_offset: index,
          %c: memref<f32>, %c_offset: index,
          %m: i64, %n: i64, %k: i64, %a_elems: i64,
          %tid: i64, %threads: i64) attributes {
        hal.import.static,
        llvm.bareptr = true
      }

      func.func private @iree_zest_gemm_beta0_static_f32(
          %a: memref<f32>, %a_offset: index,
          %b: memref<f32>, %b_offset: index,
          %c: memref<f32>, %c_offset: index,
          %m: i64, %n: i64, %k: i64, %a_elems: i64,
          %tid: i64, %threads: i64) attributes {
        hal.import.static,
        llvm.bareptr = true
      }

      func.func @zest_gemm_static(
          %a_binding: !stream.binding,
          %b_binding: !stream.binding,
          %c_init_binding: !stream.binding,
          %c_binding: !stream.binding,
          %m: index, %n: index, %k: index, %a_elems: index) {
        %c0 = arith.constant 0 : index
        %ak_elems = arith.muli %m, %k : index
        %kn_elems = arith.muli %k, %n : index
        %mn_elems = arith.muli %m, %n : index
        %a = stream.binding.subspan %a_binding[%c0] : !stream.binding -> memref<?xf32>{%ak_elems}
        %b = stream.binding.subspan %b_binding[%c0] : !stream.binding -> memref<?xf32>{%kn_elems}
        %ci = stream.binding.subspan %c_init_binding[%c0] : !stream.binding -> memref<?xf32>{%mn_elems}
        %c = stream.binding.subspan %c_binding[%c0] : !stream.binding -> memref<?xf32>{%mn_elems}

        %a_base, %a_offset, %a_sizes, %a_strides =
            iree_codegen.extract_strided_metadata %a
            : memref<?xf32> -> memref<f32>, index, index, index
        %b_base, %b_offset, %b_sizes, %b_strides =
            iree_codegen.extract_strided_metadata %b
            : memref<?xf32> -> memref<f32>, index, index, index
        %ci_base, %ci_offset, %ci_sizes, %ci_strides =
            iree_codegen.extract_strided_metadata %ci
            : memref<?xf32> -> memref<f32>, index, index, index
        %c_base, %c_offset, %c_sizes, %c_strides =
            iree_codegen.extract_strided_metadata %c
            : memref<?xf32> -> memref<f32>, index, index, index

        %m_i64 = arith.index_cast %m : index to i64
        %n_i64 = arith.index_cast %n : index to i64
        %k_i64 = arith.index_cast %k : index to i64
        %a_elems_i64 = arith.index_cast %a_elems : index to i64
        %tid = stream.dispatch.workgroup.id[0] : index
        %threads = stream.dispatch.workgroup.count[0] : index
        %tid_i64 = arith.index_cast %tid : index to i64
        %threads_i64 = arith.index_cast %threads : index to i64
        func.call @iree_zest_gemm_static_f32(
            %a_base, %a_offset, %b_base, %b_offset,
            %ci_base, %ci_offset, %c_base, %c_offset,
            %m_i64, %n_i64, %k_i64, %a_elems_i64, %tid_i64, %threads_i64)
            : (memref<f32>, index, memref<f32>, index, memref<f32>, index,
               memref<f32>, index, i64, i64, i64, i64, i64, i64) -> ()
        return
      }

      func.func @zest_gemm_beta0_static(
          %a_binding: !stream.binding,
          %b_binding: !stream.binding,
          %c_binding: !stream.binding,
          %m: index, %n: index, %k: index, %a_elems: index) {
        %c0 = arith.constant 0 : index
        %ak_elems = arith.muli %m, %k : index
        %kn_elems = arith.muli %k, %n : index
        %mn_elems = arith.muli %m, %n : index
        %a = stream.binding.subspan %a_binding[%c0] : !stream.binding -> memref<?xf32>{%ak_elems}
        %b = stream.binding.subspan %b_binding[%c0] : !stream.binding -> memref<?xf32>{%kn_elems}
        %c = stream.binding.subspan %c_binding[%c0] : !stream.binding -> memref<?xf32>{%mn_elems}

        %a_base, %a_offset, %a_sizes, %a_strides =
            iree_codegen.extract_strided_metadata %a
            : memref<?xf32> -> memref<f32>, index, index, index
        %b_base, %b_offset, %b_sizes, %b_strides =
            iree_codegen.extract_strided_metadata %b
            : memref<?xf32> -> memref<f32>, index, index, index
        %c_base, %c_offset, %c_sizes, %c_strides =
            iree_codegen.extract_strided_metadata %c
            : memref<?xf32> -> memref<f32>, index, index, index

        %m_i64 = arith.index_cast %m : index to i64
        %n_i64 = arith.index_cast %n : index to i64
        %k_i64 = arith.index_cast %k : index to i64
        %a_elems_i64 = arith.index_cast %a_elems : index to i64
        %tid = stream.dispatch.workgroup.id[0] : index
        %threads = stream.dispatch.workgroup.count[0] : index
        %tid_i64 = arith.index_cast %tid : index to i64
        %threads_i64 = arith.index_cast %threads : index to i64
        func.call @iree_zest_gemm_beta0_static_f32(
            %a_base, %a_offset, %b_base, %b_offset, %c_base, %c_offset,
            %m_i64, %n_i64, %k_i64, %a_elems_i64, %tid_i64, %threads_i64)
            : (memref<f32>, index, memref<f32>, index, memref<f32>, index,
               i64, i64, i64, i64, i64, i64) -> ()
        return
      }
    }
  }

  // Standard C = A * B + C_init (exact accumulation).
  util.func public @gemm(
      %A: tensor<?x?xf32>,
      %B: tensor<?x?xf32>,
      %C_init: tensor<?x?xf32>
  ) -> tensor<?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %m = tensor.dim %A, %c0 : tensor<?x?xf32>
    %k = tensor.dim %A, %c1 : tensor<?x?xf32>
    %n = tensor.dim %B, %c1 : tensor<?x?xf32>
    %m_pad = affine.apply affine_map<()[s0] -> ((s0 + 15) floordiv 16 * 16)>()[%m]
    %a_elems = arith.muli %m_pad, %k : index

    %C_out = flow.dispatch @zest_gemm_exec::@zest_gemm_static[
        %m, %n, %k, %a_elems
    ](%A, %B, %C_init, %m, %n, %k, %a_elems)
        : (tensor<?x?xf32>{%m, %k}, tensor<?x?xf32>{%k, %n},
           tensor<?x?xf32>{%m, %n}, index, index, index, index)
        -> tensor<?x?xf32>{%m, %n}
    util.return %C_out : tensor<?x?xf32>
  }

  // Overwrite C = A * B (beta = 0), written directly into caller's C buffer
  // (zero hal.device.queue.alloca, matching cblas_sgemm(..., beta = 0)).
  util.func public @gemm_beta0(
      %A: tensor<?x?xf32>,
      %B: tensor<?x?xf32>,
      %C_out: tensor<?x?xf32> {iree.abi.output = 0 : index}
  ) -> tensor<?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %m = tensor.dim %A, %c0 : tensor<?x?xf32>
    %k = tensor.dim %A, %c1 : tensor<?x?xf32>
    %n = tensor.dim %B, %c1 : tensor<?x?xf32>
    %m_pad = affine.apply affine_map<()[s0] -> ((s0 + 15) floordiv 16 * 16)>()[%m]
    %a_elems = arith.muli %m_pad, %k : index

    %C = flow.dispatch @zest_gemm_exec::@zest_gemm_beta0_static[
        %m, %n, %k, %a_elems
    ](%A, %B, %m, %n, %k, %a_elems)
        : (tensor<?x?xf32>{%m, %k}, tensor<?x?xf32>{%k, %n},
           index, index, index, index)
        -> tensor<?x?xf32>{%m, %n}
    util.return %C : tensor<?x?xf32>
  }
}
