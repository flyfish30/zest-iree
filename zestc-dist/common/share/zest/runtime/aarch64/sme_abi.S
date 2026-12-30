// AArch64 AAPCS64 SME/SME2 runtime support routines and streaming-compatible
// memory routines.
//
// Targets both Mach-O (Darwin) and ELF (Linux/freestanding) without relying on
// libclang_rt or libc. Exported symbols are weak and hidden so they coexist
// cleanly with platform/toolchain runtimes if linked together.
//
// References:
// - Arm Procedure Call Standard for the Arm 64-bit Architecture (AAPCS64),
//   "SME support routines"
// - LLVM compiler-rt (aarch64/sme-abi.S, aarch64/arm_apple_sme_abi.s)

.arch armv9-a+sme2

#if defined(__APPLE__)
#define SME_SYM(name) _##name
#define SME_LOCAL_SYM(name) L##name

#define SME_FUNC_BEGIN(name) \
    .p2align 2 %% \
    .globl SME_SYM(name) %% \
    .weak_definition SME_SYM(name) %% \
    .private_extern SME_SYM(name) %% \
SME_SYM(name): %% \
    .cfi_startproc %% \
    bti c

#define SME_SC_FUNC_BEGIN(name) SME_FUNC_BEGIN(name)

#define SME_FUNC_END(name) \
    .cfi_endproc

#define LOAD_SME_FEATURES(reg) \
    adrp reg, SME_LOCAL_SYM(zest_sme_cpu_features)@PAGE %% \
    ldr  reg, [reg, SME_LOCAL_SYM(zest_sme_cpu_features)@PAGEOFF]

#define ADDR_LOCAL(reg, sym) \
    adrp reg, sym@PAGE %% \
    add  reg, reg, sym@PAGEOFF
#else
#define SME_SYM(name) name
#define SME_LOCAL_SYM(name) .L##name

#define SME_FUNC_BEGIN(name) \
    .p2align 2; \
    .globl SME_SYM(name); \
    .weak SME_SYM(name); \
    .hidden SME_SYM(name); \
    .type SME_SYM(name), %function; \
    .variant_pcs SME_SYM(name); \
SME_SYM(name): \
    .cfi_startproc; \
    bti c

#define SME_SC_FUNC_BEGIN(name) \
    .p2align 2; \
    .globl SME_SYM(name); \
    .weak SME_SYM(name); \
    .hidden SME_SYM(name); \
    .type SME_SYM(name), %function; \
SME_SYM(name): \
    .cfi_startproc; \
    bti c

#define SME_FUNC_END(name) \
    .cfi_endproc; \
    .size SME_SYM(name), .-SME_SYM(name)

#define LOAD_SME_FEATURES(reg) \
    adrp reg, SME_LOCAL_SYM(zest_sme_cpu_features); \
    ldr  reg, [reg, :lo12:SME_LOCAL_SYM(zest_sme_cpu_features)]

#define ADDR_LOCAL(reg, sym) \
    adrp reg, sym; \
    add  reg, reg, :lo12:sym
#endif

// Private CPU feature bitmask populated by the startup constructor and seeded
// from compile-time feature macros as a fallback (e.g. sandboxed Darwin or
// Linux environments without /proc).
#define ZEST_FEAT_SVE_BIT   0
#define ZEST_FEAT_SME_BIT   1
#define ZEST_FEAT_SME2_BIT  2

#if defined(__ARM_FEATURE_SVE)
#define ZEST_INIT_SVE  (1 << ZEST_FEAT_SVE_BIT)
#else
#define ZEST_INIT_SVE  0
#endif

#if defined(__ARM_FEATURE_SME)
#define ZEST_INIT_SME  (1 << ZEST_FEAT_SME_BIT)
#else
#define ZEST_INIT_SME  0
#endif

#if defined(__ARM_FEATURE_SME2)
#define ZEST_INIT_SME2 (1 << ZEST_FEAT_SME2_BIT)
#else
#define ZEST_INIT_SME2 0
#endif

#define ZEST_INIT_FEATURES (ZEST_INIT_SVE | ZEST_INIT_SME | ZEST_INIT_SME2)

// ============================================================================
// Private feature state and startup probe
// ============================================================================

#if defined(__APPLE__)
.section __DATA,__data
#else
.section .data
#endif
.p2align 3
SME_LOCAL_SYM(zest_sme_cpu_features):
    .quad ZEST_INIT_FEATURES

#if defined(__APPLE__)
.section __TEXT,__cstring,cstring_literals
SME_LOCAL_SYM(str_feat_sme):
    .asciz "hw.optional.arm.FEAT_SME"
SME_LOCAL_SYM(str_feat_sme2):
    .asciz "hw.optional.arm.FEAT_SME2"
SME_LOCAL_SYM(str_feat_sve):
    .asciz "hw.optional.arm.FEAT_SVE"
#elif defined(__linux__)
.section .rodata.str1.1,"aMS",@progbits,1
SME_LOCAL_SYM(str_proc_auxv):
    .asciz "/proc/self/auxv"
#endif

.text

#if defined(__APPLE__)
// Helper: query a Darwin boolean int32 sysctl.
// Input:  x0 = NUL-terminated sysctl name
// Output: x0 = 1 if supported, 0 if unsupported or ENOENT, -1 if EPERM
.p2align 2
SME_LOCAL_SYM(query_sysctl):
    .cfi_startproc
    bti c
    stp x29, x30, [sp, #-32]!
    .cfi_def_cfa_offset 32
    mov x29, sp
    .cfi_def_cfa w29, 32
    .cfi_offset w30, -24
    .cfi_offset w29, -32
    str wzr, [sp, #16]
    mov x1, #4
    str x1, [sp, #24]
    add x1, sp, #16
    add x2, sp, #24
    mov x3, xzr
    mov x4, xzr
    bl _sysctlbyname
    cbnz w0, 1f
    ldr w1, [sp, #16]
    cmp w1, #0
    cset x0, ne
    b 2f
1:
    bl ___error
    ldr w1, [x0]
    cmp w1, #1                      // EPERM
    csetm x0, eq
2:
    .cfi_def_cfa wsp, 32
    ldp x29, x30, [sp], #32
    .cfi_def_cfa_offset 0
    .cfi_restore w30
    .cfi_restore w29
    ret
    .cfi_endproc

// Darwin startup constructor: probe FEAT_SME / FEAT_SME2 / FEAT_SVE via
// sysctlbyname. If the sandbox rejects hw.optional.arm.* with EPERM, retain
// the compile-time fallback mask.
.p2align 2
SME_LOCAL_SYM(zest_sme_init_features):
    .cfi_startproc
    bti c
    stp x29, x30, [sp, #-32]!
    .cfi_def_cfa_offset 32
    mov x29, sp
    .cfi_def_cfa w29, 32
    .cfi_offset w30, -24
    .cfi_offset w29, -32
    str x19, [sp, #16]
    .cfi_offset w19, -16

    mov x19, xzr

    ADDR_LOCAL(x0, SME_LOCAL_SYM(str_feat_sme))
    bl SME_LOCAL_SYM(query_sysctl)
    tbnz x0, #63, 2f                // EPERM: keep compile-time fallback
    cbz x0, 1f
    orr x19, x19, #(1 << ZEST_FEAT_SME_BIT)

    ADDR_LOCAL(x0, SME_LOCAL_SYM(str_feat_sme2))
    bl SME_LOCAL_SYM(query_sysctl)
    cmp x0, #1
    b.ne 1f
    orr x19, x19, #(1 << ZEST_FEAT_SME2_BIT)

1:
    ADDR_LOCAL(x0, SME_LOCAL_SYM(str_feat_sve))
    bl SME_LOCAL_SYM(query_sysctl)
    cmp x0, #1
    b.ne 3f
    orr x19, x19, #(1 << ZEST_FEAT_SVE_BIT)

3:
    ADDR_LOCAL(x16, SME_LOCAL_SYM(zest_sme_cpu_features))
    str x19, [x16]

2:
    ldr x19, [sp, #16]
    .cfi_restore w19
    .cfi_def_cfa wsp, 32
    ldp x29, x30, [sp], #32
    .cfi_def_cfa_offset 0
    .cfi_restore w30
    .cfi_restore w29
    ret
    .cfi_endproc

.section __DATA,__mod_init_func,mod_init_funcs
.p2align 3
    .quad SME_LOCAL_SYM(zest_sme_init_features)
.text

#elif defined(__linux__)
// Linux startup constructor: probe AT_HWCAP / AT_HWCAP2 directly from
// /proc/self/auxv via raw AArch64 syscalls (no libc dependency).
//   AT_NULL = 0, AT_HWCAP = 16, AT_HWCAP2 = 26
//   HWCAP_SVE = 1 << 22, HWCAP2_SME = 1 << 23, HWCAP2_SME2 = 1ULL << 37
.p2align 2
.type SME_LOCAL_SYM(zest_sme_init_features), %function
SME_LOCAL_SYM(zest_sme_init_features):
    .cfi_startproc
    bti c
    stp x29, x30, [sp, #-48]!
    .cfi_def_cfa_offset 48
    mov x29, sp
    .cfi_def_cfa w29, 48
    .cfi_offset w30, -40
    .cfi_offset w29, -48
    stp x19, x20, [sp, #16]
    .cfi_offset w20, -24
    .cfi_offset w19, -32
    str x21, [sp, #32]
    .cfi_offset w21, -16
    sub sp, sp, #256

    // openat(AT_FDCWD=-100, "/proc/self/auxv", O_RDONLY=0, mode=0)
    mov x0, #-100
    ADDR_LOCAL(x1, SME_LOCAL_SYM(str_proc_auxv))
    mov x2, xzr
    mov x3, xzr
    mov x8, #56                     // __NR_openat
    svc #0
    tbnz x0, #63, 5f                // openat failed: keep fallback

    mov x19, x0                     // fd
    mov x20, xzr                    // detected feature mask
    mov x21, xzr                    // saw at least one auxv entry

0:
    mov x0, x19
    mov x1, sp
    mov x2, #256
    mov x8, #63                     // __NR_read
    svc #0
    cmn x0, #4                      // -EINTR
    b.eq 0b
    cmp x0, #16
    b.lt 4f                         // EOF or error

    mov x21, #1
    and x2, x0, #~15
    mov x1, sp
    add x2, sp, x2

1:
    cmp x1, x2
    b.hs 0b
    ldp x3, x4, [x1], #16           // x3 = a_type, x4 = a_val
    cbz x3, 4f                      // AT_NULL
    cmp x3, #16                     // AT_HWCAP
    b.ne 2f
    tbz x4, #22, 1b                 // HWCAP_SVE
    orr x20, x20, #(1 << ZEST_FEAT_SVE_BIT)
    b 1b

2:
    cmp x3, #26                     // AT_HWCAP2
    b.ne 1b
    tbz x4, #23, 3f                 // HWCAP2_SME
    orr x20, x20, #(1 << ZEST_FEAT_SME_BIT)
3:
    tbz x4, #37, 1b                 // HWCAP2_SME2
    orr x20, x20, #(1 << ZEST_FEAT_SME2_BIT)
    b 1b

4:
    mov x0, x19
    mov x8, #57                     // __NR_close
    svc #0
    cbz x21, 5f
    ADDR_LOCAL(x16, SME_LOCAL_SYM(zest_sme_cpu_features))
    str x20, [x16]

5:
    add sp, sp, #256
    ldr x21, [sp, #32]
    .cfi_restore w21
    ldp x19, x20, [sp, #16]
    .cfi_restore w20
    .cfi_restore w19
    .cfi_def_cfa wsp, 48
    ldp x29, x30, [sp], #48
    .cfi_def_cfa_offset 0
    .cfi_restore w30
    .cfi_restore w29
    ret
    .cfi_endproc
.size SME_LOCAL_SYM(zest_sme_init_features), .-SME_LOCAL_SYM(zest_sme_init_features)

.section .init_array,"aw",@init_array
.p2align 3
    .quad SME_LOCAL_SYM(zest_sme_init_features)
.text
#endif

// ============================================================================
// Private abort helper (leaves streaming mode if SME is active, then traps)
// ============================================================================

.p2align 2
#ifndef __APPLE__
.type SME_LOCAL_SYM(do_abort), %function
#endif
SME_LOCAL_SYM(do_abort):
    .cfi_startproc
    bti c
    stp x29, x30, [sp, #-16]!
    .cfi_def_cfa_offset 16
    mov x29, sp
    .cfi_def_cfa w29, 16
    .cfi_offset w30, -8
    .cfi_offset w29, -16
    LOAD_SME_FEATURES(x16)
    tbz x16, #ZEST_FEAT_SME_BIT, 1f
    smstop sm
1:
    brk #0x1
    .cfi_endproc
#ifndef __APPLE__
.size SME_LOCAL_SYM(do_abort), .-SME_LOCAL_SYM(do_abort)
#endif

// ============================================================================
// AAPCS64 SME support routines
// ============================================================================

// __arm_sme_state
// Preserves: x2-x15, x19-x29, sp, z0-z31, p0-p15, ZA.
// Returns:
//   x0 = (has_sme << 63) | (has_tpidr2 << 62) | (SVCR & 3)   [bits 2..61 = 0]
//   x1 = TPIDR2_EL0 (or 0 if no SME)
SME_FUNC_BEGIN(__arm_sme_state)
    mov x0, xzr
    mov x1, xzr
    LOAD_SME_FEATURES(x16)
    tbz x16, #ZEST_FEAT_SME_BIT, 1f
    orr x0, x0, #0xC000000000000000
    mrs x16, SVCR
    bfxil x0, x16, #0, #2
    mrs x1, TPIDR2_EL0
1:
    ret
SME_FUNC_END(__arm_sme_state)

// __arm_tpidr2_save
// Preserves: x0-x13, x19-x29, sp, z0-z31, p0-p15.
// Commits a pending lazy ZA save described by TPIDR2_EL0 without modifying
// TPIDR2_EL0 or PSTATE.ZA.
SME_FUNC_BEGIN(__arm_tpidr2_save)
    LOAD_SME_FEATURES(x16)
    tbz x16, #ZEST_FEAT_SME_BIT, 1f

    // If TPIDR2_EL0 is null, do nothing.
    mrs x16, TPIDR2_EL0
    cbz x16, 1f

    // Abort if any reserved byte in TPIDR2 block [10..15] is nonzero.
    ldrh w14, [x16, #10]
    cbnz w14, 2f
    ldr w14, [x16, #12]
    cbnz w14, 2f

    // If za_save_buffer is null, do nothing.
    ldr x14, [x16]
    cbz x14, 1f

    // If num_za_save_slices is zero, do nothing.
    ldrh w14, [x16, #8]
    cbz x14, 1f

    mov x15, xzr
    ldr x16, [x16]
0:
    str za[w15, 0], [x16]
    addsvl x16, x16, #1
    add x15, x15, #1
    cmp x14, x15
    b.ne 0b
1:
    ret
2:
    b SME_LOCAL_SYM(do_abort)
SME_FUNC_END(__arm_tpidr2_save)

// __arm_za_disable
// Preserves: x0-x13, x19-x29, sp, z0-z31, p0-p15.
// Commits any pending lazy save, clears TPIDR2_EL0, and sets PSTATE.ZA = 0.
SME_FUNC_BEGIN(__arm_za_disable)
    LOAD_SME_FEATURES(x16)
    tbz x16, #ZEST_FEAT_SME_BIT, 2f

    mrs x14, TPIDR2_EL0
    cbz x14, 1f

    stp x29, x30, [sp, #-16]!
    .cfi_def_cfa_offset 16
    mov x29, sp
    .cfi_def_cfa w29, 16
    .cfi_offset w30, -8
    .cfi_offset w29, -16
    bl SME_SYM(__arm_tpidr2_save)
    msr TPIDR2_EL0, xzr
    .cfi_def_cfa wsp, 16
    ldp x29, x30, [sp], #16
    .cfi_def_cfa_offset 0
    .cfi_restore w30
    .cfi_restore w29
1:
    smstop za
2:
    ret
SME_FUNC_END(__arm_za_disable)

// __arm_tpidr2_restore
// Input:     x0 = pointer to TPIDR2 block (BLK)
// Preserves: x0-x13, x19-x29, sp, z0-z31, p0-p15.
// Restores lazily-saved ZA slices from BLK.
SME_FUNC_BEGIN(__arm_tpidr2_restore)
    LOAD_SME_FEATURES(x16)
    tbz x16, #ZEST_FEAT_SME_BIT, 2f

    // Abort if TPIDR2_EL0 is nonnull.
    mrs x14, TPIDR2_EL0
    cbnz x14, 2f

    // Abort if any reserved byte in BLK [10..15] is nonzero.
    ldrh w14, [x0, #10]
    cbnz w14, 2f
    ldr w14, [x0, #12]
    cbnz w14, 2f

    // If BLK.za_save_buffer is null, do nothing.
    ldr x16, [x0]
    cbz x16, 1f

    // If BLK.num_za_save_slices is zero, do nothing.
    ldrh w14, [x0, #8]
    cbz x14, 1f

    mov x15, xzr
0:
    ldr za[w15, 0], [x16]
    addsvl x16, x16, #1
    add x15, x15, #1
    cmp x14, x15
    b.ne 0b
1:
    ret
2:
    b SME_LOCAL_SYM(do_abort)
SME_FUNC_END(__arm_tpidr2_restore)

// __arm_get_current_vg
// Preserves: x1-x15, x19-x29, sp, z0-z31, p0-p15, ZA.
// Returns current VG (64-bit granules per active vector) in x0, or 0 if
// neither non-streaming SVE nor active streaming SME mode is available.
SME_FUNC_BEGIN(__arm_get_current_vg)
    LOAD_SME_FEATURES(x17)
    tbnz x17, #ZEST_FEAT_SVE_BIT, 1f
    tbz x17, #ZEST_FEAT_SME_BIT, 2f
    mrs x17, SVCR
    tbz x17, #0, 2f                 // SVCR.SM == 0
1:
    cntd x0
    ret
2:
    mov x0, xzr
    ret
SME_FUNC_END(__arm_get_current_vg)

// Buffer layout shared by __arm_sme_state_size / __arm_sme_save / __arm_sme_restore:
//   [0..15]   : VALID flag in bit 0, remaining bits zero
//   [16..31]  : TPIDR2 block (za_save_buffer @16, num_za_save_slices @24, reserved=0)
//   [32..95]  : ZT0 contents (64 bytes, present only when FEAT_SME2 is available)
//   [32|96..] : ZA save buffer (SVLB * SVLB bytes)

// __arm_sme_state_size
// Preserves: x1-x15, x19-x29, sp, z0-z31, p0-p15, ZA.
// Returns buffer size (multiple of 16) in x0.
SME_FUNC_BEGIN(__arm_sme_state_size)
    LOAD_SME_FEATURES(x17)
    tbz x17, #ZEST_FEAT_SME_BIT, 1f
    mrs x16, SVCR
    tbz x16, #1, 1f                 // SVCR.ZA == 0
    mrs x16, TPIDR2_EL0
    cbnz x16, 1f                    // ZA is dormant, not active

    rdsvl x16, #1                   // SVLB
    mov x0, #32
    tbz x17, #ZEST_FEAT_SME2_BIT, 0f
    mov x0, #96
0:
    madd x0, x16, x16, x0
    ret
1:
    mov x0, #16
    ret
SME_FUNC_END(__arm_sme_state_size)

// __arm_sme_save
// Input:     x0 = 16-byte-aligned buffer pointer (PTR)
// Preserves: x0-x15, x19-x29, sp, z0-z31, p0-p15.
// Sets up lazy ZA save (and saves ZT0 if FEAT_SME2) when ZA is active.
SME_FUNC_BEGIN(__arm_sme_save)
    tst x0, #0xF
    b.ne 2f
    stp xzr, xzr, [x0]              // PTR->VALID = 0

    LOAD_SME_FEATURES(x17)
    tbz x17, #ZEST_FEAT_SME_BIT, 1f
    mrs x16, SVCR
    tbz x16, #1, 1f                 // SVCR.ZA == 0
    mrs x16, TPIDR2_EL0
    cbnz x16, 1f                    // ZA already dormant

    mov x16, #1
    str x16, [x0]                   // PTR->VALID = 1

    add x16, x0, #32
    tbz x17, #ZEST_FEAT_SME2_BIT, 0f
    str zt0, [x16]
    add x16, x16, #64
0:
    rdsvl x17, #1                   // SVLB (<= 256, upper 48 bits zero)
    stp x16, x17, [x0, #16]         // BLK.za_save_buffer, num_za_save_slices, reserved=0
    add x16, x0, #16
    msr TPIDR2_EL0, x16             // ZA transitions from active to dormant
1:
    ret
2:
    b SME_LOCAL_SYM(do_abort)
SME_FUNC_END(__arm_sme_save)

// __arm_sme_restore
// Input:     x0 = 16-byte-aligned buffer pointer initialized by __arm_sme_save
// Preserves: x0-x15, x19-x29, sp, z0-z31, p0-p15.
SME_FUNC_BEGIN(__arm_sme_restore)
    tst x0, #0xF
    b.ne 4f
    ldr x16, [x0]
    cbz x16, 3f                     // PTR->VALID == 0: nothing to restore

    LOAD_SME_FEATURES(x17)
    tbz x17, #ZEST_FEAT_SME_BIT, 4f

    mrs x16, SVCR
    tbz x16, #1, 0f
    // PSTATE.ZA == 1: abort if ZA is active (TPIDR2_EL0 == 0).
    mrs x16, TPIDR2_EL0
    cbz x16, 4f
    b 1f

0:
    // PSTATE.ZA == 0: re-enable ZA, and restore lazily-saved slices if
    // TPIDR2_EL0 is null.
    smstart za
    mrs x16, TPIDR2_EL0
    cbnz x16, 1f

    // __arm_tpidr2_restore may clobber x14-x17, while __arm_sme_restore must
    // preserve x1-x15 per AAPCS64.
    stp x29, x30, [sp, #-32]!
    .cfi_def_cfa_offset 32
    mov x29, sp
    .cfi_def_cfa w29, 32
    .cfi_offset w30, -24
    .cfi_offset w29, -32
    stp x14, x15, [sp, #16]
    .cfi_offset w15, -8
    .cfi_offset w14, -16
    add x0, x0, #16
    bl SME_SYM(__arm_tpidr2_restore)
    sub x0, x0, #16
    ldp x14, x15, [sp, #16]
    .cfi_restore w15
    .cfi_restore w14
    .cfi_def_cfa wsp, 32
    ldp x29, x30, [sp], #32
    .cfi_def_cfa_offset 0
    .cfi_restore w30
    .cfi_restore w29
    LOAD_SME_FEATURES(x17)

1:
    msr TPIDR2_EL0, xzr
    tbz x17, #ZEST_FEAT_SME2_BIT, 2f
    add x16, x0, #32
    ldr zt0, [x16]
2:
3:
    ret
4:
    b SME_LOCAL_SYM(do_abort)
SME_FUNC_END(__arm_sme_restore)

// ============================================================================
// Streaming-compatible memory routines (pure GPR, safe without FEAT_SME_FA64)
// ============================================================================

// Shared overlap-safe copy body for __arm_sc_memcpy and __arm_sc_memmove.
// Input: x0 = dst, x1 = src, x2 = n. Returns original dst in x0.
.p2align 2
#ifndef __APPLE__
.type SME_LOCAL_SYM(sc_copy_body), %function
#endif
SME_LOCAL_SYM(sc_copy_body):
    .cfi_startproc
    cbz x2, 6f
    sub x4, x0, x1
    cbz x4, 6f
    mov x3, x0
    cmp x4, x2
    b.lo 3f                         // dst > src and ranges overlap: copy backward

    // Forward copy
0:
    cmp x2, #16
    b.lo 1f
    ldp x5, x6, [x1], #16
    stp x5, x6, [x3], #16
    sub x2, x2, #16
    b 0b
1:
    cmp x2, #8
    b.lo 2f
    ldr x5, [x1], #8
    str x5, [x3], #8
    sub x2, x2, #8
2:
    cbz x2, 6f
8:
    ldrb w5, [x1], #1
    strb w5, [x3], #1
    subs x2, x2, #1
    b.ne 8b
    ret

    // Backward copy
3:
    add x1, x1, x2
    add x3, x3, x2
4:
    cmp x2, #16
    b.lo 5f
    ldp x5, x6, [x1, #-16]!
    stp x5, x6, [x3, #-16]!
    sub x2, x2, #16
    b 4b
5:
    cmp x2, #8
    b.lo 7f
    ldr x5, [x1, #-8]!
    str x5, [x3, #-8]!
    sub x2, x2, #8
7:
    cbz x2, 6f
9:
    ldrb w5, [x1, #-1]!
    strb w5, [x3, #-1]!
    subs x2, x2, #1
    b.ne 9b
6:
    ret
    .cfi_endproc
#ifndef __APPLE__
.size SME_LOCAL_SYM(sc_copy_body), .-SME_LOCAL_SYM(sc_copy_body)
#endif

// void *__arm_sc_memcpy(void *dst, const void *src, size_t n)
SME_SC_FUNC_BEGIN(__arm_sc_memcpy)
    b SME_LOCAL_SYM(sc_copy_body)
SME_FUNC_END(__arm_sc_memcpy)

// void *__arm_sc_memmove(void *dst, const void *src, size_t n)
SME_SC_FUNC_BEGIN(__arm_sc_memmove)
    b SME_LOCAL_SYM(sc_copy_body)
SME_FUNC_END(__arm_sc_memmove)

// void *__arm_sc_memset(void *dst, int c, size_t n)
SME_SC_FUNC_BEGIN(__arm_sc_memset)
    cbz x2, 3f
    mov x3, x0
    and w4, w1, #0xFF
    orr w4, w4, w4, lsl #8
    orr w4, w4, w4, lsl #16
    orr x4, x4, x4, lsl #32
0:
    cmp x2, #16
    b.lo 1f
    stp x4, x4, [x3], #16
    sub x2, x2, #16
    b 0b
1:
    cmp x2, #8
    b.lo 2f
    str x4, [x3], #8
    sub x2, x2, #8
2:
    cbz x2, 3f
4:
    strb w4, [x3], #1
    subs x2, x2, #1
    b.ne 4b
3:
    ret
SME_FUNC_END(__arm_sc_memset)

// void *__arm_sc_memchr(const void *src, int c, size_t n)
SME_SC_FUNC_BEGIN(__arm_sc_memchr)
    cbz x2, 2f
    and w1, w1, #0xFF
0:
    ldrb w3, [x0]
    cmp w3, w1
    b.eq 1f
    add x0, x0, #1
    subs x2, x2, #1
    b.ne 0b
2:
    mov x0, xzr
1:
    ret
SME_FUNC_END(__arm_sc_memchr)

#ifndef __APPLE__
.section .note.GNU-stack,"",@progbits
#endif
