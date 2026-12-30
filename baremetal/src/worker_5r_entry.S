/* SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc. */
/* SPDX-License-Identifier: Apache-2.0 */

/* Entry for co-resident 4-RISC workers (NCRISC, TRISC0, TRISC1, TRISC2). */
.section .text.entry, "ax"
.global _start
.extern worker_5r_main

_start:
    li sp, WORKER_5R_STACK_TOP
    la t0, __bss_start
    la t1, __bss_end
1:
    bgeu t0, t1, 2f
    sw zero, 0(t0)
    addi t0, t0, 4
    j 1b
2:
    call worker_5r_main
3:
    j 3b
