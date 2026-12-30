/* SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc. */
/* SPDX-License-Identifier: Apache-2.0 */

/* Resident BRISC overlay trampoline entry points at 0x17F000 (initial boot) and 0x17F008 (overlay yield re-entry). */
.section .text.entry, "ax"
.global _start
.global _reenter
.extern tramp_main

_start:
    li sp, 0xFFB02000
    j tramp_boot

.org 0x8
_reenter:
    li sp, 0xFFB02000
    j tramp_reenter

.section .text, "ax"
tramp_boot:
    la t0, __bss_start
    la t1, __bss_end
1:
    bgeu t0, t1, 2f
    sw zero, 0(t0)
    addi t0, t0, 4
    j 1b
2:
    li a0, 0
    call tramp_main
3:
    j 3b

tramp_reenter:
    li a0, 1
    call tramp_main
4:
    j 4b
