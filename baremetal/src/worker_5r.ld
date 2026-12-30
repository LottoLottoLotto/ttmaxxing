/* SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc. */
/* SPDX-License-Identifier: Apache-2.0 */

/* Linker script for co-resident 4-RISC workers (NCRISC, TRISC0, TRISC1, TRISC2). */
ENTRY(_start)

SECTIONS
{
    . = WORKER_5R_BASE;
    .text : {
        *(.text.entry)
        *(.text*)
    }
    .rodata : {
        *(.rodata*)
    }
    .data : {
        *(.data*)
    }
    . = ALIGN(4);
    __bss_start = .;
    .bss : {
        *(.bss*)
        *(COMMON)
    }
    . = ALIGN(4);
    __bss_end = .;
    ASSERT(. <= WORKER_5R_LIMIT, "5-RISC worker image exceeds its L1 slot")
}
