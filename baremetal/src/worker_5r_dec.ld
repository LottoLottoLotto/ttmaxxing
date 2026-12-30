/* SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc. */
/* SPDX-License-Identifier: Apache-2.0 */

/* Decode-only 4-RISC worker linker script (rebalanced [0x157000..0x177000): 20K / 28K / 52K / 28K). */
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
    ASSERT(. <= WORKER_5R_LIMIT, "Decode 5-RISC worker image exceeds its L1 slot")
}
