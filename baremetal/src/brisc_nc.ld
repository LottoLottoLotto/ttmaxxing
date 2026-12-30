/* SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc. */
/* SPDX-License-Identifier: Apache-2.0 */

ENTRY(_start)

SECTIONS
{
    . = 0;
    .text : {
        *(.text.entry)
        brisc_entry_end = .;
        /* ARC firmware L1 scratch reservation 0x10..0x1F (Hard Law #3) */
        . = 0x20;
        *(.text*)
    }
    ASSERT(brisc_entry_end <= 0x10, "BRISC entry code reaches ARC L1 scratch at 0x10")
    .rodata : {
        *(.rodata*)
    }
    .data : {
        *(.data*)
    }
    .bss : {
        *(.bss*)
        *(COMMON)
    }
    ASSERT(. <= 0x2C000, "BRISC overlay binary exceeds 0x2C000 L1 code window")
}
