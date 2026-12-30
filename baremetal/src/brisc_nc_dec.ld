/* SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc. */
/* SPDX-License-Identifier: Apache-2.0 */

/* Decode-only BRISC linker script (overlay_decode & overlay_decode_b1). */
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
    . = ALIGN(4);
    __bss_start = .;
    .bss : {
        *(.sbss*)
        *(.bss*)
        *(COMMON)
    }
    . = ALIGN(4);
    __bss_end = .;
    ASSERT(. <= 0x2C000, "BRISC decode overlay binary exceeds 0x2C000 L1 code window")
}
