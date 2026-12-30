/* SPDX-FileCopyrightText: 2026 Lottolabs */
/* SPDX-License-Identifier: Apache-2.0 */

OUTPUT_ARCH(riscv)
ENTRY(_start)

SECTIONS
{
    . = 0;
    .text : {
        *(.text.entry)
        brisc_entry_end = .;
        /* ARC firmware L1 scratch reservation 0x10..0x1F */
        . = 0x20;
        *(.text*)
    }
    ASSERT(brisc_entry_end <= 0x10, "BRISC entry code reaches ARC L1 scratch at 0x10")
    .rodata : {
        *(.rodata*)
        *(.srodata*)
    }
    .data : ALIGN(16) {
        *(.data*)
        *(.sdata*)
    }
    . = ALIGN(16);
    __bss_start = .;
    .bss (NOLOAD) : {
        *(.sbss*)
        *(.bss*)
        *(COMMON)
    }
    . = ALIGN(16);
    __bss_end = .;
    ASSERT(__bss_end <= 0x24000, "BRISC gl_dec binary exceeds 144 KiB")
}
