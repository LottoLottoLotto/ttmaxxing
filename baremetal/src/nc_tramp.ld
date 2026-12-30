/* SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc. */
/* SPDX-License-Identifier: Apache-2.0 */
/* Resident BRISC overlay trampoline placed at L1 [0x17F000 .. 0x17FC00), strictly below NcTrampMailbox at 0x17FC00. */

ENTRY(_start)

SECTIONS
{
    . = 0x17F000;
    .text : {
        KEEP(*(.text.entry))
        *(.text*)
    }
    .rodata : {
        *(.rodata*)
        *(.srodata*)
    }
    .data : {
        *(.data*)
        *(.sdata*)
    }
    .bss (NOLOAD) : {
        . = ALIGN(4);
        __bss_start = .;
        *(.bss*)
        *(.sbss*)
        *(COMMON)
        . = ALIGN(4);
        __bss_end = .;
    }
    ASSERT(. <= 0x17FC00, "nc_tramp exceeds 3 KiB code window [0x17F000..0x17FC00)")
}
