# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

def rules(ctx):
    compile_opts = [
        '-O3', '-std=gnu++20', '-I_out',
        '-Wall', '-Wextra', '-Wpedantic', '-Wconversion', '-Wshadow', '-Werror', '-Wno-unused-parameter',
    ]
    if ctx.host.arch == 'x86_64':
        compile_opts += ['-march=x86-64-v3']

    sfpi_path = ctx.env.get('SFPI_PATH', '/opt/tenstorrent/sfpi')
    sfpi_gxx = f'{sfpi_path}/compiler/bin/riscv-tt-elf-g++'
    sfpi_objcopy = f'{sfpi_path}/compiler/bin/riscv-tt-elf-objcopy'
    sfpi_objdump = f'{sfpi_path}/compiler/bin/riscv-tt-elf-objdump'

    fw_incs = [
        '_out/brisc.inc',
        '_out/erisc_qb2.inc',
        '_out/brisc_mm.inc',
        '_out/trisc0_mm.inc',
        '_out/trisc1_mm.inc',
        '_out/trisc2_mm.inc',
        '_out/brisc_dram_bench.inc',
        '_out/worker_db_ncrisc.inc',
        '_out/worker_db_trisc0.inc',
        '_out/worker_db_trisc1.inc',
        '_out/worker_db_trisc2.inc',
        '_out/nc_tramp.inc',
        '_out/brisc_nc_dec.inc',
        '_out/worker_nc_dec_ncrisc.inc',
        '_out/worker_nc_dec_trisc0.inc',
        '_out/worker_nc_dec_trisc1.inc',
        '_out/worker_nc_dec_trisc2.inc',
        # --- S5A_V2_DECODE ---
        '_out/brisc_nc_dec_b1.inc',
        '_out/worker_nc_dec_b1_ncrisc.inc',
        '_out/worker_nc_dec_b1_trisc0.inc',
        '_out/worker_nc_dec_b1_trisc1.inc',
        '_out/worker_nc_dec_b1_trisc2.inc',
        # --- /S5A_V2_DECODE ---
        '_out/brisc_nc_pf.inc',
        '_out/ncrisc_nc_pf.inc',
        '_out/trisc_nc_pf_0.inc',
        '_out/trisc_nc_pf_1.inc',
        '_out/trisc_nc_pf_2.inc',
        # --- S6_VISION ---
        '_out/brisc_nc_vis.inc',
        '_out/ncrisc_nc_vis.inc',
        '_out/trisc_nc_vis_0.inc',
        '_out/trisc_nc_vis_1.inc',
        '_out/trisc_nc_vis_2.inc',
        # --- /S6_VISION ---
    ]

    cpp_files = ['main.cpp', 'gguf.cpp', 'tokenizer.cpp', 'tensor.cpp', 'requant.cpp', 'tt_backend.cpp', 'unicode.cpp',
                 'nc_convert.cpp', 'nc_runtime.cpp', 'nc_spec_cli.cpp',
                 # --- S6_VISION ---
                 'nc_vis_cli.cpp',
                 # --- /S6_VISION ---
                 # --- S8A_SERVE ---
                 'nc_tekken.cpp',
                 'nc_serve.cpp',
                 # --- /S8A_SERVE ---
                 ]
    library_files = ['chat.cpp', 'json.cpp', 'sampling.cpp', 'serve.cpp', 'session.cpp']
    for file in library_files:
        o_file = f'_out/{file.replace(".cpp", ".o")}'
        ctx.rule(o_file, f'src/{file}', cmd=['g++', *compile_opts, '-MMD', '-c', f'src/{file}', '-o', o_file],
                 depfile=o_file.replace('.o', '.d'))
    o_files = []
    ctx.rule('_out/yyjson.o', 'third_party/yyjson/yyjson.c',
             cmd=['gcc', '-O3', '-march=x86-64-v3', '-MMD', '-c', 'third_party/yyjson/yyjson.c', '-o', '_out/yyjson.o'],
             depfile='_out/yyjson.d')
    o_files.append('_out/yyjson.o')
    ctx.rule('_out/utf8proc.o', 'third_party/utf8proc/utf8proc.c',
             cmd=['gcc', '-O3', '-march=x86-64-v3', '-DUTF8PROC_STATIC', '-MMD', '-c',
                  'third_party/utf8proc/utf8proc.c', '-o', '_out/utf8proc.o'],
             depfile='_out/utf8proc.d')
    o_files.append('_out/utf8proc.o')
    for lf in ('llhttp', 'api', 'http'):
        lo = f'_out/llhttp_{lf}.o'
        ctx.rule(lo, f'third_party/llhttp/src/{lf}.c',
                 cmd=['gcc', '-O3', '-march=x86-64-v3', '-Ithird_party/llhttp/include', '-MMD', '-c',
                      f'third_party/llhttp/src/{lf}.c', '-o', lo],
                 depfile=lo.replace('.o', '.d'))
        o_files.append(lo)
    for file in cpp_files:
        src_file = f'src/{file}'
        o_file = f'_out/{file.replace(".cpp", ".o")}'
        d_file = o_file.replace('.o', '.d')
        inputs = [src_file]
        if file in ('tt_backend.cpp', 'nc_runtime.cpp'):
            inputs += fw_incs
        cmd = ['g++', *compile_opts, '-MMD', '-c', src_file, '-o', o_file]
        ctx.rule(o_file, inputs, cmd=cmd, depfile=d_file)
        o_files += [o_file]

    matvec_objects = []
    for isa in ('v3', 'v4'):
        obj = f'_out/tt_matvec_{isa}.o'
        ctx.rule(obj, 'src/tt_matvec.cpp',
                 cmd=['g++', *compile_opts, f'-march=x86-64-{isa}', '-Wno-psabi', '-MMD',
                      '-c', 'src/tt_matvec.cpp', '-o', obj], depfile=obj.replace('.o', '.d'))
        matvec_objects.append(obj)
    o_files += matvec_objects
    o_files.append('_out/json.o')

    target = '_out/tt-lab'
    ctx.rule(target, o_files, cmd=['g++', *compile_opts, *o_files, '-o', target, '-ldl', '-lpthread'])

    test_o_files = ['_out/tests.o', '_out/tensor.o', '_out/gguf.o', '_out/requant.o', '_out/sampling.o',
                    '_out/session.o', '_out/unicode.o', '_out/json.o', '_out/nc_tekken.o', '_out/utf8proc.o',
                    '_out/yyjson.o', '_out/llhttp_llhttp.o', '_out/llhttp_api.o', '_out/llhttp_http.o']
    ctx.rule('_out/tests.o', 'src/tests.cpp',
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/tests.cpp', '-o', '_out/tests.o'],
             depfile='_out/tests.d')

    target = '_out/test-core'
    ctx.rule(target, test_o_files, cmd=['g++', *compile_opts, *test_o_files, '-o', target, '-lpthread'])

    ctx.rule('_out/serve_test.o', 'tests/serve.cpp',
             cmd=['g++', *compile_opts, '-Isrc', '-MMD', '-c', 'tests/serve.cpp', '-o', '_out/serve_test.o'],
             depfile='_out/serve_test.d')
    serve_objects = ['_out/serve_test.o', '_out/serve.o', '_out/chat.o', '_out/json.o', '_out/sampling.o',
                     '_out/tokenizer.o', '_out/unicode.o', '_out/gguf.o', '_out/tensor.o']
    ctx.rule('_out/test-serve', serve_objects, cmd=['g++', *compile_opts, *serve_objects, '-o', '_out/test-serve'])

    ctx.rule('_out/host_dispatch.o', 'tests/host_dispatch.cpp',
             cmd=['g++', *compile_opts, '-Isrc', '-MMD', '-c', 'tests/host_dispatch.cpp',
                  '-o', '_out/host_dispatch.o'], depfile='_out/host_dispatch.d')
    dispatch_objects = ['_out/host_dispatch.o', '_out/tensor.o', *matvec_objects]
    ctx.rule('_out/test-host-dispatch', dispatch_objects,
             cmd=['g++', *compile_opts, *dispatch_objects, '-o', '_out/test-host-dispatch'])

    sfpi_opts = [
        '-O2', '-std=gnu++20', '-Wall', '-Wextra', '-Werror', '-Wno-unused-parameter',
        '-fno-exceptions', '-fno-rtti', '-fno-threadsafe-statics',
        '-ffreestanding', '-fno-builtin', '-ffp-contract=fast',
        '-mcpu=tt-bh', '-march=rv32imf_zba_zbb_zicsr_zifencei', '-mabi=ilp32f',
    ]
    ctx.rule('_out/kernels_sfpu.inc', ['src/kernels.sfpu', 'tools/sfpu.py'],
             cmd=['python3', 'tools/sfpu.py', 'src/kernels.sfpu', '-o', '_out/kernels_sfpu.inc'])
    ctx.rule('_out/kernels_sfpu.effects', ['src/kernels.sfpu', 'tools/sfpu.py'],
             cmd=['python3', 'tools/sfpu.py', 'src/kernels.sfpu', '--effects', '-o', '_out/kernels_sfpu.effects'])

    def add_fw_bin_inc(name, extra_deps, compile_cmd, check_no_fdiv=True):
        elf = f'_out/{name}.elf'
        binf = f'_out/{name}.bin'
        inc = f'_out/{name}.inc'
        dep = f'_out/{name}.d'
        ctx.rule(elf, extra_deps, cmd=compile_cmd, depfile=dep)
        if check_no_fdiv:
            ctx.rule(binf, elf, cmd=['/bin/sh', '-c',
                                     f'! {sfpi_objdump} -d {elf} | grep -qE "fdiv|fsqrt|fcvt\\.w\\.s.*rtz" '
                                     f'&& {sfpi_objcopy} -O binary {elf} {binf}'])
        else:
            ctx.rule(binf, elf, cmd=[sfpi_objcopy, '-O', 'binary', elf, binf])
        ctx.rule(inc, binf, cmd=['/bin/sh', '-c',
                                 f"od -An -v -t x1 {binf} | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > {inc}"])

    add_fw_bin_inc(
        'brisc',
        ['src/brisc_entry.S', 'src/brisc.cpp', 'src/brisc.ld', '_out/kernels_sfpu.inc'],
        [sfpi_gxx, *sfpi_opts, '-I_out', '-MMD', '-MF', '_out/brisc.d', '-nostdlib',
         '-Wl,-T,src/brisc.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc.elf', 'src/brisc_entry.S', 'src/brisc.cpp'],
    )
    add_fw_bin_inc(
        'erisc_qb2',
        ['src/erisc_entry.S', 'src/erisc_qb2.cpp', 'src/erisc.ld'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/erisc_qb2.d', '-nostdlib',
         '-Wl,-T,src/erisc.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/erisc_qb2.elf', 'src/erisc_entry.S', 'src/erisc_qb2.cpp'],
    )
    add_fw_bin_inc(
        'brisc_mm',
        ['src/brisc_entry.S', 'src/brisc_mm.cpp', 'src/brisc.ld'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/brisc_mm.d', '-nostdlib',
         '-Wl,-T,src/brisc.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_mm.elf', 'src/brisc_entry.S', 'src/brisc_mm.cpp'],
    )
    for t_idx, base_addr in ((0, '0x08000'), (1, '0x0C000'), (2, '0x10000')):
        add_fw_bin_inc(
            f'trisc{t_idx}_mm',
            ['src/trisc_entry.S', 'src/trisc_mm.cpp', 'src/trisc.ld'],
            [sfpi_gxx, *sfpi_opts, '-Isrc', f'-DTT_TRISC_INDEX={t_idx}', '-MMD', '-MF', f'_out/trisc{t_idx}_mm.d',
             '-nostdlib', '-Wl,-T,src/trisc.ld', f'-Wl,--defsym=trisc_base={base_addr}',
             '-Wl,--defsym=trisc_bytes=0x4000', '-Wl,--no-warn-rwx-segments', '-o', f'_out/trisc{t_idx}_mm.elf',
             'src/trisc_entry.S', 'src/trisc_mm.cpp'],
        )
    add_fw_bin_inc(
        'brisc_dram_bench',
        ['src/brisc_entry.S', 'src/brisc_dram_bench.cpp', 'src/brisc.ld'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/brisc_dram_bench.d', '-nostdlib',
         '-Wl,-T,src/brisc.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_dram_bench.elf', 'src/brisc_entry.S', 'src/brisc_dram_bench.cpp'],
    )
    for name, risc_id, base_addr, limit_addr, stack_top in (
        ('worker_db_ncrisc', 1, '0x15F000', '0x167000', '0xFFB02000'),
        ('worker_db_trisc0', 2, '0x167000', '0x16F000', '0xFFB01000'),
        ('worker_db_trisc1', 3, '0x16F000', '0x177000', '0xFFB01000'),
        ('worker_db_trisc2', 4, '0x177000', '0x17D000', '0xFFB01000'),
    ):
        add_fw_bin_inc(
            name,
            ['src/worker_5r_entry.S', 'src/worker_dram_bench.cpp', 'src/worker_5r.ld'],
            [sfpi_gxx, *sfpi_opts, '-Isrc', f'-DWORKER_5R_RISC={risc_id}', f'-DWORKER_5R_STACK_TOP={stack_top}',
             '-MMD', '-MF', f'_out/{name}.d',
             '-nostdlib', '-Wl,-T,src/worker_5r.ld', f'-Wl,--defsym=WORKER_5R_BASE={base_addr}',
             f'-Wl,--defsym=WORKER_5R_LIMIT={limit_addr}',
             '-Wl,--no-warn-rwx-segments', '-o', f'_out/{name}.elf',
             'src/worker_5r_entry.S', 'src/worker_dram_bench.cpp'],
        )
    add_fw_bin_inc(
        'nc_tramp',
        ['src/nc_tramp_entry.S', 'src/nc_tramp.cpp', 'src/nc_tramp.ld'],
        [sfpi_gxx, '-Os', '-std=gnu++20', '-Wall', '-Wextra', '-Werror', '-Wno-unused-parameter',
         '-fno-exceptions', '-fno-rtti', '-fno-threadsafe-statics', '-ffreestanding', '-fno-builtin',
         '-mcpu=tt-bh', '-march=rv32imf_zba_zbb_zicsr_zifencei', '-mabi=ilp32f',
         '-Isrc', '-MMD', '-MF', '_out/nc_tramp.d', '-nostdlib',
         '-Wl,-T,src/nc_tramp.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/nc_tramp.elf', 'src/nc_tramp_entry.S', 'src/nc_tramp.cpp'],
    )
    # --- S5A_V2_DECODE ---
    for mode_suffix, mode_def in (('', '-DNC_DEC_MODE_B8'), ('_b1', '-DNC_DEC_MODE_B1')):
        brisc_name = f'brisc_nc_dec{mode_suffix}'
        add_fw_bin_inc(
            brisc_name,
            ['src/brisc_entry.S', 'src/brisc_nc_dec.cpp', 'src/brisc_nc_dec.ld'],
            [sfpi_gxx, *sfpi_opts, '-Isrc', mode_def, '-MMD', '-MF', f'_out/{brisc_name}.d', '-nostdlib',
             '-Wl,-T,src/brisc_nc_dec.ld', '-Wl,--no-warn-rwx-segments',
             '-o', f'_out/{brisc_name}.elf', 'src/brisc_entry.S', 'src/brisc_nc_dec.cpp'],
        )
        for role, risc_id, base_addr, limit_addr, stack_top in (
            ('ncrisc', 1, '0x157000', '0x15C000', '0xFFB02000'),
            ('trisc0', 2, '0x15C000', '0x163000', '0xFFB01000'),
            ('trisc1', 3, '0x163000', '0x170000', '0xFFB01000'),
            ('trisc2', 4, '0x170000', '0x177000', '0xFFB01000'),
        ):
            w_name = f'worker_nc_dec{mode_suffix}_{role}'
            add_fw_bin_inc(
                w_name,
                ['src/worker_5r_entry.S', 'src/worker_nc_dec.cpp', 'src/worker_5r_dec.ld'],
                [sfpi_gxx, *sfpi_opts, '-Isrc', mode_def, f'-DNC_WORKER_RISC={risc_id}',
                 f'-DWORKER_5R_STACK_TOP={stack_top}', '-MMD', '-MF', f'_out/{w_name}.d',
                 '-nostdlib', '-Wl,-T,src/worker_5r_dec.ld', f'-Wl,--defsym=WORKER_5R_BASE={base_addr}',
                 f'-Wl,--defsym=WORKER_5R_LIMIT={limit_addr}',
                 '-Wl,--no-warn-rwx-segments', '-o', f'_out/{w_name}.elf',
                 'src/worker_5r_entry.S', 'src/worker_nc_dec.cpp'],
            )
    # --- /S5A_V2_DECODE ---
    add_fw_bin_inc(
        'brisc_nc_pf',
        ['src/brisc_entry.S', 'src/brisc_nc_pf.cpp', 'src/brisc_nc.ld'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-DTT_MM_PREFILL_LAYOUT', '-MMD', '-MF', '_out/brisc_nc_pf.d', '-nostdlib',
         '-Wl,-T,src/brisc_nc.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_nc_pf.elf', 'src/brisc_entry.S', 'src/brisc_nc_pf.cpp'],
    )
    # --- S5B_V2_PREFILL ---
    add_fw_bin_inc(
        'ncrisc_nc_pf',
        ['src/worker_5r_entry.S', 'src/ncrisc_nc_pf.cpp', 'src/worker_5r.ld'],
        [sfpi_gxx, *sfpi_opts, '-Os', '-Isrc', '-DTT_MM_PREFILL_LAYOUT', '-DWORKER_5R_STACK_TOP=0xFFB02000',
         '-MMD', '-MF', '_out/ncrisc_nc_pf.d', '-nostdlib', '-Wl,-T,src/worker_5r.ld',
         '-Wl,--defsym=WORKER_5R_BASE=0x157000', '-Wl,--defsym=WORKER_5R_LIMIT=0x15A000',
         '-Wl,--no-warn-rwx-segments', '-o', '_out/ncrisc_nc_pf.elf',
         'src/worker_5r_entry.S', 'src/ncrisc_nc_pf.cpp'],
    )
    for t_idx, base_addr, win_bytes in (
        (0, '0x15A000', '0x8000'),
        (1, '0x162000', '0x10000'),
        (2, '0x172000', '0x5000'),
    ):
        extra_opt = ['-Os'] if t_idx == 1 else []
        add_fw_bin_inc(
            f'trisc_nc_pf_{t_idx}',
            ['src/trisc_entry.S', 'src/trisc_nc_pf.cpp', 'src/trisc.ld'],
            [sfpi_gxx, *sfpi_opts, *extra_opt, '-Isrc', '-DTT_MM_PREFILL_LAYOUT', f'-DTT_TRISC_INDEX={t_idx}',
             '-MMD', '-MF', f'_out/trisc_nc_pf_{t_idx}.d',
             '-nostdlib', '-Wl,-T,src/trisc.ld', f'-Wl,--defsym=trisc_base={base_addr}',
             f'-Wl,--defsym=trisc_bytes={win_bytes}', '-Wl,--no-warn-rwx-segments', '-o', f'_out/trisc_nc_pf_{t_idx}.elf',
             'src/trisc_entry.S', 'src/trisc_nc_pf.cpp'],
        )
    # --- END S5B_V2_PREFILL ---
    # --- S6_VISION ---
    add_fw_bin_inc(
        'brisc_nc_vis',
        ['src/brisc_entry.S', 'src/brisc_nc_vis.cpp', 'src/brisc_nc.ld'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-DTT_MM_PREFILL_LAYOUT', '-MMD', '-MF', '_out/brisc_nc_vis.d', '-nostdlib',
         '-Wl,-T,src/brisc_nc.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_nc_vis.elf', 'src/brisc_entry.S', 'src/brisc_nc_vis.cpp'],
    )
    add_fw_bin_inc(
        'ncrisc_nc_vis',
        ['src/worker_5r_entry.S', 'src/ncrisc_nc_vis.cpp', 'src/worker_5r.ld'],
        [sfpi_gxx, *sfpi_opts, '-Os', '-Isrc', '-DTT_MM_PREFILL_LAYOUT', '-DWORKER_5R_STACK_TOP=0xFFB02000',
         '-MMD', '-MF', '_out/ncrisc_nc_vis.d', '-nostdlib', '-Wl,-T,src/worker_5r.ld',
         '-Wl,--defsym=WORKER_5R_BASE=0x157000', '-Wl,--defsym=WORKER_5R_LIMIT=0x15F000',
         '-Wl,--no-warn-rwx-segments', '-o', '_out/ncrisc_nc_vis.elf',
         'src/worker_5r_entry.S', 'src/ncrisc_nc_vis.cpp'],
    )
    for t_idx, base_addr in ((0, '0x15F000'), (1, '0x167000'), (2, '0x16F000')):
        extra_opt = ['-Os'] if t_idx == 1 else []
        add_fw_bin_inc(
            f'trisc_nc_vis_{t_idx}',
            ['src/trisc_entry.S', 'src/trisc_nc_vis.cpp', 'src/trisc.ld'],
            [sfpi_gxx, *sfpi_opts, *extra_opt, '-Isrc', '-DTT_MM_PREFILL_LAYOUT', f'-DTT_TRISC_INDEX={t_idx}',
             '-MMD', '-MF', f'_out/trisc_nc_vis_{t_idx}.d',
             '-nostdlib', '-Wl,-T,src/trisc.ld', f'-Wl,--defsym=trisc_base={base_addr}',
             '-Wl,--defsym=trisc_bytes=0x8000', '-Wl,--no-warn-rwx-segments', '-o', f'_out/trisc_nc_vis_{t_idx}.elf',
             'src/trisc_entry.S', 'src/trisc_nc_vis.cpp'],
        )
    # --- /S6_VISION ---

    # --- MUSE_GLIMMER_P150 ---
    add_fw_bin_inc(
        'brisc_gl_dec',
        ['src/brisc_entry.S', 'src/brisc_gl_dec.cpp', 'src/brisc_gl_dec.ld', 'src/gl_dec_common.h', 'src/gl_math_rv.h'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/brisc_gl_dec.d', '-nostdlib',
         '-Wl,-T,src/brisc_gl_dec.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_gl_dec.elf', 'src/brisc_entry.S', 'src/brisc_gl_dec.cpp'],
    )
    for role, risc_id, base_addr, limit_addr, stack_top in (
        ('ncrisc', 1, '0x158000', '0x15E000', '0xFFB02000'),
        ('trisc0', 2, '0x15E000', '0x166000', '0xFFB01000'),
        ('trisc1', 3, '0x166000', '0x176000', '0xFFB01000'),
        ('trisc2', 4, '0x176000', '0x17E000', '0xFFB01000'),
    ):
        w_name = f'worker_gl_dec_{role}'
        add_fw_bin_inc(
            w_name,
            ['src/worker_5r_entry.S', 'src/worker_gl_dec.cpp', 'src/worker_5r.ld', 'src/gl_dec_common.h'],
            [sfpi_gxx, *sfpi_opts, '-Isrc', f'-DGL_WORKER_RISC={risc_id}',
             f'-DWORKER_5R_STACK_TOP={stack_top}', '-MMD', '-MF', f'_out/{w_name}.d',
             '-nostdlib', '-Wl,-T,src/worker_5r.ld', f'-Wl,--defsym=WORKER_5R_BASE={base_addr}',
             f'-Wl,--defsym=WORKER_5R_LIMIT={limit_addr}',
             '-Wl,--no-warn-rwx-segments', '-o', f'_out/{w_name}.elf',
             'src/worker_5r_entry.S', 'src/worker_gl_dec.cpp'],
        )
    gl_fw_incs = [
        '_out/brisc_gl_dec.inc',
        '_out/worker_gl_dec_ncrisc.inc',
        '_out/worker_gl_dec_trisc0.inc',
        '_out/worker_gl_dec_trisc1.inc',
        '_out/worker_gl_dec_trisc2.inc',
    ]
    ctx.rule('_out/gl_runtime.o', ['src/gl_runtime.cpp', 'src/gl_runtime.h', 'src/gl_dec_common.h', 'src/gl_spec.h', *gl_fw_incs],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/gl_runtime.cpp', '-o', '_out/gl_runtime.o'],
             depfile='_out/gl_runtime.d')
    ctx.rule('_out/gl_cli.o', ['src/gl_cli.cpp', 'src/gl_runtime.h'],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/gl_cli.cpp', '-o', '_out/gl_cli.o'],
             depfile='_out/gl_cli.d')
    gl_run_objs = ['_out/gl_cli.o', '_out/gl_runtime.o', '_out/tt_backend.o', '_out/requant.o', '_out/tensor.o',
                   '_out/gguf.o', '_out/json.o', '_out/unicode.o', *matvec_objects]
    ctx.rule('_out/glimmer-run', gl_run_objs,
             cmd=['g++', *compile_opts, *gl_run_objs, '-o', '_out/glimmer-run', '-ldl', '-lpthread'])
    ctx.rule('_out/gl_convert.o', ['src/gl_convert.cpp', 'src/gl_spec.h', 'src/nc_ttq.h'],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/gl_convert.cpp', '-o', '_out/gl_convert.o'],
             depfile='_out/gl_convert.d')
    ctx.rule('_out/glimmer-convert', ['_out/gl_convert.o', '_out/requant.o', '_out/yyjson.o'],
             cmd=['g++', *compile_opts, '_out/gl_convert.o', '_out/requant.o', '_out/yyjson.o',
                  '-o', '_out/glimmer-convert', '-lpthread'])

    # Shared library _out/libglimmer_regen.so for ttmx (PIC build)
    gl_pic_srcs = [
        ('gl_c_api', 'src/gl_c_api.cpp', ['src/gl_c_api.h', 'src/gl_runtime.h']),
        ('gl_runtime', 'src/gl_runtime.cpp', ['src/gl_runtime.h', 'src/gl_dec_common.h', 'src/gl_spec.h', *gl_fw_incs]),
        ('tt_backend', 'src/tt_backend.cpp', [*fw_incs]),
        ('requant', 'src/requant.cpp', []),
        ('tensor', 'src/tensor.cpp', []),
        ('gguf', 'src/gguf.cpp', []),
        ('json', 'src/json.cpp', []),
        ('unicode', 'src/unicode.cpp', []),
    ]
    gl_pic_objs = []
    for name, src_path, extra_deps in gl_pic_srcs:
        obj = f'_out/{name}.pic.o'
        ctx.rule(obj, [src_path, *extra_deps],
                 cmd=['g++', *compile_opts, '-fPIC', '-MMD', '-c', src_path, '-o', obj],
                 depfile=f'_out/{name}.pic.d')
        gl_pic_objs.append(obj)
    for isa in ('v3', 'v4'):
        obj = f'_out/tt_matvec_{isa}.pic.o'
        ctx.rule(obj, 'src/tt_matvec.cpp',
                 cmd=['g++', *compile_opts, '-fPIC', f'-march=x86-64-{isa}', '-Wno-psabi', '-MMD',
                      '-c', 'src/tt_matvec.cpp', '-o', obj],
                 depfile=f'_out/tt_matvec_{isa}.pic.d')
        gl_pic_objs.append(obj)
    ctx.rule('_out/libglimmer_regen.so', gl_pic_objs,
             cmd=['g++', *compile_opts, '-shared', *gl_pic_objs, '-o', '_out/libglimmer_regen.so', '-ldl', '-lpthread'])
    # --- /MUSE_GLIMMER_P150 ---

    # --- QWEN4_35B_P150 ---
    add_fw_bin_inc(
        'brisc_q4_dec',
        ['src/brisc_entry.S', 'src/brisc_q4_dec.cpp', 'src/brisc_gl_dec.ld', 'src/q4_dec_common.h', 'src/gl_math_rv.h'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/brisc_q4_dec.d', '-nostdlib',
         '-Wl,-T,src/brisc_gl_dec.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_q4_dec.elf', 'src/brisc_entry.S', 'src/brisc_q4_dec.cpp'],
    )
    for role, risc_id, base_addr, limit_addr, stack_top in (
        ('ncrisc', 1, '0x158000', '0x160000', '0xFFB02000'),
        ('trisc0', 2, '0x160000', '0x16A000', '0xFFB01000'),
        ('trisc1', 3, '0x16A000', '0x175000', '0xFFB01000'),
        ('trisc2', 4, '0x175000', '0x17E000', '0xFFB01000'),
    ):
        w_name = f'worker_q4_dec_{role}'
        add_fw_bin_inc(
            w_name,
            ['src/worker_5r_entry.S', 'src/worker_q4_dec.cpp', 'src/worker_5r.ld', 'src/q4_dec_common.h'],
            [sfpi_gxx, *sfpi_opts, '-Isrc', f'-DQ4_WORKER_RISC={risc_id}',
             f'-DWORKER_5R_STACK_TOP={stack_top}', '-MMD', '-MF', f'_out/{w_name}.d',
             '-nostdlib', '-Wl,-T,src/worker_5r.ld', f'-Wl,--defsym=WORKER_5R_BASE={base_addr}',
             f'-Wl,--defsym=WORKER_5R_LIMIT={limit_addr}',
             '-Wl,--no-warn-rwx-segments', '-o', f'_out/{w_name}.elf',
             'src/worker_5r_entry.S', 'src/worker_q4_dec.cpp'],
        )
    q4_fw_incs = [
        '_out/brisc_q4_dec.inc',
        '_out/worker_q4_dec_ncrisc.inc',
        '_out/worker_q4_dec_trisc0.inc',
        '_out/worker_q4_dec_trisc1.inc',
        '_out/worker_q4_dec_trisc2.inc',
    ]
    ctx.rule('_out/q4_runtime.o', ['src/q4_runtime.cpp', 'src/q4_runtime.h', 'src/q4_dec_common.h', 'src/q4_spec.h', *q4_fw_incs],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/q4_runtime.cpp', '-o', '_out/q4_runtime.o'],
             depfile='_out/q4_runtime.d')
    ctx.rule('_out/q4_cli.o', ['src/q4_cli.cpp', 'src/q4_runtime.h'],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/q4_cli.cpp', '-o', '_out/q4_cli.o'],
             depfile='_out/q4_cli.d')
    q4_run_objs = ['_out/q4_cli.o', '_out/q4_runtime.o', '_out/tt_backend.o', '_out/requant.o', '_out/tensor.o',
                   '_out/gguf.o', '_out/json.o', '_out/unicode.o', *matvec_objects]
    ctx.rule('_out/qwen4-run', q4_run_objs,
             cmd=['g++', *compile_opts, *q4_run_objs, '-o', '_out/qwen4-run', '-ldl', '-lpthread'])

    # Shared library _out/libqwen4_regen.so for Python quality gates and ttmx serve
    ctx.rule('_out/q4_c_api.pic.o', ['src/q4_c_api.cpp', 'src/q4_c_api.h', 'src/q4_runtime.h'],
             cmd=['g++', *compile_opts, '-fPIC', '-MMD', '-c', 'src/q4_c_api.cpp', '-o', '_out/q4_c_api.pic.o'],
             depfile='_out/q4_c_api.pic.d')
    ctx.rule('_out/q4_runtime.pic.o',
             ['src/q4_runtime.cpp', 'src/q4_runtime.h', 'src/q4_dec_common.h', 'src/q4_spec.h', *q4_fw_incs],
             cmd=['g++', *compile_opts, '-fPIC', '-MMD', '-c', 'src/q4_runtime.cpp', '-o', '_out/q4_runtime.pic.o'],
             depfile='_out/q4_runtime.pic.d')
    q4_pic_objs = ['_out/q4_c_api.pic.o', '_out/q4_runtime.pic.o', '_out/tt_backend.pic.o', '_out/requant.pic.o',
                   '_out/tensor.pic.o', '_out/gguf.pic.o', '_out/json.pic.o', '_out/unicode.pic.o',
                   '_out/tt_matvec_v3.pic.o', '_out/tt_matvec_v4.pic.o']
    ctx.rule('_out/libqwen4_regen.so', q4_pic_objs,
             cmd=['g++', *compile_opts, '-shared', *q4_pic_objs, '-o', '_out/libqwen4_regen.so', '-ldl', '-lpthread'])
    # --- /QWEN4_35B_P150 ---

    # --- INKLING2_MINI_P150: 1-chip Blackhole P150 bare-metal Inkling-2-Mini engine ---
    add_fw_bin_inc(
        'brisc_ink_dec',
        ['src/brisc_entry.S', 'src/brisc_ink_dec.cpp', 'src/ink_mt_impl.h', 'src/ink_mtp_impl.h', 'src/ink_prefill64_impl.h', 'src/brisc_gl_dec.ld', 'src/ink_dec_common.h', 'src/gl_math_rv.h'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/brisc_ink_dec.d', '-nostdlib',
         '-Wl,-T,src/brisc_gl_dec.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_ink_dec.elf', 'src/brisc_entry.S', 'src/brisc_ink_dec.cpp'],
    )
    for role, risc_id, base_addr, limit_addr, stack_top in (
        ('ncrisc', 1, '0x158000', '0x160000', '0xFFB02000'),
        ('trisc0', 2, '0x160000', '0x16A000', '0xFFB01000'),
        ('trisc1', 3, '0x16A000', '0x175000', '0xFFB01000'),
        ('trisc2', 4, '0x175000', '0x17E000', '0xFFB01000'),
    ):
        w_name = f'worker_ink_dec_{role}'
        add_fw_bin_inc(
            w_name,
            ['src/worker_5r_entry.S', 'src/worker_ink_dec.cpp', 'src/worker_5r.ld', 'src/ink_dec_common.h'],
            [sfpi_gxx, *sfpi_opts, '-Isrc', f'-DINK_WORKER_RISC={risc_id}',
             f'-DWORKER_5R_STACK_TOP={stack_top}', '-MMD', '-MF', f'_out/{w_name}.d',
             '-nostdlib', '-Wl,-T,src/worker_5r.ld', f'-Wl,--defsym=WORKER_5R_BASE={base_addr}',
             f'-Wl,--defsym=WORKER_5R_LIMIT={limit_addr}',
             '-Wl,--no-warn-rwx-segments', '-o', f'_out/{w_name}.elf',
             'src/worker_5r_entry.S', 'src/worker_ink_dec.cpp'],
        )
    ink_fw_incs = [
        '_out/brisc_ink_dec.inc',
        '_out/worker_ink_dec_ncrisc.inc',
        '_out/worker_ink_dec_trisc0.inc',
        '_out/worker_ink_dec_trisc1.inc',
        '_out/worker_ink_dec_trisc2.inc',
    ]
    ctx.rule('_out/ink_runtime.o', ['src/ink_runtime.cpp', 'src/ink_runtime.h', 'src/ink_dec_common.h', 'src/ink_spec.h', *ink_fw_incs],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/ink_runtime.cpp', '-o', '_out/ink_runtime.o'],
             depfile='_out/ink_runtime.d')
    ctx.rule('_out/ink_cli.o', ['src/ink_cli.cpp', 'src/ink_runtime.h'],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/ink_cli.cpp', '-o', '_out/ink_cli.o'],
             depfile='_out/ink_cli.d')
    ink_run_objs = ['_out/ink_cli.o', '_out/ink_runtime.o', '_out/tt_backend.o', '_out/requant.o', '_out/tensor.o',
                    '_out/gguf.o', '_out/json.o', '_out/unicode.o', *matvec_objects]
    ctx.rule('_out/inkling2-run', ink_run_objs,
             cmd=['g++', *compile_opts, *ink_run_objs, '-o', '_out/inkling2-run', '-ldl', '-lpthread'])

    ctx.rule('_out/ink_c_api.pic.o', ['src/ink_c_api.cpp', 'src/ink_c_api.h', 'src/ink_runtime.h'],
             cmd=['g++', *compile_opts, '-fPIC', '-MMD', '-c', 'src/ink_c_api.cpp', '-o', '_out/ink_c_api.pic.o'],
             depfile='_out/ink_c_api.pic.d')
    ctx.rule('_out/ink_runtime.pic.o',
             ['src/ink_runtime.cpp', 'src/ink_runtime.h', 'src/ink_dec_common.h', 'src/ink_spec.h', *ink_fw_incs],
             cmd=['g++', *compile_opts, '-fPIC', '-MMD', '-c', 'src/ink_runtime.cpp', '-o', '_out/ink_runtime.pic.o'],
             depfile='_out/ink_runtime.pic.d')
    ink_pic_objs = ['_out/ink_c_api.pic.o', '_out/ink_runtime.pic.o', '_out/tt_backend.pic.o', '_out/requant.pic.o',
                    '_out/tensor.pic.o', '_out/gguf.pic.o', '_out/json.pic.o', '_out/unicode.pic.o',
                    '_out/tt_matvec_v3.pic.o', '_out/tt_matvec_v4.pic.o']
    ctx.rule('_out/libinkling2_regen.so', ink_pic_objs,
             cmd=['g++', *compile_opts, '-shared', *ink_pic_objs, '-o', '_out/libinkling2_regen.so', '-ldl', '-lpthread'])
    # --- /INKLING2_MINI_P150 ---

    # --- DIFFUSIONGEMMA_P150: 1-chip Blackhole P150 bare-metal DiffusionGemma-26B-A4B engine ---
    add_fw_bin_inc(
        'brisc_dg',
        ['src/brisc_entry.S', 'src/brisc_dg.cpp', 'src/brisc_gl_dec.ld', 'src/dg_common.h', 'src/gl_math_rv.h'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/brisc_dg.d', '-nostdlib',
         '-Wl,-T,src/brisc_gl_dec.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_dg.elf', 'src/brisc_entry.S', 'src/brisc_dg.cpp'],
    )
    for role, risc_id, base_addr, limit_addr, stack_top in (
        ('ncrisc', 1, '0x158000', '0x160000', '0xFFB02000'),
        ('trisc0', 2, '0x160000', '0x16A000', '0xFFB01000'),
        ('trisc1', 3, '0x16A000', '0x175000', '0xFFB01000'),
        ('trisc2', 4, '0x175000', '0x17E000', '0xFFB01000'),
    ):
        w_name = f'worker_dg_{role}'
        add_fw_bin_inc(
            w_name,
            ['src/worker_5r_entry.S', 'src/worker_dg.cpp', 'src/worker_5r.ld', 'src/dg_common.h', 'src/gl_math_rv.h'],
            [sfpi_gxx, *sfpi_opts, '-Isrc', f'-DDG_WORKER_RISC={risc_id}',
             f'-DWORKER_5R_STACK_TOP={stack_top}', '-MMD', '-MF', f'_out/{w_name}.d',
             '-nostdlib', '-Wl,-T,src/worker_5r.ld', f'-Wl,--defsym=WORKER_5R_BASE={base_addr}',
             f'-Wl,--defsym=WORKER_5R_LIMIT={limit_addr}',
             '-Wl,--no-warn-rwx-segments', '-o', f'_out/{w_name}.elf',
             'src/worker_5r_entry.S', 'src/worker_dg.cpp'],
        )
    dg_fw_incs = [
        '_out/brisc_dg.inc',
        '_out/worker_dg_ncrisc.inc',
        '_out/worker_dg_trisc0.inc',
        '_out/worker_dg_trisc1.inc',
        '_out/worker_dg_trisc2.inc',
    ]
    ctx.rule('_out/dg_runtime.o', ['src/dg_runtime.cpp', 'src/dg_runtime.h', 'src/dg_common.h', *dg_fw_incs],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/dg_runtime.cpp', '-o', '_out/dg_runtime.o'],
             depfile='_out/dg_runtime.d')
    ctx.rule('_out/dg_cli.o', ['src/dg_cli.cpp', 'src/dg_runtime.h'],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/dg_cli.cpp', '-o', '_out/dg_cli.o'],
             depfile='_out/dg_cli.d')
    dg_run_objs = ['_out/dg_cli.o', '_out/dg_runtime.o', '_out/tt_backend.o', '_out/requant.o', '_out/tensor.o',
                   '_out/gguf.o', '_out/json.o', '_out/unicode.o', *matvec_objects]
    ctx.rule('_out/dg-run', dg_run_objs,
             cmd=['g++', *compile_opts, *dg_run_objs, '-o', '_out/dg-run', '-ldl', '-lpthread'])

    ctx.rule('_out/dg_c_api.pic.o', ['src/dg_c_api.cpp', 'src/dg_c_api.h', 'src/dg_runtime.h'],
             cmd=['g++', *compile_opts, '-fPIC', '-MMD', '-c', 'src/dg_c_api.cpp', '-o', '_out/dg_c_api.pic.o'],
             depfile='_out/dg_c_api.pic.d')
    ctx.rule('_out/dg_runtime.pic.o', ['src/dg_runtime.cpp', 'src/dg_runtime.h', 'src/dg_common.h', *dg_fw_incs],
             cmd=['g++', *compile_opts, '-fPIC', '-MMD', '-c', 'src/dg_runtime.cpp', '-o', '_out/dg_runtime.pic.o'],
             depfile='_out/dg_runtime.pic.d')
    dg_pic_objs = ['_out/dg_c_api.pic.o', '_out/dg_runtime.pic.o', '_out/tt_backend.pic.o', '_out/requant.pic.o',
                   '_out/tensor.pic.o', '_out/gguf.pic.o', '_out/json.pic.o', '_out/unicode.pic.o',
                   '_out/tt_matvec_v3.pic.o', '_out/tt_matvec_v4.pic.o']
    ctx.rule('_out/libdg_regen.so', dg_pic_objs,
             cmd=['g++', *compile_opts, '-shared', *dg_pic_objs, '-o', '_out/libdg_regen.so', '-ldl', '-lpthread'])
    # --- /DIFFUSIONGEMMA_P150 ---

    ctx.rule(':build', ['_out/tt-lab', '_out/test-core', '_out/test-serve', '_out/kernels_sfpu.effects'])

    ctx.rule('_out/core-test.stamp', '_out/test-core',
             cmd=['/bin/sh', '-c', '_out/test-core && touch _out/core-test.stamp'], allow_output=True)
    ctx.rule('_out/sfpu-test.stamp', ['tools/sfpu.py', 'src/kernels.sfpu', 'src/ckernel_ops.h'],
             cmd=['/bin/sh', '-c', 'python3 tools/sfpu.py --self-test && touch _out/sfpu-test.stamp'],
             allow_output=True)
    ctx.rule('_out/ab-test.stamp', 'tools/ab.py',
             cmd=['/bin/sh', '-c', 'python3 tools/ab.py --self-test && touch _out/ab-test.stamp'],
             allow_output=True)
    ctx.rule('_out/collectives-test.stamp', ['tools/collectives.py', 'src/constants.h', 'src/tt_backend.cpp'],
             cmd=['/bin/sh', '-c', 'python3 tools/collectives.py --self-test && touch _out/collectives-test.stamp'],
             allow_output=True)
    ctx.rule('_out/host-dispatch-test.stamp', '_out/test-host-dispatch',
             cmd=['/bin/sh', '-c', '_out/test-host-dispatch && touch _out/host-dispatch-test.stamp'],
             allow_output=True)
    ctx.rule('_out/serve-test.stamp', '_out/test-serve',
             cmd=['/bin/sh', '-c', '_out/test-serve && touch _out/serve-test.stamp'], allow_output=True)
    ctx.rule(':test', ['_out/core-test.stamp', '_out/sfpu-test.stamp', '_out/ab-test.stamp',
                       '_out/collectives-test.stamp', '_out/host-dispatch-test.stamp', '_out/serve-test.stamp'])
