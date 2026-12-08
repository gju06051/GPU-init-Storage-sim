"""Map the fixture's BaM events onto instructions from its executable's PTX."""
import argparse
from bisect import bisect_right
from pathlib import Path
import re

from ptx_lineinfo_map import Mapper

KERNELS = ('gdio_bam_single_probe', 'gdio_bam_shared_probe')


def unique(items, description):
    if len(items) != 1:
        raise ValueError(f'{description}: expected one match, found {len(items)}')
    return items[0]


def source_line(lines, start, end, snippet):
    return unique([i + 1 for i in range(start - 1, end)
                   if lines[i].strip().startswith(snippet)], snippet)


def points(build):
    twin_path = build / 'bam_request_probe.twin.ptx'
    sim_path = unique([p for p in build.glob('bam_request_probe.*.sm_90.ptx')
                       if '.entry gdio_bam_single_probe(' in p.read_text()], 'fixture PTX module')
    mapper = Mapper([(sim_path, twin_path)])
    if mapper.mismatches()[sim_path.name]:
        raise ValueError('Instruction sequence of the line-information twin differs from the executable')
    headers = build / 'sim_bam/bam_include'
    if not headers.is_dir():  # archived fixtures
        headers = build / 'bam_include'
    header = (headers / 'page_cache.h').read_text().splitlines()
    acquire = source_line(header, 1, len(header), 'uint64_t range_d_t<T>::acquire_page(')
    acquire_end = source_line(header, acquire, len(header), '} while (fail);')
    seq = source_line(header, 1, len(header), 'T seq_read(const size_t i) const {')
    seq_end = source_line(header, seq, len(header), 'void seq_write(const size_t i,')
    queue_header = (headers / 'nvm_parallel_queue.h').read_text().splitlines()
    sq_copy = source_line(queue_header, 1, len(queue_header), 'queue_loc[i] = cmd_[i];')
    # Root source lines, including CUDA atomics reported through inlining metadata.
    definitions = [
        ('lookup', 'read_state = pages[index].state.fetch_add(count,', 'atom.add.acquire.', False),
        ('fill_owner', 'uint32_t page_trans = cache.find_slot(', 'ld.', True),
        ('fill_wait', '__nanosleep(ns);', 'nanosleep.', False),
        ('wait_lookup', 'read_state = pages[index].state.load(', 'ld.acquire.', False),
        ('hit', 'uint32_t page_trans = pages[index].offset;', 'ld.u32 ', False),
        ('io_begin', 'read_data(&cache,', '', True),
        ('io_done', 'pages[index].offset = page_trans;', '', True),
        ('publish', 'pages[index].state.fetch_xor(DISABLE_BUSY_ENABLE_VALID,', 'atom.xor.release.', False),
        ('payload', 'ret = ((T*)(r_->get_cache_page_addr(base_master)+subindex))[0];', 'ld.u64 ', False),
    ]
    sites = {}
    for name, snippet, opcode, first in definitions:
        begin, end = (seq, seq_end) if name == 'payload' else (acquire, acquire_end)
        sites[source_line(header, begin, end, snippet)] = (name, opcode, first)
    twin = mapper.twin[sim_path.name]
    sim = mapper.sim[sim_path.name]
    twin_lines = twin_path.read_text().splitlines()
    start_comments = [i + 1 for i, line in enumerate(twin_lines) if '// GDIO_BAM_REQUEST ' in line]
    mapped = []
    for kernel in KERNELS:
        sim_insts = sim.funcs[kernel]
        twin_numbers = [line for line, _, _ in twin.funcs[kernel]]
        start = unique([line for line in start_comments if twin_numbers[0] < line < twin_numbers[-1]],
                       f'{kernel}: request start')
        ordinal = bisect_right(twin_numbers, start)
        candidates = {name: [] for name, _, _, _ in definitions}
        sq_stores = []
        for line, op, _ in sim_insts:
            _, _, file, source, _ = mapper.resolve_chain(sim_path.name, line)
            if file and Path(file).name == 'page_cache.h' and source in sites:
                name, opcode, _ = sites[source]
                if op.startswith(opcode):
                    candidates[name].append(line)
            # nvcc emits several stores for this 64-byte copy. The first
            # writes DW0 at the base of the SQ entry (CID and opcode). Keep
            # this site in each inlined primary/secondary/eviction path.
            if (file and Path(file).name == 'nvm_parallel_queue.h' and source == sq_copy
                    and re.match(r'st\.[\w.]+\s+\[%rd\d+\],', op)):
                sq_stores.append(line)
        if not sq_stores:
            raise ValueError(f'{kernel}: no SQ entry base stores in queue copy')
        events = [('request', sim_insts[ordinal][0])]
        events.extend(('sq_store', line) for line in sq_stores)
        for name, _, first in sites.values():
            matches = candidates[name]
            # Some C++ operations contain multiple PTX instructions. The
            # boundary is issue of the first instruction at that call site.
            match = unique(matches[:1] if first else matches, f'{kernel}: {name}')
            events.append((name, match))
        mapped.extend((sim_path.name, line, name) for name, line in events)
    return mapped


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    args = parser.parse_args()
    result = points(args.build)
    with (args.build / 'warp_points.tsv').open('w') as output:
        output.write('ptx_file\tptx_line\tevent\n')
        for file, line, event in result:
            output.write(f'{file}\t{line}\t{event}\n')
