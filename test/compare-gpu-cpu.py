#!/usr/bin/env python3
"""Compares the output of the CUDA generator (-gpu) with the CPU generator, value by value, over many settings.

usage: compare-gpu-cpu.py <msdf-atlas-gen> --latin <font> [--cjk <font>] [--reference <msdf-atlas-gen>]

--latin      font with Latin characters, e.g. NotoSans-Regular.ttf (takes a minute or so)
--cjk        font with Chinese characters, e.g. NotoSansSC-Regular.otf (adds the large atlases; a few minutes, several GB of memory)
--reference  program that makes the CPU output, e.g. a build of the original project (default: the same program without -gpu)

Fails if any 8-bit value or the JSON layout differs, or if a 32-bit float value differs by more than 2e-6.
"""
import argparse, array, os, subprocess, sys, tempfile

FLOAT_TOLERANCE = 2e-6

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('program')
parser.add_argument('--latin', required=True)
parser.add_argument('--cjk')
parser.add_argument('--reference')
args = parser.parse_args()


def charset(name, lines):
    path = os.path.join(tmp, name)
    with open(path, 'w') as f:
        f.write('\n'.join(lines)+'\n')
    return path


def gb2312():
    """ASCII and the 6763 Chinese characters of the GB 2312 standard"""
    lines = ['[0x20, 0x7e]']
    for high in range(0xb0, 0xf8):
        for low in range(0xa1, 0xff):
            try:
                lines.append('0x%x' % ord(bytes([high, low]).decode('gb2312')))
            except UnicodeDecodeError:
                pass
    return lines


def configurations():
    latin, uniform = ['-font', args.latin], ['-uniformgrid']
    both = ['bin', 'binfloat']
    yield both, 'Latin defaults', latin+['-type', 'msdf']
    yield both, 'Latin all glyphs', latin+uniform+['-allglyphs', '-type', 'msdf']
    yield both, 'Latin all glyphs mtsdf', latin+uniform+['-allglyphs', '-type', 'mtsdf']
    yield both, 'single glyph', latin+['-chars', "'i'", '-type', 'msdf']
    for size, kind in (('5', 'msdf'), ('8', 'mtsdf'), ('33.7', 'msdf'), ('300', 'msdf')):
        yield both, 'size %s %s' % (size, kind), latin+['-size', size, '-type', kind]
    yield both, 'wide range mtsdf', latin+['-size', '40', '-pxrange', '24', '-type', 'mtsdf']
    yield both, 'y origin top', latin+['-yorigin', 'top', '-type', 'msdf']
    for strategy in ('inktrap', 'distance'):
        yield both, strategy+' edge coloring', latin+['-coloringstrategy', strategy, '-type', 'msdf']
    yield both, 'seed 7', latin+['-seed', '7', '-type', 'msdf']
    for mode in ('disabled', 'distance-fast', 'edge-fast', 'auto-fast', 'auto-full', 'auto-mixed'):
        yield both, 'error correction '+mode, latin+['-errorcorrection', mode, '-type', 'msdf']
    yield ['bin'], 'Latin all glyphs size 64', latin+uniform+['-allglyphs', '-size', '64', '-type', 'msdf']
    if args.cjk:
        cjk = ['-font', args.cjk, '-uniformgrid', '-nokerning', '-charset']
        common = cjk+[charset('gb2312.txt', gb2312())]
        ideographs = cjk+[charset('ideographs.txt', ['[0x20, 0x7e]', '[0x3400, 0x4dbf]', '[0x4e00, 0x9fff]'])]
        yield both, 'GB 2312 size 27 mtsdf', common+['-size', '27', '-type', 'mtsdf']
        for size in ('16', '21', '24', '32', '37.5', '40', '48', '56', '64', '72', '96'):
            yield both, 'GB 2312 size '+size, common+['-size', size, '-type', 'msdf']
        for size in ('24', '32', '48', '64'):
            yield both if size == '48' else ['bin'], 'all ideographs size '+size, ideographs+['-size', size, '-type', 'msdf']


def generate(program, options, fmt, name):
    image, layout = os.path.join(tmp, name+'.'+fmt), os.path.join(tmp, name+'.json')
    for path in (image, layout):
        if os.path.exists(path):
            os.remove(path)
    result = subprocess.run([program]+options+['-format', fmt, '-imageout', image, '-json', layout], capture_output=True, text=True)
    if result.returncode or not os.path.exists(image):
        sys.exit('%s failed:\n%s%s' % (' '.join([program]+options), result.stdout, result.stderr))
    if '-gpu' in options and 'using the CPU instead' in result.stderr:
        sys.exit('The GPU generator was not used: '+result.stderr)
    values = array.array('B' if fmt == 'bin' else 'f')
    with open(image, 'rb') as f:
        values.frombytes(f.read())
    with open(layout, 'rb') as f:
        return values, f.read()


failures = 0
totals = {'bin': [0, 0, 0, 0.], 'binfloat': [0, 0, 0, 0.]}
with tempfile.TemporaryDirectory() as tmp:
    for formats, name, options in configurations():
        for fmt in formats:
            cpu, cpuLayout = generate(args.reference or args.program, options, fmt, 'cpu')
            gpu, gpuLayout = generate(args.program, options+['-gpu'], fmt, 'gpu')
            different, largest = 0, 0.
            if len(cpu) != len(gpu):
                sys.exit(name+': different image sizes')
            if cpu != gpu:
                for a, b in zip(cpu, gpu):
                    if a != b:
                        different += 1
                        largest = max(largest, abs(a-b))
            ok = cpuLayout == gpuLayout and largest <= (0 if fmt == 'bin' else FLOAT_TOLERANCE)
            failures += not ok
            total = totals[fmt]
            total[:] = total[0]+1, total[1]+len(cpu), total[2]+different, max(total[3], largest)
            print('%-6s %-32s %-9s %11d values, %6d different, largest difference %.3g' % ('ok' if ok else 'FAILED', name, fmt, len(cpu), different, largest), flush=True)
for fmt, total in totals.items():
    print('%s: %d configurations, %d values, %d different, largest difference %.3g' % (fmt, *total))
sys.exit(1 if failures else 0)
