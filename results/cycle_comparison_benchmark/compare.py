"""Validate both 80-row profiles and rebuild comparison.csv and report.md."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = ['ln1', 'qkv', 'attention', 'out_residual', 'ln2', 'mlp_gelu', 'mlp_out_boundary']
REGIONS = PARTS + ['mlp_expand', 'gelu', 'block']
LABELS = ['1. LayerNorm 1', '2. QKV', '3. Attention', '4. Output projection + residual',
          '5. LayerNorm 2', '6. Expansion + GELU', '7. MLP output + residual + boundary',
          '6a. Expansion', '6b. GELU', 'Block']
BLOCKS = range(8)


def read(name):
    data = {}
    with (HERE / (name + '.csv')).open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = int(row['block']), row['region']
            if key in data or row['case'] != '0' or row['backend'] != name:
                raise ValueError((name, key, 'duplicate or wrong run'))
            i, c = int(row['minstret']), int(row['mcycle'])
            if min(i, c) <= 0 or f'{c/i:.6f}' != row['cpi']:
                raise ValueError((name, key, 'invalid counters or CPI'))
            data[key] = i, c
    if set(data) != {(b, r) for b in BLOCKS for r in REGIONS}:
        raise ValueError(name + ': unexpected block or region coverage')
    for b in BLOCKS:
        for values in zip(*(data[b, r] for r in REGIONS)):
            if sum(values[:7]) > values[9] or sum(values[7:9]) > values[5]:
                raise ValueError((name, b, 'invalid nested interval'))
    return data


def totals(data, regions, blocks=BLOCKS):
    return tuple(map(sum, zip(*(data[b, r] for b in blocks for r in regions))))


def main():
    scalar, custom = read('scalar'), read('xtile-xreqr')
    out = ['# CV-Wally cycle comparison by transformer part', '',
           'One 32-token input (case 0) passes through blocks 0–7. The [scalar](scalar.csv) and [XTile + XRequant](xtile-xreqr.csv) profiles each contain 80 intervals. Both files passed coverage, counter, CPI and nesting checks.', '',
           '## 1. Where cycles are spent', '',
           'Each row sums a part across eight blocks. Speedup is scalar cycles divided by accelerated cycles. Each share uses that backend’s sum of Parts 1–7.', '',
           '| Part | Scalar cycles | Scalar share | Accelerated cycles | Accelerated share | Speedup | Cycles saved |',
           '|---|---:|---:|---:|---:|---:|---:|']
    rows = []
    for block in [*BLOCKS, 'all']:
        blocks = BLOCKS if block == 'all' else [block]
        sc = totals(scalar, PARTS, blocks)[1]
        ac = totals(custom, PARTS, blocks)[1]
        for r in REGIONS + ['sum_parts']:
            regions = PARTS if r == 'sum_parts' else [r]
            i, c = totals(scalar, regions, blocks)
            j, a = totals(custom, regions, blocks)
            rows.append([block, r, i, c, f'{c/i:.6f}', j, a, f'{a/j:.6f}', c-a, f'{c/a:.6f}',
                         f'{100*c/sc:.6f}' if r != 'block' else '',
                         f'{100*a/ac:.6f}' if r != 'block' else ''])
    with (HERE / 'comparison.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('block region scalar_minstret scalar_mcycle scalar_cpi accelerated_minstret accelerated_mcycle accelerated_cpi cycles_saved speedup scalar_share_pct accelerated_share_pct'.split())
        w.writerows(rows)
    def counts(r, blocks=BLOCKS):
        names = PARTS if r == 'sum_parts' else [r]
        return (*totals(scalar, names, blocks), *totals(custom, names, blocks))
    for name, r in zip(LABELS[:7] + ['**Sum of parts**'], PARTS + ['sum_parts']):
        i, c, j, a = counts(r)
        out.append(f'| {name} | {c:,} | {c/sc:.2%} | {a:,} | {a/ac:.2%} | {c/a:.2f}× | {c-a:,} |')
    out += ['', '## 2. Inside Part 6', '',
            'Expansion and GELU are measured inside Part 6. Their parent includes the time between the two calls. These subintervals never enter the total a second time.', '',
            '| Operation | Scalar cycles | Share of scalar Part 6 | Accelerated cycles | Share of accelerated Part 6 | Speedup |',
            '|---|---:|---:|---:|---:|']
    _, p, _, q = counts('mlp_gelu')
    for name, r in zip(LABELS[7:9], REGIONS[7:9]):
        _, c, _, a = counts(r)
        out.append(f'| {name} | {c:,} | {c/p:.2%} | {a:,} | {a/q:.2%} | {c/a:.2f}× |')
    out += ['', '## 3. Retired instructions and CPI', '',
            'CPI is summed mcycle divided by summed minstret for the same intervals. All values here come from the instrumented RTL run.', '',
            '| Region | Scalar instructions | Scalar CPI | Accelerated instructions | Accelerated CPI |',
            '|---|---:|---:|---:|---:|']
    for name, r in zip(LABELS[:9]+['**Sum of Parts 1–7**'],REGIONS[:9]+['sum_parts']):
        i, c, j, a = counts(r)
        out.append(f'| {name} | {i:,} | {c/i:.3f} | {j:,} | {a/j:.3f} |')
    out += ['', '## 4. Individual blocks', '',
            'The outer block timer spans all seven parts and their instrumentation. Boundary checks occur after that timer stops. The last column uses the sum of seven part intervals within each accelerated block.', '',
            '| Block | Scalar cycles | Scalar CPI | Accelerated cycles | Accelerated CPI | Speedup | GELU share |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for b in BLOCKS:
        i, c, j, a = counts('block', [b])
        share = custom[b,'gelu'][1]/totals(custom,PARTS,[b])[1]
        out.append(f'| {b} | {c:,} | {c/i:.3f} | {a:,} | {a/j:.3f} | {c/a:.3f}× | {share:.2%} |')
    _, c, _, a = counts('block')
    out += ['', f'Outer block intervals total {c:,} scalar cycles and {a:,} accelerated cycles. They exceed the summed parts by {c-sc:,} and {a-ac:,} cycles respectively.', '',
            'Use the [independent whole-chain run](../../tests/sw/full/README.md#recorded-runs) for end-to-end speedup. See [cycle analysis](../../docs/cycle_analysis.md) for interpretation and [comparison.csv](comparison.csv) for every block and region. Run `python3 results/cycle_comparison_benchmark/compare.py` from the project root to rebuild both outputs from the included CSVs.','']
    (HERE/'report.md').write_text('\n'.join(out))


if __name__ == '__main__':
    main()
