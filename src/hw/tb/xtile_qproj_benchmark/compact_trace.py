"""Read rising-edge, pre-update records from the supplied testbench monitor."""
from vcd_stream import CheckError


def trace_edges(path, required):
    with path.open('r',encoding='ascii') as stream:
        if stream.readline().strip() != '# XTILE_COMPACT_TRACE_V1':
            raise CheckError('Missing compact trace header; install testbench support and rebuild')
        fields=stream.readline().strip().split()
        if fields[:2] != ['#','fields'] or fields[2:] != ['cycle',*required]:
            raise CheckError('Compact trace schema mismatch')
        previous=0
        for line in stream:
            if not line.strip() or line.startswith('#'): continue
            values=line.split()
            if len(values) != len(required)+1: raise CheckError('Truncated compact trace record')
            cycle=int(values[0],10)
            if cycle <= previous: raise CheckError('Trace clock numbers are not increasing')
            previous=cycle
            def binary(value):
                if 'x' in value.lower() or 'z' in value.lower(): return 'x'
                return format(int(value,16),'b')
            yield cycle,dict(zip(required,map(binary,values[1:])))
