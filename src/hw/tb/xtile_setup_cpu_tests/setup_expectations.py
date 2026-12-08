"""Expected architectural setup events, independent of VCD event detection."""

MASK64 = (1 << 64) - 1


def cfg(a_type, b_type, rows, columns, m, n, k):
    assert a_type in (0, 1) and b_type in (0, 1)
    assert 1 <= rows <= 8 and 1 <= columns <= 8
    assert all(1 <= dimension <= 1023 for dimension in (m, n, k))
    return (a_type | (b_type << 1) | ((rows - 1) << 2)
            | ((columns - 1) << 5) | (m << 8) | (n << 18) | (k << 28))


def expected_events():
    result = []

    def add(case, operation, a, b=0):
        result.append({"case": case, "operation": operation,
                       "src1": a & MASK64, "src2": b & MASK64})

    add("explicit zero points", "zp", 0, 0)
    add("basic setup operations", "ab", 0x100, 0x200)
    add("basic setup operations", "c", 0x300)
    add("basic setup operations", "cfg", cfg(0, 0, 8, 8, 12, 10, 20))
    add("basic setup operations", "zp", -5, 7)
    add("back-to-back and repeated setup", "ab", 0x80001000, 0x80002000)
    add("back-to-back and repeated setup", "ab", 0x80001000, 0x80002000)
    add("back-to-back and repeated setup", "c", 0x80003000)
    add("back-to-back and repeated setup", "cfg", cfg(1, 0, 4, 4, 8, 8, 16))
    add("back-to-back and repeated setup", "zp", -128, 127)
    add("signed low-32-bit zero points", "zp", 0x00000001fffffffb, 0xffffffff00000007)
    add("RV64 pointer retention", "ab", 0x0012345680001000, 0x00abcdef80002000)
    add("RV64 pointer retention", "c", 0x00fedcba80003000)
    add("load-to-setup dependencies", "ab", 0x80005000, 0x80006000)
    add("load-to-setup dependencies", "c", 0x80007000)
    add("full dimension field widths", "cfg", cfg(1, 1, 8, 8, 1023, 1023, 512))
    for _ in range(15):
        add("trained conditional branch", "c", 0x700)
    # The four commands skipped by taken branches contribute NO events.
    add("explicit zero pointers", "ab", 0, 0)
    add("explicit zero pointers", "c", 0)
    add("explicit zero pointers", "zp", 0, 0)
    add("execution after branch skips", "ab", 0x8000a000, 0x8000b000)
    add("execution after branch skips", "c", 0x8000c000)
    return result
