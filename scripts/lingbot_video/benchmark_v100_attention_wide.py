"""Phase 49: retain 128 query rows with 16 single-group warps per CTA."""

import benchmark_v100_attention_diagnostics as diagnostics
import benchmark_v100_attention_occupancy as pilot

PREFETCH = "bm128-t512-prefetch"
DIRECT = "bm128-t512-direct"
NAMES = (pilot.BASELINE, PREFETCH, DIRECT)


def generate(source, direct=False):
    """Retain 128x128 query/key tiling and separate Q/K/V buffers."""
    derived = diagnostics.generate_direct(source) if direct else pilot.generate(source, False, 1)
    start = derived.index("template <int kHeadDim>\nstruct FlashRegPSmem")
    end = derived.index("template <int kHeadDim, bool kCausal>\nOnecatStatus launch_impl", start)
    x = derived[start:end]
    replace = pilot.replace_exact
    x = replace(x, "Q[64][kHeadDim]", "Q[128][kHeadDim]")
    x = replace(x, "constexpr int32_t kBM = 64;", "constexpr int32_t kBM = 128;")
    x = replace(x, "__launch_bounds__(256, 2)" if direct else "__launch_bounds__(256, 1)", "__launch_bounds__(512, 1)")
    x = replace(x, "256 / kCols8;  // 16 (D=128), 32 (D=64)", "512 / kCols8;  // 32 (D=128), 64 (D=64)")
    x = replace(x, "8 (D=128), 4 (D=64)", "4 (D=128), 2 (D=64)")
    x = replace(x, "(seq + 63) / 64", "(seq + 127) / 128")
    x = replace(x, "<<<grid, 256, kSmemBytes, cu>>>", "<<<grid, 512, kSmemBytes, cu>>>")
    if direct:
        # Distinct K/V buffers make the two alias-only barriers unnecessary:
        # the existing after-V and after-K barriers fence readers and writers.
        x = replace(x, "  alignas(16) __half K[128][kHeadDim];\n", "  alignas(16) __half K[128][kHeadDim];\n  alignas(16) __half V[128][kHeadDim];\n")
        x = replace(x, "&sm.K[r][v_c8_swz * 8]", "&sm.V[r][v_c8_swz * 8]")
        x = replace(x, "&sm.K[k0 + v_k_sub][0]", "&sm.V[k0 + v_k_sub][0]")
        x = replace(x, "&sm.K[k0 + 4 + v_k_sub][0]", "&sm.V[k0 + 4 + v_k_sub][0]")
        x = replace(x, "    __syncthreads();  // All warps finished reading K.\n", "", 2)
        x = replace(x, "    __syncthreads();  // All warps finished reading V.\n", "")
    return derived[:start] + x + derived[end:]


def build(out):
    """Build new pilots next to the result directory; never replace control."""
    local = out.with_name("." + out.name + "-build")
    local.mkdir()
    source = pilot.SOURCE.read_text()
    builds = {}
    for name in NAMES[1:]:
        builds[name] = diagnostics.build(out, local, name, generate(source, direct=name == DIRECT), source)
    return builds
