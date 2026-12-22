#include "torch_npu/csrc/framework/OpCommand.h"
#include <cstdint>
#include <cstdio>
#include <exception>
using Launch = void (*)(void *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                        uint8_t *, uint8_t *, uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t);

extern "C" int dpa_queue(const char *label, Launch fn, void *stream, uint8_t *c, uint8_t *k,
                         uint8_t *x, uint8_t *w, uint8_t *wp, uint8_t *s, uint8_t *z, uint8_t *d,
                         uint8_t *count, uint32_t m, uint32_t bins, uint32_t group,
                         uint32_t blocks) {
    try {
        at_npu::native::OpCommand cmd;
        cmd.Name(label)
            .SetCustomHandler([=]() -> int {
                fn(stream, c, k, x, w, wp, s, z, d, count, m, bins, group, blocks);
                return 0;
            })
            .Run();
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "dpa_queue failed: %s\n", e.what());
        return 1;
    }
}
