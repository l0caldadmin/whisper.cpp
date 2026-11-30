#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

static bool run_case(ggml_backend_t backend, int nq, int nk, int masked_keys, std::vector<float> & output) {
    constexpr int d = 64;
    constexpr int heads = 1;
    ggml_init_params params = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        std::fprintf(stderr, "failed to initialize ggml context\n");
        return false;
    }

    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, nq, heads);
    ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, nk, heads);
    ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, nk, heads);
    ggml_tensor * mask = masked_keys >= 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nk, nq) : nullptr;
    ggml_tensor * result = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / std::sqrt(float(d)), 0.0f, 0.0f);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);

    if (!ggml_backend_supports_op(backend, result)) {
        std::fprintf(stderr, "%s does not support flash attention for nq=%d nk=%d\n",
                     ggml_backend_name(backend), nq, nk);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        std::fprintf(stderr, "%s: failed to allocate tensors\n", ggml_backend_name(backend));
        ggml_free(ctx);
        return false;
    }

    std::vector<float> qdata(size_t(d) * nq * heads);
    std::vector<ggml_fp16_t> kdata(size_t(d) * nk * heads), vdata(kdata.size());
    for (size_t i = 0; i < qdata.size(); ++i) {
        qdata[i] = float(int(i % 29) - 14) / 16.0f;
    }
    for (size_t i = 0; i < kdata.size(); ++i) {
        kdata[i] = ggml_fp32_to_fp16(float(int(i % 31) - 15) / 16.0f);
        vdata[i] = ggml_fp32_to_fp16(float(int(i % 37) - 18) / 16.0f);
    }
    ggml_backend_tensor_set(q, qdata.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, kdata.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, vdata.data(), 0, ggml_nbytes(v));
    if (mask) {
        std::vector<ggml_fp16_t> mdata(size_t(nk) * nq);
        for (int col = 0; col < nq; ++col) {
            for (int row = 0; row < nk; ++row) {
                mdata[size_t(col) * nk + row] = ggml_fp32_to_fp16(
                    row < masked_keys ? -std::numeric_limits<float>::infinity() : 0.0f);
            }
        }
        ggml_backend_tensor_set(mask, mdata.data(), 0, ggml_nbytes(mask));
    }
    const bool success = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (success) {
        output.resize(ggml_nelements(result));
        ggml_backend_tensor_get(result, output.data(), 0, ggml_nbytes(result));
    } else {
        std::fprintf(stderr, "%s: graph computation failed\n", ggml_backend_name(backend));
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return success;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t gpu = ggml_backend_sycl_init(0);
    if (!cpu || !gpu) {
        std::fprintf(stderr, "failed to initialize CPU or SYCL backend\n");
        if (cpu) ggml_backend_free(cpu);
        if (gpu) ggml_backend_free(gpu);
        return 1;
    }
    struct test_case { int nq, nk, masked_keys; };
    const test_case cases[] = {
        { 1500, 1500, -1 }, { 1, 1500, -1 }, { 1, 1, 0 },
        { 1, 256, 0 }, { 1, 448, 0 }, { 1, 448, 384 },
        { 1, 1, 1 }, { 1, 256, 256 }, { 1, 448, 448 },
    };
    bool ok = true;
    for (const auto & c : cases) {
        std::vector<float> expected, actual;
        if (!run_case(cpu, c.nq, c.nk, c.masked_keys, expected) ||
            !run_case(gpu, c.nq, c.nk, c.masked_keys, actual) || actual.size() != expected.size()) {
            ok = false;
            break;
        }
        for (size_t i = 0; i < actual.size(); ++i) {
            if (!std::isfinite(expected[i]) || !std::isfinite(actual[i]) ||
                std::abs(actual[i] - expected[i]) > 0.02f) {
                std::fprintf(stderr, "nq=%d nk=%d masked=%d index=%zu: got %g, expected %g\n",
                             c.nq, c.nk, c.masked_keys, i, actual[i], expected[i]);
                ok = false;
                break;
            }
        }
        if (!ok) break;
    }
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}
