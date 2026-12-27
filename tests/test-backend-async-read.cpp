// Async reads of device tensors into the pinned host memory of each GPU backend.
//
// Without arguments, this checks the results: it queues graphs that overwrite a tensor and reads the tensor after each
// one, without synchronizing in between, so each read must wait for its own graph and later work must wait for the read.
//
// With "perf", it times the reads instead.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static ggml_context_ptr make_context() {
    ggml_init_params params = {
        /* .mem_size   = */ 16*ggml_tensor_overhead() + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    return ggml_context_ptr(ggml_init(params));
}

// x += 1 in each graph, and an upload in the middle that replaces x
static bool test_order(ggml_backend_t backend, ggml_backend_buffer_type_t host_buft, size_t size) {
    const int     n_graphs = 24;
    const int64_t n        = (int64_t) (size/sizeof(float));

    ggml_context_ptr ctx = make_context();
    ggml_tensor * x   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    ggml_tensor * one = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    ggml_cgraph * gf  = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, ggml_add_inplace(ctx.get(), x, one));

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(host_buft, size*(n_graphs + 1)));
    if (!buf || !host) {
        printf("  %6zu KB: allocation failed\n", size/1024);
        return false;
    }
    float * results = (float *) ggml_backend_buffer_get_base(host.get());
    float * upload  = results + n*n_graphs;

    const std::vector<float> zeros(n, 0.0f);
    const std::vector<float> ones (n, 1.0f);
    ggml_backend_tensor_set(one, ones.data(), 0, size);
    std::fill(upload, upload + n, 100.0f);

    int n_wrong = 0;
    const int n_rounds = 4;
    for (int round = 0; round < n_rounds; round++) {
        ggml_backend_tensor_set(x, zeros.data(), 0, size);
        std::fill(results, results + n*n_graphs, -1.0f);

        for (int i = 0; i < n_graphs; i++) {
            if (i == n_graphs/2) {
                ggml_backend_tensor_set_async(backend, x, upload, 0, size);
            }
            ggml_backend_graph_compute_async(backend, gf);
            ggml_backend_tensor_get_async(backend, x, results + n*i, 0, size);
            if (i % 5 == 0) {
                // two reads in a row
                ggml_backend_tensor_get_async(backend, x, results + n*i, 0, size);
            }
        }
        ggml_backend_synchronize(backend);

        for (int i = 0; i < n_graphs; i++) {
            const float   expected = i < n_graphs/2 ? i + 1.0f : 100.0f + (i - n_graphs/2) + 1.0f;
            const float * result   = results + n*i;
            n_wrong += !std::all_of(result, result + n, [=](float v) { return v == expected; });
        }
    }
    printf("  %6zu KB: %d of %d reads wrong: %s\n", size/1024, n_wrong, n_rounds*n_graphs, n_wrong == 0 ? "OK" : "FAIL");
    return n_wrong == 0;
}

static double median(std::vector<int64_t> & v) {
    std::sort(v.begin(), v.end());
    return (double) v[v.size()/2];
}

static bool perf(ggml_backend_t backend, ggml_backend_buffer_type_t host_buft, size_t size) {
    const int     n_warmup = 300;
    const int     n_iters  = 700;
    const int64_t n        = (int64_t) (size/sizeof(float));

    ggml_context_ptr ctx = make_context();
    ggml_tensor * a  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    ggml_tensor * b  = ggml_scale(ctx.get(), a, 2.0f);
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, b);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(host_buft, size));
    if (!buf || !host) {
        printf("%9.2f | allocation failed\n", size/1048576.0);
        return false;
    }
    const std::vector<float> ones(n, 1.0f);
    ggml_backend_tensor_set(a, ones.data(), 0, size);
    void * dst = ggml_backend_buffer_get_base(host.get());

    std::vector<int64_t> t_graph;
    std::vector<int64_t> t_async;
    for (int i = 0; i < n_warmup + n_iters; i++) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_graph_compute_async(backend, gf);
        ggml_backend_tensor_get_async(backend, b, dst, 0, size);
        ggml_backend_synchronize(backend);
        const int64_t t1 = ggml_time_us();
        ggml_backend_tensor_get_async(backend, b, dst, 0, size);
        ggml_backend_synchronize(backend);
        const int64_t t2 = ggml_time_us();
        if (i >= n_warmup) {
            t_graph.push_back(t1 - t0);
            t_async.push_back(t2 - t1);
        }
    }
    const double us = std::max(median(t_async), 1.0);
    printf("%9.2f | %17.0f | %10.0f | %6.1f\n", size/1048576.0, median(t_graph), us, size/us/1000.0);
    fflush(stdout);
    return true;
}

int main(int argc, char ** argv) {
    bool         run_perf = false;
    const char * device   = nullptr;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "perf") == 0) {
            run_perf = true;
        } else if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            device = argv[++i];
        } else {
            printf("usage: %s [perf] [-b <device>]\n", argv[0]);
            return 1;
        }
    }

    ggml_time_init();
    ggml_backend_load_all();

    bool ok       = true;
    int  n_tested = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (device ? strcmp(device, ggml_backend_dev_name(dev)) != 0 : ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (!host_buft) {
            printf("%s: no pinned host memory, skipped\n", ggml_backend_dev_name(dev));
            continue;
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        if (!backend) {
            printf("%s: failed to initialize\n", ggml_backend_dev_name(dev));
            ok = false;
            continue;
        }
        n_tested++;
        printf("%s: %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        if (run_perf) {
            printf("size (MB) | graph + read (us) |  read (us) |   GB/s\n");
            for (size_t kb : { 256, 512, 1024, 1536, 2048, 2560, 3072, 4096, 6144, 8192, 12288, 16384 }) {
                ok = perf(backend.get(), host_buft, kb*1024) && ok;
            }
        } else {
            for (size_t kb : { 64, 1024, 3000, 8192 }) {
                ok = test_order(backend.get(), host_buft, kb*1024) && ok;
            }
        }
    }
    if (device && n_tested == 0) {
        printf("device %s not found or not usable\n", device);
        return 1;
    }
    printf("%d devices tested: %s\n", n_tested, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
