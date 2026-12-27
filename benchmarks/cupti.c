/* CUDA 12.6 CUPTI kernel activity for our own benchmark executables.
 * See reproduce.md for the optional build and single-command setup. */
#include <cupti_activity.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

static FILE *output;

static void check(CUptiResult status) {
    if (status != CUPTI_SUCCESS) {
        const char *why = "unknown";
        cuptiGetResultString(status, &why);
        fprintf(stderr, "CUPTI error %d (%s)\n", status, why);
        abort();
    }
}

static void CUPTIAPI allocate(uint8_t **data, size_t *size, size_t *max_records) {
    *max_records = 0;
    *size = 1u << 21;
    *data = malloc(*size);
    if (!*data) abort();
}

static void CUPTIAPI collect(CUcontext ctx, uint32_t stream, uint8_t *buf,
                             size_t capacity, size_t size) {
    (void)capacity;
    CUpti_Activity *record = NULL;
    while (size) {
        CUptiResult status = cuptiActivityGetNextRecord(buf, size, &record);
        if (status == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        check(status);
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const CUpti_ActivityKernel9 *k = (const CUpti_ActivityKernel9 *) record;
        fprintf(output, "%u\t%" PRIu64 "\t%u\t%u\t%" PRIu64 "\t%" PRIu64
                        "\t%" PRIu64 "\t%d\t%u\t%d\t%u\t%s\n",
                k->graphId, k->graphNodeId, k->streamId, k->correlationId,
                k->start, k->end, (uint64_t)k->gridX * k->gridY * k->gridZ,
                k->blockX * k->blockY * k->blockZ,
                k->registersPerThread, k->staticSharedMemory + k->dynamicSharedMemory,
                k->localMemoryPerThread, k->name);
    }
    size_t lost = 0;
    check(cuptiActivityGetNumDroppedRecords(ctx, stream, &lost));
    if (lost) {
        fprintf(stderr, "incomplete trace, %zu missing records\n", lost);
        abort();
    }
    free(buf);
}

static void finish(void) {
    check(cuptiActivityFlushAll(0));
    if (ferror(output) || fclose(output)) abort();
}

int InitializeInjection(void) {
    const char *path = getenv("MICROMOJO_KERNEL_TRACE");
    if (!path) return 0;
    output = fopen(path, "wx");
    if (!output) {
        perror(path);
        abort();
    }
    fputs("graph\tnode\tstream\tcall\tstart\tend\tblocks\tthreads\t"
          "registers\tshared\tlocal\tname\n", output);
    check(cuptiActivityRegisterCallbacks(allocate, collect));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    if (atexit(finish)) abort();
    return 1;
}
