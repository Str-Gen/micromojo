#include <errno.h>
#include <stdio.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 3) return 2;

    // Fork after exec so a large benchmark orchestrator cannot inflate RSS.
    struct timespec start, end;
    if (clock_gettime(CLOCK_MONOTONIC, &start) < 0) return 2;
    pid_t child = fork();
    if (child < 0) {
        perror("fork");
        return 2;
    }
    if (child == 0) {
        execvp(argv[2], argv + 2);
        perror(argv[2]);
        _exit(127);
    }

    struct rusage usage;
    int status;
    while (wait4(child, &status, 0, &usage) < 0) {
        if (errno == EINTR) continue;
        perror("wait4");
        return 2;
    }
    if (!WIFEXITED(status)) {
        fprintf(stderr, "%s terminated by signal %d\n", argv[2], WTERMSIG(status));
        return 2;
    }
    if (WEXITSTATUS(status)) return WEXITSTATUS(status);
    if (clock_gettime(CLOCK_MONOTONIC, &end) < 0) return 2;

    double elapsed_ms = (end.tv_sec - start.tv_sec) * 1000.0
                      + (end.tv_nsec - start.tv_nsec) / 1000000.0;
    FILE *metrics = fopen(argv[1], "w");
    if (!metrics) {
        perror(argv[1]);
        return 2;
    }
    fprintf(metrics, "%.6f %ld\n", elapsed_ms, usage.ru_maxrss);
    return fclose(metrics) != 0;
}
