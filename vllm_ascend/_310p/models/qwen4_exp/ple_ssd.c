// SPDX-License-Identifier: Apache-2.0
// 只读 BF16 表。每个进程复用一个 Linux AIO 上下文，调用者持锁，不跨请求保存输出地址。
#define _GNU_SOURCE
#include <errno.h>
#include <linux/aio_abi.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

enum { DEPTH = 64, BLOCK = 4096, ROW = 256 };

struct reader {
    aio_context_t ctx;
    unsigned char *data;
    struct iocb cb[DEPTH];
    struct iocb *queue[DEPTH];
    struct io_event events[DEPTH];
    size_t start[DEPTH + 1];
};

void ple_close(struct reader *r) {
    if (!r) return;
    // 错误路径上先等待所有未完成的请求，避免内核仍在写已释放的缓冲区。
    if (r->ctx && syscall(SYS_io_destroy, r->ctx) < 0) return;
    free(r->data);
    free(r);
}

struct reader *ple_open(void) {
    struct reader *r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    int err = posix_memalign((void **)&r->data, 65536, DEPTH * 2 * BLOCK);
    if (err || syscall(SYS_io_setup, DEPTH, &r->ctx) < 0) {
        int saved = err ? err : errno;
        ple_close(r);
        errno = saved;
        return NULL;
    }
    return r;
}

// 输入按文件、绝对字节偏移排序。起点落在同一 4 KiB 块的行合并提交，跨界行连读下一块。
// 非负返回值统计实际提交的块数，错误时整个批次交给原 safetensors 路径重读。
int64_t ple_read(struct reader *r, const int32_t *fds, const int64_t *offsets,
                 size_t count, unsigned char *out) {
    size_t cur = 0;
    int64_t blocks = 0;
    if (!r || !r->ctx || !fds || !offsets || !out || count > SIZE_MAX / ROW) return -EINVAL;
    while (cur < count) {
        int n = 0;
        while (n < DEPTH && cur < count) {
            size_t first = cur++;
            if (fds[first] < 0 || offsets[first] < 0 || offsets[first] > INT64_MAX - BLOCK * 2)
                return -EINVAL;
            int64_t base = offsets[first] & -(int64_t)BLOCK;
            while (cur < count && fds[cur] == fds[first] && offsets[cur] >= offsets[cur - 1]
                   && offsets[cur] < base + BLOCK) ++cur;
            int bytes = offsets[cur - 1] - base + ROW <= BLOCK ? BLOCK : BLOCK * 2;
            r->start[n] = first;
            struct iocb *op = r->queue[n] = &r->cb[n];
            memset(op, 0, sizeof(*op));
            op->aio_data = n;
            op->aio_lio_opcode = IOCB_CMD_PREAD;
            op->aio_fildes = fds[first];
            op->aio_buf = (uintptr_t)(r->data + n * 2 * BLOCK);
            op->aio_nbytes = bytes;
            op->aio_offset = base;
            blocks += bytes / BLOCK;
            ++n;
        }
        r->start[n] = cur;
        int sent = 0, done = 0;
        while (done < n) {
            if (sent < n) {
                long rc = syscall(SYS_io_submit, r->ctx, n - sent, r->queue + sent);
                if (rc > 0) sent += (int)rc;
                else if (rc < 0 && errno == EINTR) continue;
                else if (rc < 0 && errno != EAGAIN) return -errno;
                else if (done == sent) return -EAGAIN;
            }
            long got = syscall(SYS_io_getevents, r->ctx, 1L, (long)(sent - done), r->events, NULL);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return got == 0 ? -EIO : -errno;
            for (long j = 0; j < got; ++j) {
                const struct io_event *ev = &r->events[j];
                if (ev->data >= (uint64_t)n || ev->res2) return -EIO;
                if (ev->res < 0) return ev->res;
                size_t i = ev->data;
                for (size_t k = r->start[i]; k < r->start[i + 1]; ++k) {
                    int64_t skip = offsets[k] - r->cb[i].aio_offset;
                    // 最后一个块可能读到文件尾，只要目标行完整即可。
                    if (skip < 0 || skip >= BLOCK || ev->res < skip + ROW) return -EIO;
                    memcpy(out + k * ROW, r->data + i * 2 * BLOCK + skip, ROW);
                }
            }
            done += (int)got;
        }
    }
    return blocks;
}
