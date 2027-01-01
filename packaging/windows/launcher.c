/* Self-unpacking Windows launcher for Elmer Studio.
 *
 * A one-folder build is appended to this executable by packaging/windows/pack.py.
 * On first start the payload is verified (CRC-32 per file and SHA-256 over the whole
 * payload) and unpacked into a staging directory beside the target, marked ready last,
 * and renamed atomically to <data_dir>\app\<version>-<first 12 hex of payload SHA-256>.
 * Later starts verify only the marker and each file's size, then launch ElmerStudio.exe
 * inside a kill-on-close job object with the same arguments, working directory, and
 * inherited standard handles.
 */
#define WIN32_LEAN_AND_MEAN
#define _WIN32_WINNT 0x0601

#include <windows.h>
#include <shellapi.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <zlib.h>

#define PACK_MAGIC          "ESPACK01"
#define PACK_FORMAT_VERSION 1u
#define PACK_FOOTER_SIZE    112u
#define PACK_ENTRY_HDR_SIZE 32u
#define PACK_MAX_FILES      200000u
#define PACK_MAX_TABLE_SIZE (64u * 1024u * 1024u)
#define PACK_MAX_PATH_UTF8  4096u
#define IO_BUF_SIZE         65536u
#define MARKER_FILE_NAME    L".elmerstudio-ready"
#define TARGET_EXE_NAME     L"ElmerStudio.exe"

#ifndef PUBLISH_RENAME_TIMEOUT_MS
#define PUBLISH_RENAME_TIMEOUT_MS 20000u
#endif
#ifndef CLEANUP_RENAME_TIMEOUT_MS
#define CLEANUP_RENAME_TIMEOUT_MS 1000u
#endif

static bool g_allow_dialogs = true;
static bool g_stderr_redirected = false;

static void progress_close_global(void);
static void progress_pump_global(void);

/* ------------------------------------------------------------------------- little-endian readers */
static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)read_u32_le(p) | ((uint64_t)read_u32_le(p + 4) << 32);
}

/* ------------------------------------------------------------------------- SHA-256 (FIPS 180-4) */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;
} Sha256Ctx;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(Sha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24)
             | ((uint32_t)block[i * 4 + 1] << 16)
             | ((uint32_t)block[i * 4 + 2] << 8)
             | (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + SHA256_K[i] + w[i];
        uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitlen = 0;
    ctx->buflen = 0;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    size_t i = 0;
    if (ctx->buflen > 0) {
        size_t take = 64 - ctx->buflen;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buflen, data, take);
        ctx->buflen += take;
        i += take;
        if (ctx->buflen == 64) {
            sha256_transform(ctx, ctx->buf);
            ctx->bitlen += 512;
            ctx->buflen = 0;
        }
    }
    while (i + 64 <= len) {
        sha256_transform(ctx, data + i);
        ctx->bitlen += 512;
        i += 64;
    }
    if (i < len) {
        ctx->buflen = len - i;
        memcpy(ctx->buf, data + i, ctx->buflen);
    }
}

static void sha256_final(Sha256Ctx *ctx, uint8_t out[32]) {
    ctx->bitlen += (uint64_t)ctx->buflen * 8u;
    size_t i = ctx->buflen;
    ctx->buf[i++] = 0x80u;
    if (i > 56) {
        memset(ctx->buf + i, 0, 64 - i);
        sha256_transform(ctx, ctx->buf);
        i = 0;
    }
    memset(ctx->buf + i, 0, 56 - i);
    for (int j = 0; j < 8; j++) {
        ctx->buf[63 - j] = (uint8_t)(ctx->bitlen >> (j * 8));
    }
    sha256_transform(ctx, ctx->buf);
    for (int j = 0; j < 8; j++) {
        out[j * 4]     = (uint8_t)(ctx->state[j] >> 24);
        out[j * 4 + 1] = (uint8_t)(ctx->state[j] >> 16);
        out[j * 4 + 2] = (uint8_t)(ctx->state[j] >> 8);
        out[j * 4 + 3] = (uint8_t)(ctx->state[j]);
    }
}

/* ------------------------------------------------------------------------- wide-string helpers */
static wchar_t *wstr_dup(const wchar_t *s) {
    size_t n = wcslen(s) + 1;
    wchar_t *out = (wchar_t *)malloc(n * sizeof(wchar_t));
    if (out) memcpy(out, s, n * sizeof(wchar_t));
    return out;
}

static wchar_t *wstr_join(const wchar_t *a, const wchar_t *sep, const wchar_t *b) {
    size_t la = wcslen(a), ls = wcslen(sep), lb = wcslen(b);
    wchar_t *out = (wchar_t *)malloc((la + ls + lb + 1) * sizeof(wchar_t));
    if (!out) return NULL;
    memcpy(out, a, la * sizeof(wchar_t));
    memcpy(out + la, sep, ls * sizeof(wchar_t));
    memcpy(out + la + ls, b, (lb + 1) * sizeof(wchar_t));
    return out;
}

/* Avoid CRT-dependent %llu/%zu formatting differences between MSVCRT and UCRT. */
static void u64_to_wstr(uint64_t v, wchar_t buf[32]) {
    wchar_t tmp[32];
    int n = 0;
    do {
        tmp[n++] = (wchar_t)(L'0' + (v % 10u));
        v /= 10u;
    } while (v > 0);
    for (int i = 0; i < n; i++) buf[i] = tmp[n - 1 - i];
    buf[n] = L'\0';
}

static void u64_to_mb_wstr(uint64_t bytes, wchar_t buf[64]) {
    /* Format as "<int>.<1-dec> MB (<bytes> bytes)" without overflow or floating-point CRT helpers. */
    uint64_t mb10 = (bytes / 100000u) + (((bytes % 100000u) >= 50000u) ? 1u : 0u);
    wchar_t whole[32], raw[32];
    u64_to_wstr(mb10 / 10u, whole);
    u64_to_wstr(bytes, raw);
    wchar_t frac[2] = { (wchar_t)(L'0' + (mb10 % 10u)), L'\0' };
    wcscpy(buf, whole);
    wcscat(buf, L".");
    wcscat(buf, frac);
    wcscat(buf, L" MB (");
    wcscat(buf, raw);
    wcscat(buf, L" bytes)");
}

static void hex_encode_lower(const uint8_t *src, size_t n, wchar_t *dst) {
    static const wchar_t HEX[] = L"0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        dst[i * 2]     = HEX[(src[i] >> 4) & 0xFu];
        dst[i * 2 + 1] = HEX[src[i] & 0xFu];
    }
    dst[n * 2] = L'\0';
}

static wchar_t *strip_long_prefix_dup(const wchar_t *p) {
    if (!p) return wstr_dup(L"");
    if (wcsncmp(p, L"\\\\?\\UNC\\", 8) == 0) return wstr_join(L"\\\\", L"", p + 8);
    if (wcsncmp(p, L"\\\\?\\", 4) == 0) return wstr_dup(p + 4);
    return wstr_dup(p);
}

typedef struct {
    wchar_t *data;
    size_t   len;
    size_t   cap;
    bool     failed;
} WBuf;

static bool wbuf_append(WBuf *b, const wchar_t *s) {
    if (b->failed) return false;
    size_t add = wcslen(s);
    if (b->len + add + 1 > b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 512;
        while (ncap < b->len + add + 1) ncap *= 2;
        wchar_t *nd = (wchar_t *)realloc(b->data, ncap * sizeof(wchar_t));
        if (!nd) {
            free(b->data);
            b->data = NULL;
            b->len = b->cap = 0;
            b->failed = true;
            return false;
        }
        b->data = nd;
        b->cap = ncap;
    }
    memcpy(b->data + b->len, s, (add + 1) * sizeof(wchar_t));
    b->len += add;
    return true;
}

static bool wbuf_append_display_path(WBuf *b, const wchar_t *p) {
    if (!p) return true;
    if (wcsncmp(p, L"\\\\?\\UNC\\", 8) == 0) {
        return wbuf_append(b, L"\\\\") && wbuf_append(b, p + 8);
    }
    if (wcsncmp(p, L"\\\\?\\", 4) == 0) return wbuf_append(b, p + 4);
    return wbuf_append(b, p);
}

/* ------------------------------------------------------------------------- error reporting */
static void write_stderr_w(const wchar_t *msg) {
    HANDLE hErr = GetStdHandle(STD_ERROR_HANDLE);
    DWORD ftype = (hErr && hErr != INVALID_HANDLE_VALUE) ? GetFileType(hErr) : FILE_TYPE_UNKNOWN;
    bool attached = false;
    if (ftype == FILE_TYPE_UNKNOWN) {
        /* A GUI-subsystem executable is detached from a parent console until it attaches. */
        if (AttachConsole(ATTACH_PARENT_PROCESS)) {
            attached = true;
            hErr = GetStdHandle(STD_ERROR_HANDLE);
            ftype = (hErr && hErr != INVALID_HANDLE_VALUE) ? GetFileType(hErr) : FILE_TYPE_UNKNOWN;
        }
    }
    if (hErr && hErr != INVALID_HANDLE_VALUE && ftype != FILE_TYPE_UNKNOWN) {
        int needed = WideCharToMultiByte(CP_UTF8, 0, msg, -1, NULL, 0, NULL, NULL);
        if (needed > 1) {
            char *utf8 = (char *)malloc((size_t)needed + 1);
            if (utf8) {
                WideCharToMultiByte(CP_UTF8, 0, msg, -1, utf8, needed, NULL, NULL);
                DWORD len = (DWORD)(needed - 1);
                if (len == 0 || utf8[len - 1] != '\n') utf8[len++] = '\n';
                DWORD written = 0;
                WriteFile(hErr, utf8, len, &written, NULL);
                free(utf8);
            }
        }
    }
    if (attached) FreeConsole();
}

static void report_error(const wchar_t *summary, const wchar_t *path, const wchar_t *api_name,
                         DWORD win_err, uint64_t needed_bytes, uint64_t avail_bytes, bool show_space) {
    WBuf b = {0};
    wbuf_append(&b, summary);
    if (path && path[0]) {
        wbuf_append(&b, L"\nLocation: ");
        wbuf_append_display_path(&b, path);
    }
    if (show_space) {
        wchar_t need_s[64], avail_s[64];
        u64_to_mb_wstr(needed_bytes, need_s);
        wbuf_append(&b, L"\nSpace needed: ");
        wbuf_append(&b, need_s);
        if (avail_bytes != UINT64_MAX) {
            u64_to_mb_wstr(avail_bytes, avail_s);
            wbuf_append(&b, L"\nSpace available: ");
            wbuf_append(&b, avail_s);
        }
    }
    if (api_name && api_name[0]) {
        wchar_t code_s[32];
        u64_to_wstr((uint64_t)win_err, code_s);
        wbuf_append(&b, L"\nDetail: ");
        wbuf_append(&b, api_name);
        wbuf_append(&b, L" failed (error ");
        wbuf_append(&b, code_s);
        if (win_err != 0) {
            wchar_t *sys_msg = NULL;
            DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM
                        | FORMAT_MESSAGE_IGNORE_INSERTS;
            DWORD n = FormatMessageW(flags, NULL, win_err, 0, (LPWSTR)&sys_msg, 0, NULL);
            if (n > 0 && sys_msg) {
                while (n > 0 && (sys_msg[n - 1] == L'\r' || sys_msg[n - 1] == L'\n' || sys_msg[n - 1] == L' ')) {
                    sys_msg[--n] = L'\0';
                }
                wbuf_append(&b, L": ");
                wbuf_append(&b, sys_msg);
                LocalFree(sys_msg);
            }
        }
        wbuf_append(&b, L")");
    }
    const wchar_t *text = b.data ? b.data : summary;
    write_stderr_w(text);
    /* Always close the progress window in one place before any modal error dialog appears. */
    progress_close_global();
    if (g_allow_dialogs) {
        MessageBoxW(NULL, text, L"Elmer Studio", MB_OK | MB_ICONERROR);
    }
    free(b.data);
}

/* ------------------------------------------------------------------------- extended-length paths */
static wchar_t *to_long_path(const wchar_t *path) {
    if (!path || !path[0]) return NULL;
    wchar_t *norm = NULL;
    if (wcsncmp(path, L"\\\\?\\", 4) == 0) {
        norm = wstr_dup(path);
        if (!norm) return NULL;
        for (wchar_t *p = norm; *p; p++) {
            if (*p == L'/') *p = L'\\';
        }
    } else {
        DWORD need = GetFullPathNameW(path, 0, NULL, NULL);
        if (need == 0) return NULL;
        wchar_t *full = (wchar_t *)malloc(((size_t)need + 1) * sizeof(wchar_t));
        if (!full) return NULL;
        DWORD got = GetFullPathNameW(path, need, full, NULL);
        if (got == 0 || got >= need) {
            free(full);
            return NULL;
        }
        for (wchar_t *p = full; *p; p++) {
            if (*p == L'/') *p = L'\\';
        }
        if (wcsncmp(full, L"\\\\", 2) == 0) {
            norm = wstr_join(L"\\\\?\\UNC\\", L"", full + 2);
        } else {
            norm = wstr_join(L"\\\\?\\", L"", full);
        }
        free(full);
        if (!norm) return NULL;
    }
    /* Strip trailing backslash unless it is the drive root \\?\X:\. */
    size_t len = wcslen(norm);
    while (len > 7 && norm[len - 1] == L'\\') {
        norm[--len] = L'\0';
    }
    return norm;
}

static wchar_t *get_env_w(const wchar_t *name) {
    DWORD need = GetEnvironmentVariableW(name, NULL, 0);
    if (need == 0) return NULL;
    wchar_t *buf = (wchar_t *)malloc((size_t)need * sizeof(wchar_t));
    if (!buf) return NULL;
    DWORD got = GetEnvironmentVariableW(name, buf, need);
    if (got == 0 || got >= need) {
        free(buf);
        return NULL;
    }
    return buf;
}

static wchar_t *get_own_exe_path(void) {
    DWORD cap = 512;
    for (;;) {
        wchar_t *buf = (wchar_t *)malloc((size_t)cap * sizeof(wchar_t));
        if (!buf) return NULL;
        SetLastError(0);
        DWORD n = GetModuleFileNameW(NULL, buf, cap);
        DWORD err = GetLastError();
        if (n == 0) {
            free(buf);
            return NULL;
        }
        if (n < cap && err != ERROR_INSUFFICIENT_BUFFER) {
            buf[n] = L'\0';
            return buf;
        }
        free(buf);
        if (cap >= 32768u) return NULL;
        cap *= 2u;
    }
}

static bool ensure_dir_exists(const wchar_t *long_dir, DWORD *out_err) {
    DWORD attr = GetFileAttributesW(long_dir);
    if (attr != INVALID_FILE_ATTRIBUTES) {
        if (attr & FILE_ATTRIBUTE_DIRECTORY) return true;
        if (out_err) *out_err = ERROR_ALREADY_EXISTS;
        return false;
    }
    wchar_t *copy = wstr_dup(long_dir);
    if (!copy) {
        if (out_err) *out_err = ERROR_OUTOFMEMORY;
        return false;
    }
    /* Skip prefix: \\?\X:\ (7 chars) or \\?\UNC\server\share\. */
    size_t start = 0;
    if (wcsncmp(copy, L"\\\\?\\UNC\\", 8) == 0) {
        size_t i = 8;
        int slashes = 0;
        while (copy[i] && slashes < 2) {
            if (copy[i] == L'\\') slashes++;
            i++;
        }
        start = i;
    } else if (wcsncmp(copy, L"\\\\?\\", 4) == 0 && copy[4] && copy[5] == L':' && copy[6] == L'\\') {
        start = 7;
    }

    size_t len = wcslen(copy);
    for (size_t i = start; i <= len; i++) {
        if (copy[i] == L'\\' || copy[i] == L'\0') {
            wchar_t saved = copy[i];
            copy[i] = L'\0';
            if (wcslen(copy) > start) {
                DWORD a = GetFileAttributesW(copy);
                if (a == INVALID_FILE_ATTRIBUTES) {
                    if (!CreateDirectoryW(copy, NULL)) {
                        DWORD e = GetLastError();
                        if (e != ERROR_ALREADY_EXISTS) {
                            if (out_err) *out_err = e;
                            free(copy);
                            return false;
                        }
                        a = GetFileAttributesW(copy);
                        if (a == INVALID_FILE_ATTRIBUTES || !(a & FILE_ATTRIBUTE_DIRECTORY)) {
                            if (out_err) *out_err = ERROR_ALREADY_EXISTS;
                            free(copy);
                            return false;
                        }
                    }
                } else if (!(a & FILE_ATTRIBUTE_DIRECTORY)) {
                    if (out_err) *out_err = ERROR_ALREADY_EXISTS;
                    free(copy);
                    return false;
                }
            }
            copy[i] = saved;
        }
    }
    free(copy);
    return true;
}

/* ------------------------------------------------------------------------- file I/O helpers */
static bool read_exact(HANDLE h, void *buf, size_t n, DWORD *out_err) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        DWORD chunk = (n - done > 0x40000000u) ? 0x40000000u : (DWORD)(n - done);
        DWORD got = 0;
        if (!ReadFile(h, p + done, chunk, &got, NULL)) {
            if (out_err) *out_err = GetLastError();
            return false;
        }
        if (got == 0) {
            if (out_err) *out_err = ERROR_HANDLE_EOF;
            return false;
        }
        done += got;
    }
    return true;
}

static bool write_exact(HANDLE h, const void *buf, size_t n, DWORD *out_err) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        DWORD chunk = (n - done > 0x40000000u) ? 0x40000000u : (DWORD)(n - done);
        DWORD put = 0;
        if (!WriteFile(h, p + done, chunk, &put, NULL)) {
            if (out_err) *out_err = GetLastError();
            return false;
        }
        if (put == 0) {
            if (out_err) *out_err = ERROR_WRITE_FAULT;
            return false;
        }
        done += put;
    }
    return true;
}

static bool seek_abs(HANDLE h, uint64_t off, DWORD *out_err) {
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)off;
    if (!SetFilePointerEx(h, li, NULL, FILE_BEGIN)) {
        if (out_err) *out_err = GetLastError();
        return false;
    }
    return true;
}

/* ------------------------------------------------------------------------- payload format & validation */
typedef struct {
    wchar_t *rel_win;   /* relative path with '\\' separators */
    uint32_t crc32;
    uint64_t raw_size;
    uint64_t comp_size;
    uint64_t data_offset;
} PackEntry;

typedef struct {
    char       version_ascii[32];
    wchar_t    version_w[32];
    uint32_t   file_count;
    uint64_t   payload_offset;
    uint64_t   table_offset;
    uint64_t   table_size;
    uint64_t   total_raw_size;
    uint8_t    payload_sha256[32];
    uint8_t   *table_bytes;
    PackEntry *entries;
} PackIndex;

static void free_pack_index(PackIndex *idx) {
    if (idx->entries) {
        for (uint32_t i = 0; i < idx->file_count; i++) free(idx->entries[i].rel_win);
        free(idx->entries);
    }
    free(idx->table_bytes);
    memset(idx, 0, sizeof(*idx));
}

static bool is_valid_version_bytes(const uint8_t raw[32], char out_ascii[32], wchar_t out_w[32]) {
    size_t len = 0;
    while (len < 32 && raw[len] != 0) len++;
    if (len == 0 || len == 32) return false;
    for (size_t i = len; i < 32; i++) {
        if (raw[i] != 0) return false;
    }
    uint8_t c0 = raw[0];
    if (!((c0 >= 'A' && c0 <= 'Z') || (c0 >= 'a' && c0 <= 'z') || (c0 >= '0' && c0 <= '9'))) {
        return false;
    }
    for (size_t i = 0; i < len; i++) {
        uint8_t c = raw[i];
        bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')
               || c == '.' || c == '_' || c == '+' || c == '-';
        if (!ok) return false;
        out_ascii[i] = (char)c;
        out_w[i] = (wchar_t)c;
    }
    out_ascii[len] = '\0';
    out_w[len] = L'\0';
    return true;
}

static wchar_t *validate_and_decode_rel_path(const uint8_t *utf8, size_t len) {
    if (len == 0 || len > PACK_MAX_PATH_UTF8) return NULL;
    if (utf8[0] == '/' || utf8[len - 1] == '/') return NULL;

    size_t comp_start = 0;
    for (size_t i = 0; i <= len; i++) {
        uint8_t c = (i < len) ? utf8[i] : '/';
        if (i < len) {
            if (c < 0x20u || c == '\\' || c == ':' || c == '<' || c == '>'
                || c == '"' || c == '|' || c == '?' || c == '*') {
                return NULL;
            }
        }
        if (c == '/') {
            size_t clen = i - comp_start;
            if (clen == 0) return NULL;
            if (clen == 1 && utf8[comp_start] == '.') return NULL;
            if (clen == 2 && utf8[comp_start] == '.' && utf8[comp_start + 1] == '.') return NULL;
            comp_start = i + 1;
        }
    }

    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)utf8, (int)len, NULL, 0);
    if (wlen <= 0) return NULL;
    wchar_t *w = (wchar_t *)malloc(((size_t)wlen + 1) * sizeof(wchar_t));
    if (!w) return NULL;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)utf8, (int)len, w, wlen) != wlen) {
        free(w);
        return NULL;
    }
    w[wlen] = L'\0';
    for (int i = 0; i < wlen; i++) {
        if (w[i] == L'/') w[i] = L'\\';
    }
    return w;
}

static bool load_pack_index(HANDLE hExe, const wchar_t *exe_path, PackIndex *idx) {
    memset(idx, 0, sizeof(*idx));
    LARGE_INTEGER fsize_li;
    if (!GetFileSizeEx(hExe, &fsize_li)) {
        report_error(L"Cannot read the size of the Elmer Studio executable.", exe_path,
                     L"GetFileSizeEx", GetLastError(), 0, 0, false);
        return false;
    }
    if (fsize_li.QuadPart < (LONGLONG)PACK_FOOTER_SIZE) {
        report_error(L"This Elmer Studio executable is damaged or incomplete (missing payload footer).",
                     exe_path, NULL, 0, 0, 0, false);
        return false;
    }
    uint64_t exe_size = (uint64_t)fsize_li.QuadPart;
    uint64_t footer_offset = exe_size - PACK_FOOTER_SIZE;

    DWORD io_err = 0;
    uint8_t footer[PACK_FOOTER_SIZE];
    if (!seek_abs(hExe, footer_offset, &io_err) || !read_exact(hExe, footer, PACK_FOOTER_SIZE, &io_err)) {
        report_error(L"Cannot read the payload footer of the Elmer Studio executable.",
                     exe_path, L"ReadFile", io_err, 0, 0, false);
        return false;
    }
    if (memcmp(footer, PACK_MAGIC, 8) != 0) {
        report_error(L"This Elmer Studio executable has no valid application payload.",
                     exe_path, NULL, 0, 0, 0, false);
        return false;
    }
    uint32_t fmt_ver = read_u32_le(footer + 8);
    if (fmt_ver != PACK_FORMAT_VERSION) {
        report_error(L"Unsupported Elmer Studio payload format version.",
                     exe_path, NULL, 0, 0, 0, false);
        return false;
    }
    idx->file_count     = read_u32_le(footer + 12);
    idx->payload_offset = read_u64_le(footer + 16);
    idx->table_offset   = read_u64_le(footer + 24);
    idx->table_size     = read_u64_le(footer + 32);
    idx->total_raw_size = read_u64_le(footer + 40);
    memcpy(idx->payload_sha256, footer + 48, 32);

    if (!is_valid_version_bytes(footer + 80, idx->version_ascii, idx->version_w)) {
        report_error(L"Damaged Elmer Studio payload: invalid version tag in footer.",
                     exe_path, NULL, 0, 0, 0, false);
        return false;
    }
    if (idx->file_count == 0 || idx->file_count > PACK_MAX_FILES
        || idx->payload_offset == 0 || idx->payload_offset >= footer_offset) {
        report_error(L"Damaged Elmer Studio payload: invalid footer counts or offsets.",
                     exe_path, NULL, 0, 0, 0, false);
        return false;
    }
    uint64_t payload_span = footer_offset - idx->payload_offset;
    if (idx->table_offset > payload_span
        || idx->table_size != payload_span - idx->table_offset
        || idx->table_size == 0 || idx->table_size > PACK_MAX_TABLE_SIZE) {
        report_error(L"Damaged Elmer Studio payload: inconsistent entry table bounds.",
                     exe_path, NULL, 0, 0, 0, false);
        return false;
    }

    idx->table_bytes = (uint8_t *)malloc((size_t)idx->table_size);
    idx->entries = (PackEntry *)calloc(idx->file_count, sizeof(PackEntry));
    if (!idx->table_bytes || !idx->entries) {
        free_pack_index(idx);
        report_error(L"Not enough memory to read the Elmer Studio payload index.",
                     exe_path, NULL, ERROR_OUTOFMEMORY, 0, 0, false);
        return false;
    }
    if (!seek_abs(hExe, idx->payload_offset + idx->table_offset, &io_err)
        || !read_exact(hExe, idx->table_bytes, (size_t)idx->table_size, &io_err)) {
        free_pack_index(idx);
        report_error(L"Cannot read the entry table of the Elmer Studio executable.",
                     exe_path, L"ReadFile", io_err, 0, 0, false);
        return false;
    }

    uint64_t pos = 0;
    uint64_t sum_raw = 0;
    bool has_target_exe = false;
    for (uint32_t i = 0; i < idx->file_count; i++) {
        if (pos + PACK_ENTRY_HDR_SIZE > idx->table_size) {
            free_pack_index(idx);
            report_error(L"Damaged Elmer Studio payload: truncated entry table.",
                         exe_path, NULL, 0, 0, 0, false);
            return false;
        }
        const uint8_t *hdr = idx->table_bytes + pos;
        uint16_t path_len  = read_u16_le(hdr + 0);
        uint16_t flags     = read_u16_le(hdr + 2);
        uint32_t crc       = read_u32_le(hdr + 4);
        uint64_t raw_size  = read_u64_le(hdr + 8);
        uint64_t comp_size = read_u64_le(hdr + 16);
        uint64_t data_off  = read_u64_le(hdr + 24);
        pos += PACK_ENTRY_HDR_SIZE;

        if (flags != 0 || path_len == 0 || pos + path_len > idx->table_size) {
            free_pack_index(idx);
            report_error(L"Damaged Elmer Studio payload: invalid entry header.",
                         exe_path, NULL, 0, 0, 0, false);
            return false;
        }
        if (data_off > idx->table_offset || comp_size > idx->table_offset - data_off) {
            free_pack_index(idx);
            report_error(L"Damaged Elmer Studio payload: entry data outside payload bounds.",
                         exe_path, NULL, 0, 0, 0, false);
            return false;
        }
        if (raw_size > UINT64_MAX - sum_raw) {
            free_pack_index(idx);
            report_error(L"Damaged Elmer Studio payload: total size overflow.",
                         exe_path, NULL, 0, 0, 0, false);
            return false;
        }
        sum_raw += raw_size;

        wchar_t *rel_w = validate_and_decode_rel_path(idx->table_bytes + pos, path_len);
        pos += path_len;
        if (!rel_w) {
            free_pack_index(idx);
            report_error(L"Refused Elmer Studio payload: invalid or unsafe relative file path.",
                         exe_path, NULL, 0, 0, 0, false);
            return false;
        }
        if (_wcsicmp(rel_w, TARGET_EXE_NAME) == 0) has_target_exe = true;

        idx->entries[i].rel_win     = rel_w;
        idx->entries[i].crc32       = crc;
        idx->entries[i].raw_size    = raw_size;
        idx->entries[i].comp_size   = comp_size;
        idx->entries[i].data_offset = data_off;
    }

    if (pos != idx->table_size || sum_raw != idx->total_raw_size || !has_target_exe) {
        free_pack_index(idx);
        report_error(L"Damaged Elmer Studio payload: entry table checksum/size mismatch or missing ElmerStudio.exe.",
                     exe_path, NULL, 0, 0, 0, false);
        return false;
    }
    return true;
}

/* ------------------------------------------------------------------------- progress window */
typedef struct {
    HWND      hwnd;
    wchar_t   status[256];
    int       percent;
    ULONGLONG last_paint;
} ProgressWin;

static ProgressWin g_progress;
static const wchar_t PROGRESS_CLASS[] = L"ElmerStudioUnpackProgress";

static LRESULT CALLBACK progress_wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_NCCREATE) {
        CREATESTRUCTW *cs = (CREATESTRUCTW *)lp;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, (LONG_PTR)cs->lpCreateParams);
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
    ProgressWin *pw = (ProgressWin *)GetWindowLongPtrW(hwnd, GWLP_USERDATA);
    if (msg == WM_PAINT && pw) {
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd, &ps);
        RECT rc;
        GetClientRect(hwnd, &rc);
        HBRUSH bg = CreateSolidBrush(RGB(246, 248, 250));
        FillRect(hdc, &rc, bg);
        DeleteObject(bg);

        HFONT font = (HFONT)GetStockObject(DEFAULT_GUI_FONT);
        HFONT old_font = (HFONT)SelectObject(hdc, font);
        SetBkMode(hdc, TRANSPARENT);
        SetTextColor(hdc, RGB(18, 58, 99));
        RECT trc = { 20, 18, rc.right - 20, 48 };
        DrawTextW(hdc, pw->status, -1, &trc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        SelectObject(hdc, old_font);

        RECT bar = { 20, 56, rc.right - 20, 78 };
        HBRUSH bar_bg = CreateSolidBrush(RGB(224, 230, 236));
        FillRect(hdc, &bar, bar_bg);
        DeleteObject(bar_bg);

        if (pw->percent > 0) {
            int pct = pw->percent > 100 ? 100 : pw->percent;
            RECT fill = bar;
            fill.right = bar.left + ((bar.right - bar.left) * pct) / 100;
            HBRUSH bar_fg = CreateSolidBrush(RGB(18, 58, 99));
            FillRect(hdc, &fill, bar_fg);
            DeleteObject(bar_fg);
        }
        HBRUSH frame = CreateSolidBrush(RGB(150, 165, 180));
        FrameRect(hdc, &bar, frame);
        DeleteObject(frame);

        EndPaint(hwnd, &ps);
        return 0;
    }
    if (msg == WM_CLOSE) {
        return 0; /* Keep window alive while unpacking; user can still stop via Task Manager. */
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void progress_open_global(HINSTANCE hinst, const wchar_t *status) {
    memset(&g_progress, 0, sizeof(g_progress));
    wcsncpy(g_progress.status, status, 255);
    WNDCLASSW wc;
    memset(&wc, 0, sizeof(wc));
    wc.lpfnWndProc   = progress_wndproc;
    wc.hInstance     = hinst;
    wc.hCursor       = LoadCursorW(NULL, IDC_WAIT);
    wc.lpszClassName = PROGRESS_CLASS;
    RegisterClassW(&wc);

    DWORD style = WS_OVERLAPPED | WS_CAPTION;
    RECT rc = { 0, 0, 440, 104 };
    AdjustWindowRect(&rc, style, FALSE);
    int w = rc.right - rc.left;
    int h = rc.bottom - rc.top;
    int x = (GetSystemMetrics(SM_CXSCREEN) - w) / 2;
    int y = (GetSystemMetrics(SM_CYSCREEN) - h) / 2;
    g_progress.hwnd = CreateWindowExW(0, PROGRESS_CLASS, L"Elmer Studio", style,
                                      x, y, w, h, NULL, NULL, hinst, &g_progress);
    if (g_progress.hwnd) {
        ShowWindow(g_progress.hwnd, SW_SHOWNORMAL);
        UpdateWindow(g_progress.hwnd);
    }
}

static void progress_pump_global(void) {
    if (!g_progress.hwnd) return;
    MSG msg;
    while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
}

static void progress_update_global(uint64_t done, uint64_t total, const wchar_t *status) {
    if (!g_progress.hwnd) return;
    bool changed = false;
    if (status && wcscmp(g_progress.status, status) != 0) {
        wcsncpy(g_progress.status, status, 255);
        g_progress.status[255] = L'\0';
        changed = true;
    }
    int pct = (total > 0) ? (int)((done * 100u) / total) : 0;
    if (pct > 100) pct = 100;
    if (pct != g_progress.percent) {
        g_progress.percent = pct;
        changed = true;
    }
    ULONGLONG now = GetTickCount64();
    if (changed && (now - g_progress.last_paint >= 50 || pct == 100 || status != NULL)) {
        g_progress.last_paint = now;
        InvalidateRect(g_progress.hwnd, NULL, FALSE);
        UpdateWindow(g_progress.hwnd);
    }
    progress_pump_global();
}

static void progress_close_global(void) {
    if (g_progress.hwnd) {
        DestroyWindow(g_progress.hwnd);
        g_progress.hwnd = NULL;
    }
}

/* Retry folder renames on transient scanner/indexer locks (access denied / sharing violation). */
static bool move_dir_with_retry(const wchar_t *src, const wchar_t *dst,
                                DWORD timeout_ms, bool pump_progress, DWORD *out_err) {
    ULONGLONG start = GetTickCount64();
    DWORD delay_ms = 25;
    for (;;) {
        if (MoveFileExW(src, dst, 0)) {
            if (out_err) *out_err = 0;
            return true;
        }
        DWORD err = GetLastError();
        if (err != ERROR_ACCESS_DENIED && err != ERROR_SHARING_VIOLATION) {
            if (out_err) *out_err = err;
            return false;
        }
        ULONGLONG elapsed = GetTickCount64() - start;
        if (elapsed >= (ULONGLONG)timeout_ms) {
            if (out_err) *out_err = err;
            return false;
        }
        if (pump_progress) progress_pump_global();
        DWORD rem = (DWORD)((ULONGLONG)timeout_ms - elapsed);
        Sleep(delay_ms < rem ? delay_ms : rem);
        if (delay_ms < 100) delay_ms += 25;
    }
}

/* ------------------------------------------------------------------------- marker & verification */
static void build_marker_text(const PackIndex *idx, char buf[256], size_t *out_len) {
    wchar_t hex64[65], fc_w[32], sz_w[32];
    hex_encode_lower(idx->payload_sha256, 32, hex64);
    u64_to_wstr(idx->file_count, fc_w);
    u64_to_wstr(idx->total_raw_size, sz_w);
    char hex_a[65], fc_a[32], sz_a[32];
    for (int i = 0; i <= 64; i++) hex_a[i] = (char)hex64[i];
    for (int i = 0; i < 32; i++) { fc_a[i] = (char)fc_w[i]; if (!fc_w[i]) break; }
    for (int i = 0; i < 32; i++) { sz_a[i] = (char)sz_w[i]; if (!sz_w[i]) break; }

    size_t n = 0;
    const char *parts[] = { "ESREADY1\n", idx->version_ascii, "-", hex_a, "\n", fc_a, "\n", sz_a, "\n" };
    for (size_t i = 0; i < sizeof(parts) / sizeof(parts[0]); i++) {
        size_t l = strlen(parts[i]);
        memcpy(buf + n, parts[i], l);
        n += l;
    }
    buf[n] = '\0';
    *out_len = n;
}

static bool is_install_complete(const wchar_t *target_long, const PackIndex *idx) {
    DWORD attr = GetFileAttributesW(target_long);
    if (attr == INVALID_FILE_ATTRIBUTES) return false;
    if (!(attr & FILE_ATTRIBUTE_DIRECTORY) || (attr & FILE_ATTRIBUTE_REPARSE_POINT)) return false;

    wchar_t *marker_path = wstr_join(target_long, L"\\", MARKER_FILE_NAME);
    if (!marker_path) return false;
    DWORD mattr = GetFileAttributesW(marker_path);
    if (mattr == INVALID_FILE_ATTRIBUTES || (mattr & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
        free(marker_path);
        return false;
    }
    HANDLE hm = CreateFileW(marker_path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    free(marker_path);
    if (hm == INVALID_HANDLE_VALUE) return false;

    char expected[256];
    size_t exp_len = 0;
    build_marker_text(idx, expected, &exp_len);
    char actual[256];
    DWORD got = 0;
    BOOL ok = ReadFile(hm, actual, sizeof(actual), &got, NULL);
    CloseHandle(hm);
    if (!ok || got != (DWORD)exp_len || memcmp(actual, expected, exp_len) != 0) return false;

    /* Check only presence and exact size of every file (no content reads). */
    for (uint32_t i = 0; i < idx->file_count; i++) {
        wchar_t *fp = wstr_join(target_long, L"\\", idx->entries[i].rel_win);
        if (!fp) return false;
        WIN32_FILE_ATTRIBUTE_DATA fad;
        BOOL ex_ok = GetFileAttributesExW(fp, GetFileExInfoStandard, &fad);
        free(fp);
        if (!ex_ok) return false;
        if (fad.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) return false;
        uint64_t fsz = ((uint64_t)fad.nFileSizeHigh << 32) | (uint64_t)fad.nFileSizeLow;
        if (fsz != idx->entries[i].raw_size) return false;
    }
    return true;
}

/* ------------------------------------------------------------------------- tree deletion & cleanup */
/* Never follow or delete reparse points (junctions, symlinks, mount points). */
static void remove_tree_no_follow(const wchar_t *dir_long) {
    DWORD attr = GetFileAttributesW(dir_long);
    if (attr == INVALID_FILE_ATTRIBUTES) return;
    if (attr & FILE_ATTRIBUTE_REPARSE_POINT) return;
    if (!(attr & FILE_ATTRIBUTE_DIRECTORY)) {
        if (attr & FILE_ATTRIBUTE_READONLY) SetFileAttributesW(dir_long, attr & ~FILE_ATTRIBUTE_READONLY);
        DeleteFileW(dir_long);
        return;
    }

    wchar_t *pattern = wstr_join(dir_long, L"\\", L"*");
    if (!pattern) return;
    WIN32_FIND_DATAW fd;
    HANDLE hf = FindFirstFileW(pattern, &fd);
    free(pattern);
    if (hf != INVALID_HANDLE_VALUE) {
        do {
            if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0) continue;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
            wchar_t *child = wstr_join(dir_long, L"\\", fd.cFileName);
            if (!child) continue;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                remove_tree_no_follow(child);
            } else {
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_READONLY) {
                    SetFileAttributesW(child, fd.dwFileAttributes & ~FILE_ATTRIBUTE_READONLY);
                }
                DeleteFileW(child);
            }
            free(child);
        } while (FindNextFileW(hf, &fd));
        FindClose(hf);
    }
    if (attr & FILE_ATTRIBUTE_READONLY) SetFileAttributesW(dir_long, attr & ~FILE_ATTRIBUTE_READONLY);
    RemoveDirectoryW(dir_long);
}

static bool has_code_extension(const wchar_t *name) {
    const wchar_t *dot = wcsrchr(name, L'.');
    if (!dot) return false;
    return _wcsicmp(dot, L".exe") == 0 || _wcsicmp(dot, L".dll") == 0 || _wcsicmp(dot, L".pyd") == 0;
}

/* Windows allows renaming a folder with a loaded DLL, but refuses opening a running EXE/DLL for writing. */
static bool dir_in_use(const wchar_t *dir_long) {
    DWORD attr = GetFileAttributesW(dir_long);
    if (attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_REPARSE_POINT)) return false;
    wchar_t *pattern = wstr_join(dir_long, L"\\", L"*");
    if (!pattern) return true;
    WIN32_FIND_DATAW fd;
    HANDLE hf = FindFirstFileW(pattern, &fd);
    free(pattern);
    if (hf == INVALID_HANDLE_VALUE) return false;

    bool busy = false;
    do {
        if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0) continue;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
        wchar_t *child = wstr_join(dir_long, L"\\", fd.cFileName);
        if (!child) { busy = true; break; }
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (dir_in_use(child)) busy = true;
        } else if (has_code_extension(fd.cFileName)) {
            HANDLE h = CreateFileW(child, GENERIC_WRITE, 0, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
            if (h == INVALID_HANDLE_VALUE) {
                DWORD e = GetLastError();
                if (e == ERROR_SHARING_VIOLATION || e == ERROR_LOCK_VIOLATION || e == ERROR_ACCESS_DENIED) {
                    busy = true;
                }
            } else {
                CloseHandle(h);
            }
        }
        free(child);
    } while (!busy && FindNextFileW(hf, &fd));
    FindClose(hf);
    return busy;
}

static bool is_version_folder_name(const wchar_t *name) {
    size_t len = wcslen(name);
    if (len < 14 || name[len - 13] != L'-') return false;
    for (size_t i = len - 12; i < len; i++) {
        wchar_t c = name[i];
        if (!((c >= L'0' && c <= L'9') || (c >= L'a' && c <= L'f'))) return false;
    }
    wchar_t c0 = name[0];
    if (!((c0 >= L'A' && c0 <= L'Z') || (c0 >= L'a' && c0 <= L'z') || (c0 >= L'0' && c0 <= L'9'))) {
        return false;
    }
    for (size_t i = 0; i < len - 13; i++) {
        wchar_t c = name[i];
        bool ok = (c >= L'A' && c <= L'Z') || (c >= L'a' && c <= L'z') || (c >= L'0' && c <= L'9')
               || c == L'.' || c == L'_' || c == L'+' || c == L'-';
        if (!ok) return false;
    }
    return true;
}

/* Remove abandoned .unpack-* staging folders whose owner process has exited. */
static void cleanup_abandoned_staging(const wchar_t *app_dir_long) {
    wchar_t *pattern = wstr_join(app_dir_long, L"\\", L".unpack-*");
    if (!pattern) return;
    WIN32_FIND_DATAW fd;
    HANDLE hf = FindFirstFileW(pattern, &fd);
    free(pattern);
    if (hf == INVALID_HANDLE_VALUE) return;

    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
        wchar_t *staging_long = wstr_join(app_dir_long, L"\\", fd.cFileName);
        wchar_t *lock_long = staging_long ? wstr_join(staging_long, L"", L".lock") : NULL;
        if (!staging_long || !lock_long) {
            free(staging_long);
            free(lock_long);
            continue;
        }
        /* The owner holds lock_long exclusively with DELETE_ON_CLOSE from before CreateDirectoryW
         * until after MoveFileExW. If opening lock_long fails with sharing/access denied, the
         * owner is still unpacking. */
        HANDLE hl = CreateFileW(lock_long, GENERIC_WRITE | DELETE, 0, NULL, OPEN_EXISTING,
                                FILE_FLAG_DELETE_ON_CLOSE, NULL);
        DWORD err = (hl == INVALID_HANDLE_VALUE) ? GetLastError() : 0;
        if (hl != INVALID_HANDLE_VALUE) {
            CloseHandle(hl); /* Stale lock after a power cut: deleted on close. */
            remove_tree_no_follow(staging_long);
        } else if (err == ERROR_FILE_NOT_FOUND) {
            /* Lock was already deleted on owner crash/kill. */
            remove_tree_no_follow(staging_long);
        }
        free(staging_long);
        free(lock_long);
    } while (FindNextFileW(hf, &fd));
    FindClose(hf);
}

static void cleanup_deleting_folders(const wchar_t *app_dir_long) {
    wchar_t *pattern = wstr_join(app_dir_long, L"\\", L".deleting-*");
    if (!pattern) return;
    WIN32_FIND_DATAW fd;
    HANDLE hf = FindFirstFileW(pattern, &fd);
    free(pattern);
    if (hf == INVALID_HANDLE_VALUE) return;

    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
        wchar_t *p = wstr_join(app_dir_long, L"\\", fd.cFileName);
        if (p) {
            if (!dir_in_use(p)) remove_tree_no_follow(p);
            free(p);
        }
    } while (FindNextFileW(hf, &fd));
    FindClose(hf);
}

typedef struct {
    wchar_t *app_dir_long;
    wchar_t *own_name;
} CleanupCtx;

static DWORD WINAPI cleanup_old_versions_thread(LPVOID param) {
    CleanupCtx *ctx = (CleanupCtx *)param;
    cleanup_abandoned_staging(ctx->app_dir_long);
    cleanup_deleting_folders(ctx->app_dir_long);

    wchar_t *pattern = wstr_join(ctx->app_dir_long, L"\\", L"*");
    if (pattern) {
        WIN32_FIND_DATAW fd;
        HANDLE hf = FindFirstFileW(pattern, &fd);
        free(pattern);
        if (hf != INVALID_HANDLE_VALUE) {
            DWORD pid = GetCurrentProcessId();
            uint32_t seq = 0;
            do {
                if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0) continue;
                if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
                if (_wcsicmp(fd.cFileName, ctx->own_name) == 0) continue;
                if (!is_version_folder_name(fd.cFileName)) continue;

                /* Take bytes 0 and 1 exclusively without waiting and hold them over the rename.
                 * Never delete lock files: another launcher may already have the same file open. */
                wchar_t *dot = wstr_join(L".", fd.cFileName, L".lock");
                wchar_t *lp = dot ? wstr_join(ctx->app_dir_long, L"\\", dot) : NULL;
                free(dot);
                if (!lp) continue;
                HANDLE hOldLock = CreateFileW(lp, GENERIC_READ | GENERIC_WRITE,
                                              FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                                              OPEN_ALWAYS, FILE_ATTRIBUTE_HIDDEN, NULL);
                free(lp);
                if (hOldLock == INVALID_HANDLE_VALUE) continue;

                OVERLAPPED ov;
                memset(&ov, 0, sizeof(ov));
                ov.Offset = 0;
                if (!LockFileEx(hOldLock, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 2, 0, &ov)) {
                    CloseHandle(hOldLock);
                    continue;
                }

                wchar_t *deleting_path = NULL;
                wchar_t *cand = wstr_join(ctx->app_dir_long, L"\\", fd.cFileName);
                if (cand && !dir_in_use(cand)) {
                    wchar_t pid_s[32], tick_s[32], seq_s[32];
                    u64_to_wstr((uint64_t)pid, pid_s);
                    u64_to_wstr((uint64_t)GetTickCount64(), tick_s);
                    u64_to_wstr((uint64_t)(++seq), seq_s);
                    WBuf db = {0};
                    wbuf_append(&db, ctx->app_dir_long);
                    wbuf_append(&db, L"\\.deleting-");
                    wbuf_append(&db, fd.cFileName);
                    wbuf_append(&db, L"-");
                    wbuf_append(&db, pid_s);
                    wbuf_append(&db, L"-");
                    wbuf_append(&db, tick_s);
                    wbuf_append(&db, L"-");
                    wbuf_append(&db, seq_s);
                    if (db.data && move_dir_with_retry(cand, db.data, CLEANUP_RENAME_TIMEOUT_MS, false, NULL)) {
                        deleting_path = db.data;
                        db.data = NULL;
                    }
                    free(db.data);
                }
                free(cand);
                UnlockFileEx(hOldLock, 0, 2, 0, &ov);
                CloseHandle(hOldLock);
                if (deleting_path) {
                    remove_tree_no_follow(deleting_path);
                    free(deleting_path);
                }
            } while (FindNextFileW(hf, &fd));
            FindClose(hf);
        }
    }
    free(ctx->app_dir_long);
    free(ctx->own_name);
    free(ctx);
    return 0;
}

/* ------------------------------------------------------------------------- unpacking */
static bool verify_payload_sha256_full(HANDLE hExe, const PackIndex *idx, const wchar_t *exe_path) {
    Sha256Ctx sha;
    sha256_init(&sha);
    uint8_t *buf = (uint8_t *)malloc(IO_BUF_SIZE);
    if (!buf) {
        report_error(L"Not enough memory to verify the Elmer Studio payload.", exe_path,
                     NULL, ERROR_OUTOFMEMORY, 0, 0, false);
        return false;
    }
    DWORD io_err = 0;
    if (!seek_abs(hExe, idx->payload_offset, &io_err)) {
        free(buf);
        report_error(L"Cannot seek in the Elmer Studio executable.", exe_path,
                     L"SetFilePointerEx", io_err, 0, 0, false);
        return false;
    }
    uint64_t rem = idx->table_offset;
    while (rem > 0) {
        size_t chunk = (rem > IO_BUF_SIZE) ? IO_BUF_SIZE : (size_t)rem;
        if (!read_exact(hExe, buf, chunk, &io_err)) {
            free(buf);
            report_error(L"Cannot read the Elmer Studio payload for integrity verification.",
                         exe_path, L"ReadFile", io_err, 0, 0, false);
            return false;
        }
        sha256_update(&sha, buf, chunk);
        rem -= chunk;
    }
    free(buf);
    sha256_update(&sha, idx->table_bytes, (size_t)idx->table_size);
    uint8_t digest[32];
    sha256_final(&sha, digest);
    if (memcmp(digest, idx->payload_sha256, 32) != 0) {
        report_error(L"Damaged Elmer Studio payload: SHA-256 checksum mismatch. Download the file again.",
                     exe_path, NULL, 0, 0, 0, false);
        return false;
    }
    return true;
}

static bool extract_one_entry(HANDLE hExe, const PackIndex *idx, const PackEntry *e,
                              const wchar_t *dest_long, uint8_t *in_buf, uint8_t *out_buf,
                              Sha256Ctx *stream_sha, uint64_t *done_raw, uint64_t space_needed) {
    /* Ensure parent directory exists. */
    const wchar_t *last_sep = wcsrchr(dest_long, L'\\');
    if (last_sep && last_sep > dest_long) {
        size_t plen = (size_t)(last_sep - dest_long);
        wchar_t *parent = (wchar_t *)malloc((plen + 1) * sizeof(wchar_t));
        if (!parent) {
            report_error(L"Not enough memory while unpacking Elmer Studio.", dest_long,
                         NULL, ERROR_OUTOFMEMORY, 0, 0, false);
            return false;
        }
        memcpy(parent, dest_long, plen * sizeof(wchar_t));
        parent[plen] = L'\0';
        DWORD derr = 0;
        bool ok = ensure_dir_exists(parent, &derr);
        if (!ok) {
            report_error(L"Cannot create folder while unpacking Elmer Studio.", parent,
                         L"CreateDirectoryW", derr, space_needed, UINT64_MAX,
                         derr == ERROR_DISK_FULL || derr == ERROR_HANDLE_DISK_FULL);
            free(parent);
            return false;
        }
        free(parent);
    }

    DWORD io_err = 0;
    if (!seek_abs(hExe, idx->payload_offset + e->data_offset, &io_err)) {
        report_error(L"Cannot seek in the Elmer Studio payload.", dest_long,
                     L"SetFilePointerEx", io_err, 0, 0, false);
        return false;
    }

    HANDLE hout = CreateFileW(dest_long, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hout == INVALID_HANDLE_VALUE) {
        DWORD ecode = GetLastError();
        report_error(L"Cannot create file while unpacking Elmer Studio.", dest_long,
                     L"CreateFileW", ecode, space_needed, UINT64_MAX,
                     ecode == ERROR_DISK_FULL || ecode == ERROR_HANDLE_DISK_FULL);
        return false;
    }

    z_stream zs;
    memset(&zs, 0, sizeof(zs));
    if (inflateInit(&zs) != Z_OK) {
        CloseHandle(hout);
        report_error(L"Cannot initialize zlib decompression.", dest_long, NULL, 0, 0, 0, false);
        return false;
    }

    uint64_t comp_rem = e->comp_size;
    uint64_t raw_written = 0;
    uLong crc = crc32(0L, Z_NULL, 0);
    int zret = Z_OK;

    while (zret != Z_STREAM_END) {
        if (zs.avail_in == 0) {
            if (comp_rem == 0) {
                inflateEnd(&zs);
                CloseHandle(hout);
                report_error(L"Damaged Elmer Studio payload: truncated compressed stream.",
                             dest_long, NULL, 0, 0, 0, false);
                return false;
            }
            size_t to_read = (comp_rem > IO_BUF_SIZE) ? IO_BUF_SIZE : (size_t)comp_rem;
            if (!read_exact(hExe, in_buf, to_read, &io_err)) {
                inflateEnd(&zs);
                CloseHandle(hout);
                report_error(L"Cannot read compressed data from the Elmer Studio executable.",
                             dest_long, L"ReadFile", io_err, 0, 0, false);
                return false;
            }
            if (stream_sha) sha256_update(stream_sha, in_buf, to_read);
            comp_rem -= to_read;
            zs.next_in = in_buf;
            zs.avail_in = (uInt)to_read;
        }

        zs.next_out = out_buf;
        zs.avail_out = IO_BUF_SIZE;
        zret = inflate(&zs, Z_NO_FLUSH);
        if (zret != Z_OK && zret != Z_STREAM_END) {
            inflateEnd(&zs);
            CloseHandle(hout);
            report_error(L"Damaged Elmer Studio payload: zlib decompression error. Download the file again.",
                         dest_long, NULL, 0, 0, 0, false);
            return false;
        }
        size_t have = IO_BUF_SIZE - zs.avail_out;
        if (have > 0) {
            if (have > e->raw_size - raw_written) {
                inflateEnd(&zs);
                CloseHandle(hout);
                report_error(L"Damaged Elmer Studio payload: decompressed file exceeds expected size.",
                             dest_long, NULL, 0, 0, 0, false);
                return false;
            }
            if (!write_exact(hout, out_buf, have, &io_err)) {
                inflateEnd(&zs);
                CloseHandle(hout);
                bool full = (io_err == ERROR_DISK_FULL || io_err == ERROR_HANDLE_DISK_FULL);
                report_error(full ? L"Not enough disk space while unpacking Elmer Studio."
                                  : L"Cannot write file while unpacking Elmer Studio.",
                             dest_long, L"WriteFile", io_err, space_needed, UINT64_MAX, full);
                return false;
            }
            crc = crc32(crc, out_buf, (uInt)have);
            raw_written += have;
            *done_raw += have;
            progress_update_global(*done_raw, idx->total_raw_size, NULL);
        }
    }

    inflateEnd(&zs);
    if (!CloseHandle(hout)) {
        DWORD ecode = GetLastError();
        report_error(L"Cannot finish writing unpacked file.", dest_long, L"CloseHandle", ecode, 0, 0, false);
        return false;
    }
    if (comp_rem != 0 || zs.avail_in != 0 || raw_written != e->raw_size || (uint32_t)crc != e->crc32) {
        report_error(L"Damaged Elmer Studio payload: CRC-32 or size check failed. Download the file again.",
                     dest_long, NULL, 0, 0, 0, false);
        return false;
    }
    return true;
}

static bool write_marker_file(const wchar_t *dir_long, const PackIndex *idx) {
    wchar_t *mp = wstr_join(dir_long, L"\\", MARKER_FILE_NAME);
    if (!mp) {
        report_error(L"Not enough memory to write completion marker.", dir_long,
                     NULL, ERROR_OUTOFMEMORY, 0, 0, false);
        return false;
    }
    HANDLE h = CreateFileW(mp, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD err = GetLastError();
        report_error(L"Cannot write completion marker.", mp, L"CreateFileW", err, 0, 0, false);
        free(mp);
        return false;
    }
    char text[256];
    size_t len = 0;
    build_marker_text(idx, text, &len);
    DWORD io_err = 0;
    bool ok = write_exact(h, text, len, &io_err);
    if (!CloseHandle(h) && ok) {
        ok = false;
        io_err = GetLastError();
    }
    if (!ok) {
        report_error(L"Cannot write completion marker.", mp, L"WriteFile", io_err, 0, 0, false);
    }
    free(mp);
    return ok;
}

/* Fallback if an existing damaged target cannot be renamed because another instance has a file open in it. */
static bool repair_target_in_place(const wchar_t *staging_long, const wchar_t *target_long, const PackIndex *idx) {
    for (uint32_t i = 0; i < idx->file_count; i++) {
        wchar_t *dst = wstr_join(target_long, L"\\", idx->entries[i].rel_win);
        wchar_t *src = wstr_join(staging_long, L"\\", idx->entries[i].rel_win);
        if (!dst || !src) {
            free(dst); free(src);
            return false;
        }
        WIN32_FILE_ATTRIBUTE_DATA fad;
        bool already_ok = false;
        if (GetFileAttributesExW(dst, GetFileExInfoStandard, &fad)
            && !(fad.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
            uint64_t fsz = ((uint64_t)fad.nFileSizeHigh << 32) | (uint64_t)fad.nFileSizeLow;
            if (fsz == idx->entries[i].raw_size) already_ok = true;
        }
        if (!already_ok) {
            const wchar_t *sep = wcsrchr(dst, L'\\');
            if (sep && sep > dst) {
                size_t plen = (size_t)(sep - dst);
                wchar_t *parent = (wchar_t *)malloc((plen + 1) * sizeof(wchar_t));
                if (!parent) { free(dst); free(src); return false; }
                memcpy(parent, dst, plen * sizeof(wchar_t));
                parent[plen] = L'\0';
                DWORD derr = 0;
                bool dok = ensure_dir_exists(parent, &derr);
                free(parent);
                if (!dok) { free(dst); free(src); return false; }
            }
            if (!MoveFileExW(src, dst, MOVEFILE_REPLACE_EXISTING)) {
                free(dst); free(src);
                return false;
            }
        }
        free(dst);
        free(src);
    }
    return write_marker_file(target_long, idx);
}

/* Open .<target_name>.lock without writing any bytes and acquire byte 1 SHARED (in-use guard). */
static HANDLE acquire_version_use_lock(const wchar_t *app_dir_long, const wchar_t *target_name) {
    wchar_t *dot_lock = wstr_join(L".", target_name, L".lock");
    wchar_t *lock_long = dot_lock ? wstr_join(app_dir_long, L"\\", dot_lock) : NULL;
    free(dot_lock);
    if (!lock_long) {
        report_error(L"Not enough memory to create lock path.", app_dir_long, NULL, ERROR_OUTOFMEMORY, 0, 0, false);
        return INVALID_HANDLE_VALUE;
    }

    HANDLE hLock = CreateFileW(lock_long, GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                               OPEN_EXISTING, FILE_ATTRIBUTE_HIDDEN, NULL);
    if (hLock == INVALID_HANDLE_VALUE) {
        DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
            DWORD derr = 0;
            if (!ensure_dir_exists(app_dir_long, &derr)) {
                report_error(L"Cannot create the Elmer Studio application folder. "
                             L"Check folder permissions or set ELMERSTUDIO_DATA to a writable folder.",
                             app_dir_long, L"CreateDirectoryW", derr, 0, 0, false);
                free(lock_long);
                return INVALID_HANDLE_VALUE;
            }
            hLock = CreateFileW(lock_long, GENERIC_READ | GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                                OPEN_ALWAYS, FILE_ATTRIBUTE_HIDDEN, NULL);
            if (hLock == INVALID_HANDLE_VALUE) err = GetLastError();
        }
        if (hLock == INVALID_HANDLE_VALUE) {
            report_error(L"Cannot write to the Elmer Studio application folder. "
                         L"Check folder permissions or set ELMERSTUDIO_DATA to a writable folder.",
                         app_dir_long, L"CreateFileW", err, 0, 0, false);
            free(lock_long);
            return INVALID_HANDLE_VALUE;
        }
    }
    free(lock_long);

    OVERLAPPED ov1;
    memset(&ov1, 0, sizeof(ov1));
    ov1.Offset = 1;
    if (!LockFileEx(hLock, 0, 0, 1, 0, &ov1)) {
        DWORD err = GetLastError();
        CloseHandle(hLock);
        report_error(L"Cannot lock the Elmer Studio application folder.",
                     app_dir_long, L"LockFileEx", err, 0, 0, false);
        return INVALID_HANDLE_VALUE;
    }
    return hLock;
}

static void release_version_use_lock(HANDLE hLock) {
    if (hLock != INVALID_HANDLE_VALUE) {
        OVERLAPPED ov1;
        memset(&ov1, 0, sizeof(ov1));
        ov1.Offset = 1;
        UnlockFileEx(hLock, 0, 1, 0, &ov1);
        CloseHandle(hLock);
    }
}

static bool ensure_unpacked(HANDLE hExe, const wchar_t *exe_path, const PackIndex *idx,
                            HANDLE hTargetLock, const wchar_t *app_dir_long,
                            const wchar_t *target_name, const wchar_t *target_long,
                            HINSTANCE hinst, bool show_progress) {
    if (is_install_complete(target_long, idx)) return true;

    wchar_t wait_msg[256];
    wcscpy(wait_msg, L"Preparing Elmer Studio ");
    wcsncat(wait_msg, idx->version_w, 64);
    wcsncat(wait_msg, L" (first start only)...", 64);
    if (show_progress) progress_open_global(hinst, wait_msg);

    /* Byte 0 exclusive serializes unpacking/repair without conflicting with running instances on byte 1. */
    OVERLAPPED ov0;
    memset(&ov0, 0, sizeof(ov0));
    ov0.Offset = 0;
    if (show_progress) {
        for (;;) {
            if (LockFileEx(hTargetLock, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov0)) {
                break;
            }
            DWORD err = GetLastError();
            if (err != ERROR_LOCK_VIOLATION) {
                report_error(L"Cannot lock the Elmer Studio application folder.",
                             app_dir_long, L"LockFileEx", err, 0, 0, false);
                return false;
            }
            progress_pump_global();
            Sleep(25);
        }
    } else {
        if (!LockFileEx(hTargetLock, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ov0)) {
            DWORD err = GetLastError();
            report_error(L"Cannot lock the Elmer Studio application folder.",
                         app_dir_long, L"LockFileEx", err, 0, 0, false);
            return false;
        }
    }

    /* Double-check after acquiring byte 0: another concurrent first start may have finished. */
    if (is_install_complete(target_long, idx)) {
        UnlockFileEx(hTargetLock, 0, 1, 0, &ov0);
        progress_close_global();
        return true;
    }

    cleanup_abandoned_staging(app_dir_long);
    cleanup_deleting_folders(app_dir_long);

    /* Free space check: payload raw size + 5% + 64 KiB for NTFS metadata and marker. */
    uint64_t margin = (idx->total_raw_size / 20u) + 65536u;
    uint64_t space_needed = (idx->total_raw_size <= UINT64_MAX - margin)
                          ? (idx->total_raw_size + margin) : UINT64_MAX;
    ULARGE_INTEGER avail;
    if (!GetDiskFreeSpaceExW(app_dir_long, &avail, NULL, NULL)) {
        DWORD err = GetLastError();
        UnlockFileEx(hTargetLock, 0, 1, 0, &ov0);
        report_error(L"Cannot check available disk space for the Elmer Studio application folder.",
                     app_dir_long, L"GetDiskFreeSpaceExW", err, space_needed, UINT64_MAX, true);
        return false;
    }
    if (avail.QuadPart < space_needed) {
        UnlockFileEx(hTargetLock, 0, 1, 0, &ov0);
        report_error(L"Not enough free disk space to unpack Elmer Studio. "
                     L"Free some space or set ELMERSTUDIO_DATA to another drive.",
                     app_dir_long, NULL, 0, space_needed, avail.QuadPart, true);
        return false;
    }

    /* Create unique staging lock before staging folder so other starts never delete an active unpack. */
    HANDLE hStagingLock = INVALID_HANDLE_VALUE;
    wchar_t *staging_long = NULL;
    DWORD pid = GetCurrentProcessId();
    ULONGLONG tick = GetTickCount64();
    for (uint32_t attempt = 0; attempt < 64; attempt++) {
        wchar_t pid_s[32], tick_s[32], seq_s[32];
        u64_to_wstr((uint64_t)pid, pid_s);
        u64_to_wstr((uint64_t)tick, tick_s);
        u64_to_wstr((uint64_t)attempt, seq_s);
        WBuf sb = {0};
        wbuf_append(&sb, app_dir_long);
        wbuf_append(&sb, L"\\.unpack-");
        wbuf_append(&sb, target_name);
        wbuf_append(&sb, L"-");
        wbuf_append(&sb, pid_s);
        wbuf_append(&sb, L"-");
        wbuf_append(&sb, tick_s);
        wbuf_append(&sb, L"-");
        wbuf_append(&sb, seq_s);
        if (!sb.data) break;
        wchar_t *slock = wstr_join(sb.data, L"", L".lock");
        if (!slock) { free(sb.data); break; }
        hStagingLock = CreateFileW(slock, GENERIC_READ | GENERIC_WRITE | DELETE, 0, NULL, CREATE_NEW,
                                   FILE_ATTRIBUTE_HIDDEN | FILE_FLAG_DELETE_ON_CLOSE, NULL);
        DWORD err = (hStagingLock == INVALID_HANDLE_VALUE) ? GetLastError() : 0;
        free(slock);
        if (hStagingLock != INVALID_HANDLE_VALUE) {
            staging_long = sb.data;
            break;
        }
        free(sb.data);
        if (err != ERROR_FILE_EXISTS) {
            UnlockFileEx(hTargetLock, 0, 1, 0, &ov0);
            report_error(L"Cannot create staging lock in the Elmer Studio application folder.",
                         app_dir_long, L"CreateFileW", err, 0, 0, false);
            return false;
        }
    }
    if (hStagingLock == INVALID_HANDLE_VALUE || !staging_long) {
        UnlockFileEx(hTargetLock, 0, 1, 0, &ov0);
        report_error(L"Cannot create a unique staging folder for Elmer Studio.",
                     app_dir_long, NULL, 0, 0, 0, false);
        return false;
    }

    if (!CreateDirectoryW(staging_long, NULL)) {
        DWORD err = GetLastError();
        CloseHandle(hStagingLock);
        free(staging_long);
        UnlockFileEx(hTargetLock, 0, 1, 0, &ov0);
        report_error(L"Cannot create staging folder while unpacking Elmer Studio.",
                     app_dir_long, L"CreateDirectoryW", err, 0, 0, false);
        return false;
    }

    wchar_t unpack_msg[256];
    wcscpy(unpack_msg, L"Unpacking Elmer Studio ");
    wcsncat(unpack_msg, idx->version_w, 64);
    wcsncat(unpack_msg, L" (first start only)...", 64);
    progress_update_global(0, idx->total_raw_size, unpack_msg);

    /* If entries are packed contiguously from 0..table_offset, hash in the same read pass. */
    bool contiguous = true;
    uint64_t expected_off = 0;
    for (uint32_t i = 0; i < idx->file_count; i++) {
        if (idx->entries[i].data_offset != expected_off) {
            contiguous = false;
            break;
        }
        expected_off += idx->entries[i].comp_size;
    }
    if (expected_off != idx->table_offset) contiguous = false;

    Sha256Ctx stream_sha;
    if (contiguous) sha256_init(&stream_sha);

    uint8_t *in_buf = (uint8_t *)malloc(IO_BUF_SIZE);
    uint8_t *out_buf = (uint8_t *)malloc(IO_BUF_SIZE);
    bool ok = (in_buf != NULL && out_buf != NULL);
    if (!ok) {
        report_error(L"Not enough memory to unpack Elmer Studio.", app_dir_long, NULL, ERROR_OUTOFMEMORY, 0, 0, false);
    }

    uint64_t done_raw = 0;
    for (uint32_t i = 0; ok && i < idx->file_count; i++) {
        wchar_t *dest = wstr_join(staging_long, L"\\", idx->entries[i].rel_win);
        if (!dest) {
            report_error(L"Not enough memory while unpacking Elmer Studio.", staging_long,
                         NULL, ERROR_OUTOFMEMORY, 0, 0, false);
            ok = false;
            break;
        }
        ok = extract_one_entry(hExe, idx, &idx->entries[i], dest, in_buf, out_buf,
                               contiguous ? &stream_sha : NULL, &done_raw, space_needed);
        free(dest);
    }
    free(in_buf);
    free(out_buf);

    if (ok) {
        if (contiguous) {
            sha256_update(&stream_sha, idx->table_bytes, (size_t)idx->table_size);
            uint8_t digest[32];
            sha256_final(&stream_sha, digest);
            if (memcmp(digest, idx->payload_sha256, 32) != 0) {
                report_error(L"Damaged Elmer Studio payload: SHA-256 checksum mismatch. Download the file again.",
                             exe_path, NULL, 0, 0, 0, false);
                ok = false;
            }
        } else {
            ok = verify_payload_sha256_full(hExe, idx, exe_path);
        }
    }

    if (ok) ok = write_marker_file(staging_long, idx);

    if (ok) {
        DWORD tattr = GetFileAttributesW(target_long);
        if (tattr != INVALID_FILE_ATTRIBUTES) {
            if (tattr & FILE_ATTRIBUTE_REPARSE_POINT) {
                report_error(L"Refused to overwrite a link or junction at the Elmer Studio application folder.",
                             target_long, NULL, 0, 0, 0, false);
                ok = false;
            } else if (dir_in_use(target_long)) {
                /* Another instance runs from target_long: repair missing files in place without waiting. */
                if (!repair_target_in_place(staging_long, target_long, idx)) {
                    DWORD err = GetLastError();
                    report_error(L"Cannot repair the damaged Elmer Studio folder while files are in use.",
                                 target_long, L"MoveFileExW", err, 0, 0, false);
                    ok = false;
                }
                remove_tree_no_follow(staging_long);
            } else {
                /* MoveFileExW cannot replace an existing directory, so move the damaged one aside first. */
                wchar_t pid_s[32], tick_s[32];
                u64_to_wstr((uint64_t)pid, pid_s);
                u64_to_wstr((uint64_t)GetTickCount64(), tick_s);
                WBuf db = {0};
                wbuf_append(&db, app_dir_long);
                wbuf_append(&db, L"\\.deleting-");
                wbuf_append(&db, target_name);
                wbuf_append(&db, L"-");
                wbuf_append(&db, pid_s);
                wbuf_append(&db, L"-");
                wbuf_append(&db, tick_s);
                DWORD aside_err = 0;
                if (db.data && move_dir_with_retry(target_long, db.data, CLEANUP_RENAME_TIMEOUT_MS, true, &aside_err)) {
                    DWORD pub_err = 0;
                    if (!move_dir_with_retry(staging_long, target_long, PUBLISH_RENAME_TIMEOUT_MS, true, &pub_err)) {
                        move_dir_with_retry(db.data, target_long, CLEANUP_RENAME_TIMEOUT_MS, false, NULL);
                        report_error(L"Cannot publish unpacked Elmer Studio folder.",
                                     target_long, L"MoveFileExW", pub_err, 0, 0, false);
                        ok = false;
                    } else {
                        remove_tree_no_follow(db.data);
                    }
                } else {
                    if (!repair_target_in_place(staging_long, target_long, idx)) {
                        DWORD err = GetLastError();
                        report_error(L"Cannot repair the damaged Elmer Studio folder while files are in use.",
                                     target_long, L"MoveFileExW", err, 0, 0, false);
                        ok = false;
                    }
                    remove_tree_no_follow(staging_long);
                }
                free(db.data);
            }
        } else {
            DWORD pub_err = 0;
            if (!move_dir_with_retry(staging_long, target_long, PUBLISH_RENAME_TIMEOUT_MS, true, &pub_err)) {
                report_error(L"Cannot publish unpacked Elmer Studio folder.",
                             target_long, L"MoveFileExW", pub_err, 0, 0, false);
                ok = false;
            }
        }
    }

    if (!ok) remove_tree_no_follow(staging_long);
    CloseHandle(hStagingLock);
    free(staging_long);
    UnlockFileEx(hTargetLock, 0, 1, 0, &ov0);
    progress_close_global();
    return ok;
}

/* ------------------------------------------------------------------------- command line & invocation mode */
static bool is_headless_cmdline(const wchar_t *cmdline) {
    int argc = 0;
    LPWSTR *argv = CommandLineToArgvW(cmdline, &argc);
    if (!argv) return false;
    bool headless = false;
    if (argc >= 2) {
        const wchar_t *a1 = argv[1];
        if (wcscmp(a1, L"run") == 0 || wcscmp(a1, L"apdl") == 0 || wcscmp(a1, L"lang") == 0) {
            headless = true;
        }
    }
    for (int i = 1; i < argc && !headless; i++) {
        const wchar_t *a = argv[i];
        if (wcscmp(a, L"--quit-after") == 0 || wcsncmp(a, L"--quit-after=", 13) == 0
            || wcsncmp(a, L"--selftest-", 11) == 0
            || wcscmp(a, L"--mesh-worker") == 0
            || wcscmp(a, L"--help") == 0 || wcscmp(a, L"-h") == 0 || wcscmp(a, L"--version") == 0) {
            headless = true;
        }
    }
    LocalFree(argv);
    return headless;
}

/* Return the verbatim argument tail after argv[0] in GetCommandLineW(). */
static const wchar_t *cmdline_args_tail(const wchar_t *cmdline) {
    const wchar_t *p = cmdline;
    while (*p == L' ' || *p == L'\t') p++;
    if (*p == L'"') {
        p++;
        while (*p && *p != L'"') p++;
        if (*p == L'"') p++;
    } else {
        while (*p && *p != L' ' && *p != L'\t') p++;
    }
    return p;
}

static wchar_t *resolve_data_dir(void) {
    wchar_t *override = get_env_w(L"ELMERSTUDIO_DATA");
    if (override && override[0]) return override;
    free(override);

    wchar_t *local = get_env_w(L"LOCALAPPDATA");
    if (local && local[0]) {
        wchar_t *res = wstr_join(local, L"\\", L"ElmerStudio");
        free(local);
        return res;
    }
    free(local);

    wchar_t *home = get_env_w(L"USERPROFILE");
    if (home && home[0]) {
        wchar_t *res = wstr_join(home, L"\\", L"AppData\\Local\\ElmerStudio");
        free(home);
        return res;
    }
    free(home);
    return NULL;
}

/* ------------------------------------------------------------------------- entry point */
int WINAPI wWinMain(HINSTANCE hinst, HINSTANCE hprev, LPWSTR lpcmd, int nshow) {
    (void)hprev;
    (void)lpcmd;
    (void)nshow;

    const wchar_t *raw_cmdline = GetCommandLineW();
    bool headless = is_headless_cmdline(raw_cmdline);

    HANDLE hErr = GetStdHandle(STD_ERROR_HANDLE);
    DWORD err_type = (hErr && hErr != INVALID_HANDLE_VALUE) ? GetFileType(hErr) : FILE_TYPE_UNKNOWN;
    g_stderr_redirected = (err_type == FILE_TYPE_PIPE || err_type == FILE_TYPE_DISK);
    g_allow_dialogs = !headless && !g_stderr_redirected;
    bool show_progress = !headless;

    wchar_t *exe_path = get_own_exe_path();
    if (!exe_path) {
        report_error(L"Cannot determine the path of the Elmer Studio executable.",
                     NULL, L"GetModuleFileNameW", GetLastError(), 0, 0, false);
        return 1;
    }
    wchar_t *exe_long = to_long_path(exe_path);
    if (!exe_long) {
        report_error(L"Cannot normalize the path of the Elmer Studio executable.",
                     exe_path, L"GetFullPathNameW", GetLastError(), 0, 0, false);
        free(exe_path);
        return 1;
    }

    HANDLE hExe = CreateFileW(exe_long, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                              NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hExe == INVALID_HANDLE_VALUE) {
        report_error(L"Cannot open the Elmer Studio executable to read its payload.",
                     exe_path, L"CreateFileW", GetLastError(), 0, 0, false);
        free(exe_long);
        free(exe_path);
        return 1;
    }

    PackIndex idx;
    if (!load_pack_index(hExe, exe_path, &idx)) {
        CloseHandle(hExe);
        free(exe_long);
        free(exe_path);
        return 1;
    }

    wchar_t *data_dir = resolve_data_dir();
    if (!data_dir) {
        report_error(L"Cannot determine Elmer Studio data folder (ELMERSTUDIO_DATA, LOCALAPPDATA, USERPROFILE unset).",
                     NULL, NULL, 0, 0, 0, false);
        free_pack_index(&idx);
        CloseHandle(hExe);
        free(exe_long);
        free(exe_path);
        return 1;
    }
    wchar_t *data_long = to_long_path(data_dir);
    free(data_dir);
    if (!data_long) {
        report_error(L"Cannot resolve the Elmer Studio data folder path.",
                     NULL, L"GetFullPathNameW", GetLastError(), 0, 0, false);
        free_pack_index(&idx);
        CloseHandle(hExe);
        free(exe_long);
        free(exe_path);
        return 1;
    }

    wchar_t hash12[13];
    hex_encode_lower(idx.payload_sha256, 6, hash12);
    wchar_t *target_name = wstr_join(idx.version_w, L"-", hash12);
    wchar_t *app_dir_long = wstr_join(data_long, L"\\", L"app");
    wchar_t *target_long = (app_dir_long && target_name) ? wstr_join(app_dir_long, L"\\", target_name) : NULL;
    free(data_long);
    if (!target_name || !app_dir_long || !target_long) {
        report_error(L"Not enough memory to build Elmer Studio folder paths.",
                     NULL, NULL, ERROR_OUTOFMEMORY, 0, 0, false);
        free(target_name); free(app_dir_long); free(target_long);
        free_pack_index(&idx);
        CloseHandle(hExe);
        free(exe_long); free(exe_path);
        return 1;
    }

    /* Hold byte 1 SHARED from before is_install_complete until the child process exits. */
    HANDLE hTargetLock = acquire_version_use_lock(app_dir_long, target_name);
    if (hTargetLock == INVALID_HANDLE_VALUE) {
        free(target_name); free(app_dir_long); free(target_long);
        free_pack_index(&idx);
        CloseHandle(hExe);
        free(exe_long); free(exe_path);
        return 1;
    }

    bool ready = ensure_unpacked(hExe, exe_path, &idx, hTargetLock, app_dir_long,
                                 target_name, target_long, hinst, show_progress);
    CloseHandle(hExe);
    free_pack_index(&idx);
    free(exe_long);
    if (!ready) {
        free(exe_path);
        release_version_use_lock(hTargetLock);
        free(target_name);
        free(app_dir_long);
        free(target_long);
        return 1;
    }

    /* Expose the downloaded launcher's own path to the child for solvers/ lookup and taskbar pinning. */
    wchar_t *launcher_plain = strip_long_prefix_dup(exe_path);
    SetEnvironmentVariableW(L"ELMERSTUDIO_LAUNCHER", launcher_plain ? launcher_plain : exe_path);
    free(launcher_plain);
    free(exe_path);

    /* Build child executable path and writable command line (CreateProcessW modifies lpCommandLine). */
    wchar_t *child_long = wstr_join(target_long, L"\\", TARGET_EXE_NAME);
    wchar_t *child_plain = child_long ? strip_long_prefix_dup(child_long) : NULL;
    const wchar_t *args_tail = cmdline_args_tail(raw_cmdline);
    bool need_long_app = child_plain && wcslen(child_plain) >= 248;
    const wchar_t *child_app = need_long_app ? child_long : child_plain;

    WBuf cb = {0};
    if (child_long && child_plain) {
        wbuf_append(&cb, L"\"");
        wbuf_append(&cb, child_app);
        wbuf_append(&cb, L"\"");
        wbuf_append(&cb, args_tail);
    }
    if (!child_long || !child_plain || !cb.data) {
        report_error(L"Not enough memory to start Elmer Studio.", target_long, NULL, ERROR_OUTOFMEMORY, 0, 0, false);
        release_version_use_lock(hTargetLock);
        free(cb.data); free(child_plain); free(child_long); free(target_name); free(app_dir_long); free(target_long);
        return 1;
    }

    /* Bind child to a kill-on-close job object before it executes a single instruction. */
    HANDLE hJob = CreateJobObjectW(NULL, NULL);
    if (!hJob) {
        report_error(L"Cannot create job object for Elmer Studio.", child_plain,
                     L"CreateJobObjectW", GetLastError(), 0, 0, false);
        release_version_use_lock(hTargetLock);
        free(cb.data); free(child_plain); free(child_long); free(target_name); free(app_dir_long); free(target_long);
        return 1;
    }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli;
    memset(&jeli, 0, sizeof(jeli));
    jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(hJob, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli))) {
        report_error(L"Cannot configure job object for Elmer Studio.", child_plain,
                     L"SetInformationJobObject", GetLastError(), 0, 0, false);
        CloseHandle(hJob);
        release_version_use_lock(hTargetLock);
        free(cb.data); free(child_plain); free(child_long); free(target_name); free(app_dir_long); free(target_long);
        return 1;
    }

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    memset(&pi, 0, sizeof(pi));
    si.cb = sizeof(si);
    /* GUI-subsystem parents do not pass redirected std handles unless STARTF_USESTDHANDLES is set. */
    HANDLE hStdIn  = GetStdHandle(STD_INPUT_HANDLE);
    HANDLE hStdOut = GetStdHandle(STD_OUTPUT_HANDLE);
    HANDLE hStdErr = GetStdHandle(STD_ERROR_HANDLE);
    bool has_in  = (hStdIn  != NULL && hStdIn  != INVALID_HANDLE_VALUE);
    bool has_out = (hStdOut != NULL && hStdOut != INVALID_HANDLE_VALUE);
    bool has_err = (hStdErr != NULL && hStdErr != INVALID_HANDLE_VALUE);
    if (has_in || has_out || has_err) {
        if (has_in)  SetHandleInformation(hStdIn,  HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
        if (has_out) SetHandleInformation(hStdOut, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
        if (has_err) SetHandleInformation(hStdErr, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
        si.dwFlags    = STARTF_USESTDHANDLES;
        si.hStdInput  = hStdIn;
        si.hStdOutput = hStdOut;
        si.hStdError  = hStdErr;
    }
    if (!CreateProcessW(child_app, cb.data, NULL, NULL, TRUE, CREATE_SUSPENDED, NULL, NULL, &si, &pi)) {
        DWORD err = GetLastError();
        report_error(L"Cannot start ElmerStudio.exe.", child_plain, L"CreateProcessW", err, 0, 0, false);
        CloseHandle(hJob);
        release_version_use_lock(hTargetLock);
        free(cb.data); free(child_plain); free(child_long); free(target_name); free(app_dir_long); free(target_long);
        return 1;
    }
    free(cb.data);

    if (!AssignProcessToJobObject(hJob, pi.hProcess)) {
        DWORD err = GetLastError();
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        CloseHandle(hJob);
        release_version_use_lock(hTargetLock);
        report_error(L"Cannot assign ElmerStudio.exe to job object.", child_plain,
                     L"AssignProcessToJobObject", err, 0, 0, false);
        free(child_plain); free(child_long); free(target_name); free(app_dir_long); free(target_long);
        return 1;
    }
    if (ResumeThread(pi.hThread) == (DWORD)-1) {
        DWORD err = GetLastError();
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        CloseHandle(hJob);
        release_version_use_lock(hTargetLock);
        report_error(L"Cannot resume ElmerStudio.exe.", child_plain, L"ResumeThread", err, 0, 0, false);
        free(child_plain); free(child_long); free(target_name); free(app_dir_long); free(target_long);
        return 1;
    }
    CloseHandle(pi.hThread);
    free(child_plain);
    free(child_long);
    free(target_long);

    /* Only once the new version is running, remove unused old version folders in the background. */
    HANDLE hCleanup = NULL;
    CleanupCtx *cctx = (CleanupCtx *)malloc(sizeof(CleanupCtx));
    if (cctx) {
        cctx->app_dir_long = app_dir_long;
        cctx->own_name = target_name;
        hCleanup = CreateThread(NULL, 0, cleanup_old_versions_thread, cctx, 0, NULL);
        if (!hCleanup) {
            free(cctx->app_dir_long);
            free(cctx->own_name);
            free(cctx);
        }
    } else {
        free(app_dir_long);
        free(target_name);
    }

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess);
    release_version_use_lock(hTargetLock);

    /* Clear KILL_ON_JOB_CLOSE after normal exit so browser/Explorer windows Studio opened survive. */
    memset(&jeli, 0, sizeof(jeli));
    jeli.BasicLimitInformation.LimitFlags = 0;
    SetInformationJobObject(hJob, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    CloseHandle(hJob);

    if (hCleanup) {
        WaitForSingleObject(hCleanup, 30000);
        CloseHandle(hCleanup);
    }
    return (int)exit_code;
}
