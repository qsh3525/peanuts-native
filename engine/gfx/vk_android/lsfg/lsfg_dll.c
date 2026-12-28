// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2025 lsfg-vk
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported to C for Banana Native from Eden's src/video_core/frame_gen/lossless_dll.cpp: the user's own lsfg-vk.dll (Lossless Scaling) is a PE image whose RCDATA
// resources type 10 hold the frame generation shaders as SPIR-V. The performance set's modules (0, 1 and 75..98) are copied as they are: no binding renumbering,
// no native-FP16 twin lookup. Unlike Eden there is no translated-module cache: reading the image takes a few milliseconds. Nothing of the DLL is ever part of
// this repository or the APK
#include "lsfg.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DOS_MAGIC 0x5A4Du
#define PE_SIGNATURE 0x00004550u
#define PE32_MAGIC 0x010Bu
#define PE32_PLUS_MAGIC 0x020Bu
#define DOS_LFANEW_OFFSET 0x3C
#define COFF_HEADER_SIZE 20
#define OPTIONAL_HEADER_SIZE_OFFSET 16
#define SECTION_HEADER_SIZE 40
#define DATA_DIRECTORY_ENTRY_SIZE 8
#define DATA_DIRECTORY_OFFSET_PE32 96
#define DATA_DIRECTORY_OFFSET_PE32_PLUS 112
#define RESOURCE_DATA_DIRECTORY_INDEX 2
#define RESOURCE_DIRECTORY_SIZE 16
#define RESOURCE_NAMED_COUNT_OFFSET 12
#define RESOURCE_ID_COUNT_OFFSET 14
#define RESOURCE_ENTRY_SIZE 8
#define RESOURCE_SUBDIRECTORY_FLAG 0x80000000u
#define RESOURCE_TYPE_RCDATA 10
#define SPIRV_MAGIC 0x07230203u
#define SPIRV_HEADER_SIZE 20u
#define MAX_SECTIONS 1024
#define MAX_RESOURCE_ENTRIES 4096
#define MAX_RESOURCE_DIRS 4096
#define MAX_LANGUAGES 256
#define MAX_RESOURCES 4096

typedef struct { const uint8_t *p; size_t n; } img_t;
typedef struct { uint32_t va, vsize, raw, rsize; } section_t;

static int rd16(const img_t *im, size_t off, uint16_t *v) { if (off > im->n || im->n - off < 2) return 0; memcpy(v, im->p + off, 2); return 1; }
static int rd32(const img_t *im, size_t off, uint32_t *v) { if (off > im->n || im->n - off < 4) return 0; memcpy(v, im->p + off, 4); return 1; }

static int performance_ids(uint32_t *ids) {
    int k = 0;
    ids[k++] = LSFG_SH_MIPMAPS;
    ids[k++] = LSFG_SH_GENERATE;
    for (uint32_t id = LSFG_SH_GAMMA; id < LSFG_SH_GAMMA + 5; id++) ids[k++] = id;
    for (uint32_t id = LSFG_SH_DELTA_MOTION; id < LSFG_SH_DELTA_MOTION + 5; id++) ids[k++] = id;
    for (uint32_t id = LSFG_SH_ALPHA; id < LSFG_SH_ALPHA + 4; id++) ids[k++] = id;
    for (uint32_t id = LSFG_SH_DELTA_DETAIL; id < LSFG_SH_DELTA_DETAIL + 5; id++) ids[k++] = id;
    for (uint32_t id = LSFG_SH_BETA; id < LSFG_SH_BETA + 5; id++) ids[k++] = id;
    return k;
}

static size_t rva_to_off(const section_t *s, int ns, uint32_t rva, int *ok) {
    for (int i = 0; i < ns; i++) {
        uint32_t span = s[i].vsize > s[i].rsize ? s[i].vsize : s[i].rsize;
        if (!span || rva < s[i].va) continue;
        uint32_t rel = rva - s[i].va;
        if (rel < span) { *ok = 1; return (size_t)s[i].raw + rel; }
    }
    *ok = 0; return 0;
}

typedef struct { uint32_t id, offset; int is_directory, is_named; } res_entry;
typedef struct { uint32_t id; const uint8_t *p; size_t n; } res_t;

static int read_entries(const img_t *im, size_t dir, res_entry *out, int max, int *nout) {
    uint16_t nn = 0, ni = 0;
    if (!rd16(im, dir + RESOURCE_NAMED_COUNT_OFFSET, &nn) || !rd16(im, dir + RESOURCE_ID_COUNT_OFFSET, &ni)) return 0;
    size_t total = (size_t)nn + (size_t)ni;
    if (total > (size_t)max) return 0;
    for (size_t i = 0; i < total; i++) {
        size_t o = dir + RESOURCE_DIRECTORY_SIZE + i * RESOURCE_ENTRY_SIZE;
        uint32_t name = 0, data = 0;
        if (!rd32(im, o, &name) || !rd32(im, o + 4, &data)) return 0;
        out[i].id = name & ~RESOURCE_SUBDIRECTORY_FLAG;
        out[i].offset = data & ~RESOURCE_SUBDIRECTORY_FLAG;
        out[i].is_directory = (data & RESOURCE_SUBDIRECTORY_FLAG) != 0;
        out[i].is_named = (name & RESOURCE_SUBDIRECTORY_FLAG) != 0;
    }
    *nout = (int)total;
    return 1;
}

static int read_leaf(const img_t *im, const section_t *sec, int ns, size_t leaf, const uint8_t **p, size_t *n) {
    uint32_t rva = 0, size = 0;
    if (!rd32(im, leaf, &rva) || !rd32(im, leaf + 4, &size) || size == 0) return 0;
    int ok = 0;
    size_t off = rva_to_off(sec, ns, rva, &ok);
    if (!ok || off > im->n || im->n - off < size) return 0;
    *p = im->p + off;
    *n = size;
    return 1;
}

static void put_resource(res_t *out, int *nres, uint32_t id, const uint8_t *p, size_t n) {
    for (int i = 0; i < *nres; i++) if (out[i].id == id) { out[i].p = p; out[i].n = n; return; }
    if (*nres < MAX_RESOURCES) out[(*nres)++] = (res_t){id, p, n};
}

static int collect_rcdata(const img_t *im, const section_t *sec, int ns, size_t base, res_t *out, int *nres) {
    static res_entry types[MAX_RESOURCE_ENTRIES], names[MAX_RESOURCE_ENTRIES], langs[MAX_LANGUAGES];
    int nt = 0;
    if (!read_entries(im, base, types, MAX_RESOURCE_ENTRIES, &nt)) return 0;
    for (int a = 0; a < nt; a++) {
        if (types[a].is_named || types[a].id != RESOURCE_TYPE_RCDATA || !types[a].is_directory) continue;
        int nn = 0;
        if (!read_entries(im, base + types[a].offset, names, MAX_RESOURCE_ENTRIES, &nn)) return 0;
        for (int b = 0; b < nn; b++) {
            if (!names[b].is_directory) continue;
            uint32_t id = names[b].is_named ? (uint32_t)LSFG_SH_MIPMAPS : names[b].id;
            int nl = 0;
            if (!read_entries(im, base + names[b].offset, langs, MAX_LANGUAGES, &nl)) return 0;
            for (int c = 0; c < nl; c++) {
                if (langs[c].is_directory) continue;
                const uint8_t *p = NULL;
                size_t len = 0;
                if (!read_leaf(im, sec, ns, base + langs[c].offset, &p, &len)) continue;
                put_resource(out, nres, id, p, len);
                break;
            }
        }
    }
    return 1;
}

static int is_spirv(const uint8_t *p, size_t n) {
    uint32_t m = 0;
    return n > SPIRV_HEADER_SIZE && n % 4 == 0 && n >= 4 && (memcpy(&m, p, 4), m == SPIRV_MAGIC);
}

static int find_res(const res_t *res, int nres, uint32_t id) {
    for (int i = 0; i < nres; i++) if (res[i].id == id) return i;
    return -1;
}

static int read_file(const char *path, uint8_t **out, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return LSFG_NOT_INSTALLED;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return LSFG_UNREADABLE; }
    uint8_t *b = malloc((size_t)sz);
    if (!b || fread(b, 1, (size_t)sz, f) != (size_t)sz) { free(b); fclose(f); return LSFG_UNREADABLE; }
    fclose(f); *out = b; *n = (size_t)sz; return LSFG_OK;
}

static int parse(const img_t *im, res_t *res, int *nres) {
    uint16_t dos = 0; uint32_t pe = 0, sig = 0;
    if (!rd16(im, 0, &dos) || dos != DOS_MAGIC) return LSFG_NOT_PE;
    if (!rd32(im, DOS_LFANEW_OFFSET, &pe)) return LSFG_NOT_PE;
    if (!rd32(im, (size_t)pe, &sig) || sig != PE_SIGNATURE) return LSFG_NOT_PE;
    size_t opt = (size_t)pe + 4 + COFF_HEADER_SIZE;
    uint16_t om = 0;
    if (!rd16(im, opt, &om)) return LSFG_NOT_PE;
    size_t dd;
    if (om == PE32_MAGIC) dd = opt + DATA_DIRECTORY_OFFSET_PE32;
    else if (om == PE32_PLUS_MAGIC) dd = opt + DATA_DIRECTORY_OFFSET_PE32_PLUS;
    else return LSFG_NOT_PE;
    uint16_t nsec = 0, osz = 0;
    if (!rd16(im, (size_t)pe + 4 + 2, &nsec) || !rd16(im, (size_t)pe + 4 + OPTIONAL_HEADER_SIZE_OFFSET, &osz)) return LSFG_NOT_PE;
    if (nsec > MAX_SECTIONS) return LSFG_NOT_PE;
    section_t sec[MAX_SECTIONS];
    size_t tab = (size_t)pe + 4 + COFF_HEADER_SIZE + osz;
    for (int i = 0; i < (int)nsec; i++) {
        size_t o = tab + (size_t)i * SECTION_HEADER_SIZE;
        if (!rd32(im, o + 8, &sec[i].vsize) || !rd32(im, o + 12, &sec[i].va) || !rd32(im, o + 16, &sec[i].rsize) || !rd32(im, o + 20, &sec[i].raw)) return LSFG_NOT_PE;
    }
    uint32_t rrva = 0;
    if (!rd32(im, dd + RESOURCE_DATA_DIRECTORY_INDEX * DATA_DIRECTORY_ENTRY_SIZE, &rrva) || rrva == 0) return LSFG_MISSING_SHADERS;
    int ok = 0;
    size_t base = rva_to_off(sec, (int)nsec, rrva, &ok);
    if (!ok) return LSFG_NOT_PE;
    *nres = 0;
    if (!collect_rcdata(im, sec, (int)nsec, base, res, nres)) return LSFG_MISSING_SHADERS;
    uint32_t ids[LSFG_NMODULES];
    int nid = performance_ids(ids);
    for (int i = 0; i < nid; i++) {
        int idx = find_res(res, *nres, ids[i]);
        if (idx < 0 || !is_spirv(res[idx].p, res[idx].n)) return LSFG_MISSING_SHADERS;
    }
    return LSFG_OK;
}

int lsfg_dll_load(const char *path, lsfg_modules *out) {
    memset(out, 0, sizeof *out);
    uint8_t *b = NULL; size_t n = 0;
    int r = read_file(path, &b, &n);
    if (r) return r;
    img_t im = {b, n};
    static res_t res[MAX_RESOURCES];
    int nres = 0;
    r = parse(&im, res, &nres);
    uint32_t ids[LSFG_NMODULES];
    int nid = performance_ids(ids);
    for (int i = 0; i < nid && !r; i++) {
        int idx = find_res(res, nres, ids[i]);
        const uint8_t *p = idx >= 0 ? res[idx].p : NULL;
        size_t len = idx >= 0 ? res[idx].n : 0;
        uint32_t *w = p ? malloc(len) : NULL;
        if (!w) { r = LSFG_UNREADABLE; break; }
        memcpy(w, p, len);
        out->m[out->n++] = (lsfg_module){ids[i], (uint32_t)(len / 4), w};
    }
    free(b);
    if (r) lsfg_modules_free(out);
    return r;
}

void lsfg_modules_free(lsfg_modules *m) { for (int i = 0; i < m->n; i++) free(m->m[i].words); memset(m, 0, sizeof *m); }

const lsfg_module *lsfg_module_get(const lsfg_modules *m, uint32_t id) { for (int i = 0; i < m->n; i++) if (m->m[i].id == id) return &m->m[i]; return NULL; }

const char *lsfg_status_name(int s) {
    switch (s) {
    case LSFG_OK: return "ok";
    case LSFG_NOT_INSTALLED: return "no lsfg-vk.dll";
    case LSFG_UNREADABLE: return "lsfg-vk.dll cannot be read";
    case LSFG_NOT_PE: return "not a Windows DLL (PE image)";
    case LSFG_MISSING_SHADERS: return "lsfg-vk.dll lacks the frame generation shaders (another Lossless Scaling version?)";
    default: return "unknown";
    }
}
