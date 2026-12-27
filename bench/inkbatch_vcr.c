/* Local CPU binding for the VC Reader ABI. No access to the VC3D catalogue. */
#include "vc_reader_c.h"
#include <limits.h>
#include <math.h>
#include <string.h>

int ib_abi(void) {
    return vcr_abi_version() == VCR_C_ABI_VERSION && VCR_C_ABI_VERSION == 1;
}

const char *ib_error(void) { return vcr_last_error(); }
void ib_close(vcr_volume *v) { if (v) vcr_volume_release(v); }

int ib_open(const char *folder, int64_t *metadata, vcr_volume **out) {
    if (!folder || !metadata || !out || !ib_abi()) return -1;
    *out = NULL;
    vcr_open_options opt;
    vcr_open_options_init(&opt);
    opt.offline = 1;
    opt.cache_writes = 0;
    opt.memory_cache_bytes = 64 * 1024 * 1024;
    opt.gpu_cache_bytes = 0;
    opt.threads = 2;
    vcr_volume *vol = NULL;
    int rc = vcr_volume_open(folder, &opt, &vol);
    if (rc != VCR_OK) return rc;
    vcr_level_info info;
    vcr_level_info_init(&info);
    rc = vcr_volume_level_info(vol, 0, &info);
    if (rc != VCR_OK || !info.present || vcr_volume_level_count(vol) != 1 ||
        strcmp(info.dtype, "|u1") != 0) {
        vcr_volume_release(vol);
        return rc == VCR_OK ? -2 : rc;
    }
    for (int i = 0; i < 3; i++) {
        metadata[i] = info.shape[i];
        metadata[3+i] = info.chunks[i];
    }
    *out = vol;
    return 0;
}

/* An array directory is its own level zero. Do not feed volume-space points. */
int ib_read(vcr_volume *vol, int x, int y, int width, int height, int depth,
            float *values, size_t nvalues, int8_t *levels, size_t nlevels) {
    if (!vol || !values || !levels || x < 0 || y < 0 || width < 1 || height < 1 ||
        width > 4096 || height > 4096 || (depth != 17 && depth != 109) ||
        x > 16777216-width || y > 16777216-height) return -3;
    size_t area = (size_t)width * height;
    if (nvalues != area*depth || nlevels != area) return -4;
    float offsets[109];
    for (int k = 0; k < depth; k++) offsets[k] = (float)k;
    vcr_plane plane = {0};
    plane.origin[0] = (float)x;
    plane.origin[1] = (float)y;
    plane.dx[0] = plane.dy[1] = plane.normal[2] = 1;
    plane.width = width;
    plane.height = height;
    vcr_frame frame = {0};
    frame.plane = &plane;
    vcr_request req;
    vcr_request_init(&req);
    req.volume = vol;
    req.start_level = 0;
    req.fallback_levels = 0;
    req.order = 0;
    req.offsets = offsets;
    req.offset_count = depth;
    if (vcr_request_value_count(&frame, &req) != nvalues) return -4;
    vcr_result res;
    vcr_result_init(&res);
    res.values = values;
    res.values_capacity = nvalues;
    res.levels = levels;
    res.levels_capacity = nlevels;
    int rc = vcr_sample(&frame, &req, &res);
    if (rc != VCR_OK) return rc;
    if (res.width != width || res.height != height || res.layers != depth ||
        res.gpu_failed) return -5;
    return 0;
}
