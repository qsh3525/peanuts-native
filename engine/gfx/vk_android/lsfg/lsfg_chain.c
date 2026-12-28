// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2025 lsfg-vk
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported to C for Banana Native from Eden's src/video_core/renderer_vulkan/present/lsfg_{common,chain,shaders}.cpp: the compute passes of Lossless Scaling's
// frame generation (performance set, lsfg-vk.dll 3.3.0.0) over two input frames. The chain has Eden's fixed 56-binding descriptor set layout, one pipeline
// layout with two u32 push constants, 26 compute pipelines, layered images and three per-target descriptor sets; the constants live in one 9216-byte
// uniform buffer indexed by a dynamic offset. Every chain image is put in GENERAL layout once by lsfg_chain_prepare, on the first warm frame before the copy
// into the input; each generated target is transitioned per generation in lsfg_chain_generate. The outputs are the frame generation's own images
// (vka_framegen.c), not Eden's swapchain images
#include "../vka.h"
#include "lsfg.h"
#include <stdlib.h>
#include <string.h>

#define LSFG_FORMAT VK_FORMAT_R8G8B8A8_UNORM
#define LSFG_FLOW_FORMAT VK_FORMAT_R8_UNORM
#define LSFG_MOTION_FORMAT VK_FORMAT_R16G16B16A16_SFLOAT

enum {
    HIST = 3, MIPS = 7, ALPHA_STAGES = 4, BETA_STAGES = 5, BETA_OUTPUTS = 6, GAMMA_STAGES = 5,
    DELTA_MOTION_STAGES = 5, DELTA_DETAIL_STAGES = 5, DELTA_N = 3, FIRST_DELTA_LEVEL = MIPS - DELTA_N,
    MAX_IMAGES = 96, MAX_LAYERS = 6, NBINDINGS = 56, DESCRIPTORS_TOTAL = 226,
    SOURCE_PERIOD = 2 * HIST, GENERATION_SLOTS = LSFG_GENERATION_SLOTS, GENERATION_WAVES = MIPS * GAMMA_STAGES,
    MIPMAP_TILE = 64, NETWORK_TILE = 8, BETA_OUTPUT_TILE = 32, GENERATE_TILE = 16
};

typedef struct {
    VkImage image;
    VkDeviceMemory memory;
    VkImageView view;                       // main view: 2D_ARRAY when arrayed, else 2D
    VkImageView layer_views[MAX_LAYERS];    // 2D views of each layer
    VkExtent2D extent;
    VkFormat format;
    uint32_t layers;
    int arrayed;
} limg;

typedef struct { VkDescriptorType type; uint32_t count; } lbinding;
static const lbinding LSFG_BINDINGS[NBINDINGS] = {
    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
    {VK_DESCRIPTOR_TYPE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_SAMPLER, 1},
    {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1},                                           // 4  frames
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, MIPS}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MIPS},   // 5, 6  flow_mips
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, MIPS}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MIPS},   // 7, 8  alpha_first
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, MIPS}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MIPS},   // 9, 10 alpha_second
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, MIPS}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MIPS},   // 11,12 alpha_third
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, MIPS}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MIPS},   // 13,14 history
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1},         // 15,16 beta_first
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1},         // 17,18 beta_second
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1},         // 19,20 beta_first
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1},         // 21,22 beta_second
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, BETA_OUTPUTS}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, BETA_OUTPUTS},   // 23,24 beta_output
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, MIPS}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MIPS},   // 25,26 gamma_first
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, MIPS}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MIPS},   // 27,28 gamma_second
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, MIPS}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MIPS},   // 29,30 gamma_first
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, MIPS}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MIPS},   // 31,32 gamma_second
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, MIPS}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MIPS},   // 33,34 motion
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, DELTA_N}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, DELTA_N},   // 35,36 delta_first
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, DELTA_N}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, DELTA_N},   // 37,38 delta_second
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, DELTA_N}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, DELTA_N},   // 39,40 delta_first
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, DELTA_N}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, DELTA_N},   // 41,42 delta_second
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, DELTA_N}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, DELTA_N},   // 43,44 delta_motion
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, DELTA_N}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, DELTA_N},   // 45,46 detail_first
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, DELTA_N}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, DELTA_N},   // 47,48 detail_second
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, DELTA_N}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, DELTA_N},   // 49,50 detail_first
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, DELTA_N}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, DELTA_N},   // 51,52 detail_second
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, DELTA_N}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, DELTA_N},   // 53,54 delta_detail
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},                                           // 55 target
};

typedef struct {
    float timestamp;
    uint32_t source_index;
    uint32_t advanced_color_kind;
    uint32_t hdr_support;
    float resolution_inv_scale;
    float ui_threshold;
} lconst;
_Static_assert(sizeof(lconst) == 24, "LsfgConstants");

typedef struct { uint32_t first_iteration, iteration; } lpush;
_Static_assert(sizeof(lpush) == 8, "LsfgPushConstants");

enum { CONSTANTS_STRIDE = 256 };

struct lsfg_chain {
    int bad;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout pipeline_layout;
    VkDescriptorPool pool;
    VkDescriptorSet sets[LSFG_MAX_GENERATIONS];
    VkSampler samplers[3];
    VkBuffer constants_buf;
    VkDeviceMemory constants_mem;
    VkImage targets[LSFG_MAX_GENERATIONS];
    VkImageView target_views[LSFG_MAX_GENERATIONS];
    limg images[MAX_IMAGES];
    int nimg;
    limg *frames;
    limg *flow_mips[MIPS];
    limg *alpha_first[MIPS];
    limg *alpha_second[MIPS];
    limg *alpha_third[MIPS];
    limg *history[MIPS];
    limg *beta_first[1];
    limg *beta_second[1];
    limg *beta_output[BETA_OUTPUTS];
    limg *gamma_first[MIPS];
    limg *gamma_second[MIPS];
    limg *motion[MIPS];
    limg *delta_first[DELTA_N];
    limg *delta_second[DELTA_N];
    limg *delta_motion[DELTA_N];
    limg *detail_first[DELTA_N];
    limg *detail_second[DELTA_N];
    limg *delta_detail[DELTA_N];
    VkPipeline pipe_mipmaps, pipe_generate;
    VkPipeline pipe_alpha[ALPHA_STAGES];
    VkPipeline pipe_beta[BETA_STAGES];
    VkPipeline pipe_gamma[GAMMA_STAGES];
    VkPipeline pipe_delta_motion[DELTA_MOTION_STAGES];
    VkPipeline pipe_delta_detail[DELTA_DETAIL_STAGES];
    int prepared;
};

static size_t generation_slot(size_t generation_count, size_t generation) {
    return (generation_count - 1) * generation_count / 2 + generation;
}

static VkDeviceSize constants_offset(size_t slot, uint64_t frame_count) {
    return (VkDeviceSize)(slot * SOURCE_PERIOD + frame_count % SOURCE_PERIOD) * CONSTANTS_STRIDE;
}

static uint32_t group_count(uint32_t size, uint32_t tile) {
    return (size + tile - 1) / tile;
}

static VkExtent2D halve_extent(VkExtent2D e) {
    return (VkExtent2D){(e.width + 1) >> 1, (e.height + 1) >> 1};
}

static VkExtent2D shift_extent(VkExtent2D e, size_t shift) {
    return (VkExtent2D){e.width >> shift, e.height >> shift};
}

static VkResult view_new(VkImageView *out, VkImage image, VkFormat format, VkImageViewType type, uint32_t base_layer, uint32_t layer_count) {
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = image;
    vi.viewType = type;
    vi.format = format;
    vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange.baseMipLevel = 0;
    vi.subresourceRange.levelCount = 1;
    vi.subresourceRange.baseArrayLayer = base_layer;
    vi.subresourceRange.layerCount = layer_count;
    return vk.vkCreateImageView(V.dev, &vi, NULL, out);
}

// Eden's LsfgImage: arrayed when layers_ != 0 (even a single-layer arrayed image gets a 2D_ARRAY main view), and a 2D view of each layer.
static limg *img_new(lsfg_chain *c, VkExtent2D ext, VkFormat fmt, uint32_t layers_param) {
    if (c->bad) return NULL;
    if (c->nimg >= MAX_IMAGES) { VRED("lsfg: more than %d images", MAX_IMAGES); c->bad = 1; return NULL; }
    limg *im = &c->images[c->nimg++];
    im->extent = (VkExtent2D){ext.width ? ext.width : 1, ext.height ? ext.height : 1};
    im->format = fmt;
    im->arrayed = layers_param != 0;
    im->layers = layers_param ? layers_param : 1;

    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = (VkExtent3D){im->extent.width, im->extent.height, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = im->layers;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult r = vk.vkCreateImage(V.dev, &ci, NULL, &im->image);
    VkMemoryRequirements mr = {0};
    if (!r) vk.vkGetImageMemoryRequirements(V.dev, im->image, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    if (!r) {
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        if (ai.memoryTypeIndex == UINT32_MAX) r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    if (!r) r = vk.vkAllocateMemory(V.dev, &ai, NULL, &im->memory);
    if (!r) r = vk.vkBindImageMemory(V.dev, im->image, im->memory, 0);
    if (!r) {
        const VkImageViewType main_type = im->arrayed ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        r = view_new(&im->view, im->image, fmt, main_type, 0, im->layers);
    }
    for (uint32_t layer = 0; !r && layer < im->layers; layer++) {
        r = view_new(&im->layer_views[layer], im->image, fmt, VK_IMAGE_VIEW_TYPE_2D, layer, 1);
    }
    if (r) {
        VRED("lsfg: image %ux%u x%u format %d: %d", im->extent.width, im->extent.height, im->layers, fmt, r);
        c->bad = 1;
        return NULL;
    }
    return im;
}

static VkPipeline pipe_new(lsfg_chain *c, const lsfg_modules *mods, uint32_t id) {
    if (c->bad) return VK_NULL_HANDLE;
    const lsfg_module *m = lsfg_module_get(mods, id);
    if (!m || !m->words || !m->nwords) { VRED("lsfg: shader %u is missing", id); c->bad = 1; return VK_NULL_HANDLE; }
    VkShaderModule sm = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = (size_t)m->nwords * 4;
    mi.pCode = m->words;
    VkResult r = vk.vkCreateShaderModule(V.dev, &mi, NULL, &sm);
    VkPipeline p = VK_NULL_HANDLE;
    if (!r) {
        VkComputePipelineCreateInfo pi = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pi.stage.module = sm;
        pi.stage.pName = "main";
        pi.layout = c->pipeline_layout;
        pi.basePipelineHandle = VK_NULL_HANDLE;
        pi.basePipelineIndex = 0;
        r = vk.vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &pi, NULL, &p);
    }
    if (sm) vk.vkDestroyShaderModule(V.dev, sm, NULL);
    if (r) { VRED("lsfg: pipeline of shader %u: %d", id, r); c->bad = 1; return VK_NULL_HANDLE; }
    return p;
}

static void create_layout_and_pipelines(lsfg_chain *c, const lsfg_modules *mods) {
    VkDescriptorSetLayoutBinding bindings[NBINDINGS];
    for (uint32_t i = 0; i < NBINDINGS; i++) {
        VkDescriptorSetLayoutBinding *b = &bindings[i];
        memset(b, 0, sizeof *b);
        b->binding = i;
        b->descriptorType = LSFG_BINDINGS[i].type;
        b->descriptorCount = LSFG_BINDINGS[i].count;
        b->stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount = NBINDINGS;
    dl.pBindings = bindings;
    VkResult r = vk.vkCreateDescriptorSetLayout(V.dev, &dl, NULL, &c->set_layout);
    if (r) { VRED("lsfg: descriptor set layout: %d", r); c->bad = 1; return; }
    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(lpush)};
    VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &c->set_layout;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &pcr;
    r = vk.vkCreatePipelineLayout(V.dev, &pl, NULL, &c->pipeline_layout);
    if (r) { VRED("lsfg: pipeline layout: %d", r); c->bad = 1; return; }

    c->pipe_mipmaps = pipe_new(c, mods, LSFG_SH_MIPMAPS);
    c->pipe_generate = pipe_new(c, mods, LSFG_SH_GENERATE);
    for (uint32_t i = 0; i < GAMMA_STAGES && !c->bad; i++) c->pipe_gamma[i] = pipe_new(c, mods, LSFG_SH_GAMMA + i);
    for (uint32_t i = 0; i < DELTA_MOTION_STAGES && !c->bad; i++) c->pipe_delta_motion[i] = pipe_new(c, mods, LSFG_SH_DELTA_MOTION + i);
    for (uint32_t i = 0; i < ALPHA_STAGES && !c->bad; i++) c->pipe_alpha[i] = pipe_new(c, mods, LSFG_SH_ALPHA + i);
    for (uint32_t i = 0; i < DELTA_DETAIL_STAGES && !c->bad; i++) c->pipe_delta_detail[i] = pipe_new(c, mods, LSFG_SH_DELTA_DETAIL + i);
    for (uint32_t i = 0; i < BETA_STAGES && !c->bad; i++) c->pipe_beta[i] = pipe_new(c, mods, LSFG_SH_BETA + i);
}

static void create_images(lsfg_chain *c, VkExtent2D extent, float flow_scale) {
    if (c->bad) return;
    const VkExtent2D flow_extent = {
        (uint32_t)((float)extent.width * flow_scale) ? (uint32_t)((float)extent.width * flow_scale) : 1,
        (uint32_t)((float)extent.height * flow_scale) ? (uint32_t)((float)extent.height * flow_scale) : 1,
    };
    c->frames = img_new(c, extent, LSFG_FORMAT, 2);
    for (size_t i = 0; i < MIPS && !c->bad; i++) c->flow_mips[i] = img_new(c, shift_extent(flow_extent, i), LSFG_FLOW_FORMAT, 0);
    for (size_t i = 0; i < MIPS && !c->bad; i++) {
        const VkExtent2D half = halve_extent(c->flow_mips[MIPS - 1 - i]->extent);
        const VkExtent2D quarter = halve_extent(half);
        c->alpha_first[i] = img_new(c, half, LSFG_FORMAT, 1);
        c->alpha_second[i] = img_new(c, half, LSFG_FORMAT, 1);
        c->alpha_third[i] = img_new(c, quarter, LSFG_FORMAT, 2);
        c->history[i] = img_new(c, quarter, LSFG_FORMAT, 2 * HIST);
        c->gamma_first[i] = img_new(c, quarter, LSFG_FORMAT, 3);
        c->gamma_second[i] = img_new(c, quarter, LSFG_FORMAT, 2);
        c->motion[i] = img_new(c, quarter, LSFG_MOTION_FORMAT, 0);
    }
    if (c->bad) return;
    const VkExtent2D beta_extent = c->history[MIPS - 1]->extent;
    c->beta_first[0] = img_new(c, beta_extent, LSFG_FORMAT, 2);
    c->beta_second[0] = img_new(c, beta_extent, LSFG_FORMAT, 2);
    for (size_t i = 0; i < BETA_OUTPUTS && !c->bad; i++) c->beta_output[i] = img_new(c, shift_extent(beta_extent, i), LSFG_FLOW_FORMAT, 0);
    for (size_t i = 0; i < DELTA_N && !c->bad; i++) {
        const VkExtent2D size = c->history[FIRST_DELTA_LEVEL + i]->extent;
        c->delta_first[i] = img_new(c, size, LSFG_FORMAT, 3);
        c->delta_second[i] = img_new(c, size, LSFG_FORMAT, 2);
        c->delta_motion[i] = img_new(c, size, LSFG_MOTION_FORMAT, 0);
        c->detail_first[i] = img_new(c, size, LSFG_FORMAT, 1);
        c->detail_second[i] = img_new(c, size, LSFG_FORMAT, 1);
        c->delta_detail[i] = img_new(c, size, LSFG_MOTION_FORMAT, 0);
    }
}

static void create_constants(lsfg_chain *c, float flow_scale) {
    if (c->bad) return;
    const VkDeviceSize size = constants_offset(GENERATION_SLOTS, 0);
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = vk.vkCreateBuffer(V.dev, &bi, NULL, &c->constants_buf);
    VkMemoryRequirements mr = {0};
    if (!r) vk.vkGetBufferMemoryRequirements(V.dev, c->constants_buf, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    if (!r) {
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
        if (ai.memoryTypeIndex == UINT32_MAX) r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    if (!r) r = vk.vkAllocateMemory(V.dev, &ai, NULL, &c->constants_mem);
    if (!r) r = vk.vkBindBufferMemory(V.dev, c->constants_buf, c->constants_mem, 0);
    void *map = NULL;
    if (!r) r = vk.vkMapMemory(V.dev, c->constants_mem, 0, VK_WHOLE_SIZE, 0, &map);
    if (!r) {
        uint8_t *bytes = map;
        memset(bytes, 0, (size_t)size);
        for (size_t count = 1; count <= LSFG_MAX_GENERATIONS; count++) {
            for (size_t generation = 0; generation < count; generation++) {
                for (uint32_t source = 0; source < SOURCE_PERIOD; source++) {
                    const lconst values = {
                        .timestamp = (float)(generation + 1) / (float)(count + 1),
                        .source_index = source,
                        .advanced_color_kind = 0,
                        .hdr_support = 0,
                        .resolution_inv_scale = 1.0f / flow_scale,
                        .ui_threshold = 0.5f,
                    };
                    const VkDeviceSize off = constants_offset(generation_slot(count, generation), source);
                    memcpy(bytes + off, &values, sizeof values);
                }
            }
        }
        vk.vkUnmapMemory(V.dev, c->constants_mem);
    }
    if (r) { VRED("lsfg: constants buffer: %d", r); c->bad = 1; }
}

static VkSampler sampler_new(lsfg_chain *c, VkSamplerAddressMode address_mode, VkBorderColor border_color) {
    VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = VK_FILTER_LINEAR;
    si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    si.addressModeU = address_mode;
    si.addressModeV = address_mode;
    si.addressModeW = address_mode;
    si.mipLodBias = 0.0f;
    si.anisotropyEnable = VK_FALSE;
    si.maxAnisotropy = 0.0f;
    si.compareEnable = VK_FALSE;
    si.compareOp = VK_COMPARE_OP_NEVER;
    si.minLod = 0.0f;
    si.maxLod = VK_LOD_CLAMP_NONE;
    si.borderColor = border_color;
    si.unnormalizedCoordinates = VK_FALSE;
    VkSampler s = VK_NULL_HANDLE;
    if (vk.vkCreateSampler(V.dev, &si, NULL, &s)) { VRED("lsfg: sampler"); c->bad = 1; }
    return s;
}

static void create_samplers(lsfg_chain *c) {
    if (c->bad) return;
    c->samplers[0] = sampler_new(c, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
    c->samplers[1] = sampler_new(c, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE);
    c->samplers[2] = sampler_new(c, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
}

// Eden's SetWriter: one VkWriteDescriptorSet per binding in binding order, carrying all its image infos in one write.
typedef struct {
    lsfg_chain *c;
    VkDescriptorSet set;
    uint32_t nw, ni;
    VkWriteDescriptorSet writes[NBINDINGS];
    VkDescriptorImageInfo images[256];
    VkDescriptorBufferInfo buffer;
} lwriter;

static void w_start(lwriter *w, lsfg_chain *c, VkDescriptorSet set) {
    memset(w, 0, sizeof *w);
    w->c = c;
    w->set = set;
}

static int w_check(lwriter *w, VkDescriptorType type, uint32_t count) {
    if (w->nw >= NBINDINGS) { VRED("lsfg: more than %d descriptor writes", NBINDINGS); w->c->bad = 1; return 0; }
    const lbinding *b = &LSFG_BINDINGS[w->nw];
    if (b->type != type || b->count != count) {
        VRED("lsfg: descriptor binding %u (want %d x%u, got %d x%u)", w->nw, b->type, b->count, type, count);
        w->c->bad = 1;
        return 0;
    }
    return 1;
}

static void w_ubo(lwriter *w) {
    const uint32_t b = w->nw;
    if (!w_check(w, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1)) return;
    w->buffer = (VkDescriptorBufferInfo){w->c->constants_buf, 0, sizeof(lconst)};
    w->writes[b] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = w->set, .dstBinding = b, .dstArrayElement = 0,
        .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &w->buffer,
    };
    w->nw++;
}

static void w_sampler(lwriter *w, VkSampler sampler) {
    const uint32_t b = w->nw;
    if (!w_check(w, VK_DESCRIPTOR_TYPE_SAMPLER, 1)) return;
    if (w->ni >= (uint32_t)(sizeof w->images / sizeof w->images[0])) { w->c->bad = 1; return; }
    w->images[w->ni] = (VkDescriptorImageInfo){sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    w->writes[b] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = w->set, .dstBinding = b, .dstArrayElement = 0,
        .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = &w->images[w->ni],
    };
    w->ni++;
    w->nw++;
}

static void w_image_view(lwriter *w, VkDescriptorType type, VkImageView view) {
    const uint32_t b = w->nw;
    if (!w_check(w, type, 1)) return;
    if (w->ni >= (uint32_t)(sizeof w->images / sizeof w->images[0])) { w->c->bad = 1; return; }
    w->images[w->ni] = (VkDescriptorImageInfo){VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    w->writes[b] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = w->set, .dstBinding = b, .dstArrayElement = 0,
        .descriptorCount = 1, .descriptorType = type, .pImageInfo = &w->images[w->ni],
    };
    w->ni++;
    w->nw++;
}

static void w_images(lwriter *w, VkDescriptorType type, limg *const *images, uint32_t count) {
    const uint32_t b = w->nw;
    if (!w_check(w, type, count)) return;
    const uint32_t first = w->ni;
    if (first + count > (uint32_t)(sizeof w->images / sizeof w->images[0])) { w->c->bad = 1; return; }
    for (uint32_t i = 0; i < count; i++) {
        w->images[w->ni] = (VkDescriptorImageInfo){VK_NULL_HANDLE, images[i] ? images[i]->view : VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL};
        w->ni++;
    }
    w->writes[b] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = w->set, .dstBinding = b, .dstArrayElement = 0,
        .descriptorCount = count, .descriptorType = type, .pImageInfo = &w->images[first],
    };
    w->nw++;
}

static void set_write(lsfg_chain *c, uint32_t target) {
    lwriter w;
    w_start(&w, c, c->sets[target]);
    w_ubo(&w);
    for (int i = 0; i < 3; i++) w_sampler(&w, c->samplers[i]);
    w_image_view(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->frames->view);
    w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->flow_mips, MIPS);
    w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->flow_mips, MIPS);
    w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->alpha_first, MIPS);
    w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->alpha_first, MIPS);
    w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->alpha_second, MIPS);
    w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->alpha_second, MIPS);
    w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->alpha_third, MIPS);
    w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->alpha_third, MIPS);
    w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->history, MIPS);
    w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->history, MIPS);
    for (int i = 0; i < 2; i++) {
        w_image_view(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->beta_first[0]->view);
        w_image_view(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->beta_first[0]->view);
        w_image_view(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->beta_second[0]->view);
        w_image_view(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->beta_second[0]->view);
    }
    w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->beta_output, BETA_OUTPUTS);
    w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->beta_output, BETA_OUTPUTS);
    for (int i = 0; i < 2; i++) {
        w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->gamma_first, MIPS);
        w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->gamma_first, MIPS);
        w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->gamma_second, MIPS);
        w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->gamma_second, MIPS);
    }
    w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->motion, MIPS);
    w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->motion, MIPS);
    for (int i = 0; i < 2; i++) {
        w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->delta_first, DELTA_N);
        w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->delta_first, DELTA_N);
        w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->delta_second, DELTA_N);
        w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->delta_second, DELTA_N);
    }
    w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->delta_motion, DELTA_N);
    w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->delta_motion, DELTA_N);
    for (int i = 0; i < 2; i++) {
        w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->detail_first, DELTA_N);
        w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->detail_first, DELTA_N);
        w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->detail_second, DELTA_N);
        w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->detail_second, DELTA_N);
    }
    w_images(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->delta_detail, DELTA_N);
    w_images(&w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c->delta_detail, DELTA_N);
    w_image_view(&w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c->target_views[target]);
    if (w.nw != NBINDINGS) { VRED("lsfg: %u of %d descriptor bindings written", w.nw, NBINDINGS); c->bad = 1; return; }
    if (!c->bad) vk.vkUpdateDescriptorSets(V.dev, w.nw, w.writes, 0, NULL);
}

static void create_sets(lsfg_chain *c) {
    if (c->bad) return;
    for (int i = 0; i < LSFG_MAX_GENERATIONS; i++) {
        if (!c->targets[i] || !c->target_views[i]) { VRED("lsfg: missing output %d", i); c->bad = 1; return; }
    }
    VkDescriptorPoolSize ps[4] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, (uint32_t)(DESCRIPTORS_TOTAL * LSFG_MAX_GENERATIONS)},
        {VK_DESCRIPTOR_TYPE_SAMPLER, (uint32_t)(DESCRIPTORS_TOTAL * LSFG_MAX_GENERATIONS)},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, (uint32_t)(DESCRIPTORS_TOTAL * LSFG_MAX_GENERATIONS)},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, (uint32_t)(DESCRIPTORS_TOTAL * LSFG_MAX_GENERATIONS)},
    };
    VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = LSFG_MAX_GENERATIONS;
    pi.poolSizeCount = 4;
    pi.pPoolSizes = ps;
    VkResult r = vk.vkCreateDescriptorPool(V.dev, &pi, NULL, &c->pool);
    if (r) { VRED("lsfg: descriptor pool: %d", r); c->bad = 1; return; }
    VkDescriptorSetLayout layouts[LSFG_MAX_GENERATIONS];
    for (int i = 0; i < LSFG_MAX_GENERATIONS; i++) layouts[i] = c->set_layout;
    VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = c->pool;
    ai.descriptorSetCount = LSFG_MAX_GENERATIONS;
    ai.pSetLayouts = layouts;
    r = vk.vkAllocateDescriptorSets(V.dev, &ai, c->sets);
    if (r) { VRED("lsfg: descriptor sets: %d", r); c->bad = 1; return; }
    for (uint32_t i = 0; i < LSFG_MAX_GENERATIONS && !c->bad; i++) set_write(c, i);
}

void lsfg_chain_free(lsfg_chain *c);

lsfg_chain *lsfg_chain_new(const lsfg_modules *mods, VkExtent2D ext, float flow_scale, VkImage outs[LSFG_MAX_GENERATIONS], VkImageView out_views[LSFG_MAX_GENERATIONS]) {
    if (!mods || !outs || !out_views || !(flow_scale > 0.0f)) return NULL;
    lsfg_chain *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    for (int i = 0; i < LSFG_MAX_GENERATIONS; i++) { c->targets[i] = outs[i]; c->target_views[i] = out_views[i]; }
    create_layout_and_pipelines(c, mods);
    create_images(c, ext, flow_scale);
    create_constants(c, flow_scale);
    create_samplers(c);
    create_sets(c);
    if (c->bad) { lsfg_chain_free(c); return NULL; }
    VLOG("lsfg: chain %ux%u, flow %ux%u (scale %.2f): %d images", c->frames->extent.width, c->frames->extent.height,
         c->flow_mips[0]->extent.width, c->flow_mips[0]->extent.height, flow_scale, c->nimg);
    return c;
}

void lsfg_chain_free(lsfg_chain *c) {
    if (!c) return;
    for (int i = 0; i < c->nimg; i++) {
        limg *im = &c->images[i];
        for (uint32_t layer = 0; layer < im->layers && layer < MAX_LAYERS; layer++) {
            if (im->layer_views[layer]) vk.vkDestroyImageView(V.dev, im->layer_views[layer], NULL);
        }
        if (im->view) vk.vkDestroyImageView(V.dev, im->view, NULL);
        if (im->image) vk.vkDestroyImage(V.dev, im->image, NULL);
        if (im->memory) vk.vkFreeMemory(V.dev, im->memory, NULL);
    }
    for (int i = 0; i < GAMMA_STAGES; i++) if (c->pipe_gamma[i]) vk.vkDestroyPipeline(V.dev, c->pipe_gamma[i], NULL);
    for (int i = 0; i < DELTA_MOTION_STAGES; i++) if (c->pipe_delta_motion[i]) vk.vkDestroyPipeline(V.dev, c->pipe_delta_motion[i], NULL);
    for (int i = 0; i < ALPHA_STAGES; i++) if (c->pipe_alpha[i]) vk.vkDestroyPipeline(V.dev, c->pipe_alpha[i], NULL);
    for (int i = 0; i < DELTA_DETAIL_STAGES; i++) if (c->pipe_delta_detail[i]) vk.vkDestroyPipeline(V.dev, c->pipe_delta_detail[i], NULL);
    for (int i = 0; i < BETA_STAGES; i++) if (c->pipe_beta[i]) vk.vkDestroyPipeline(V.dev, c->pipe_beta[i], NULL);
    if (c->pipe_mipmaps) vk.vkDestroyPipeline(V.dev, c->pipe_mipmaps, NULL);
    if (c->pipe_generate) vk.vkDestroyPipeline(V.dev, c->pipe_generate, NULL);
    if (c->pipeline_layout) vk.vkDestroyPipelineLayout(V.dev, c->pipeline_layout, NULL);
    if (c->pool) vk.vkDestroyDescriptorPool(V.dev, c->pool, NULL);
    if (c->set_layout) vk.vkDestroyDescriptorSetLayout(V.dev, c->set_layout, NULL);
    for (int i = 0; i < 3; i++) if (c->samplers[i]) vk.vkDestroySampler(V.dev, c->samplers[i], NULL);
    if (c->constants_buf) vk.vkDestroyBuffer(V.dev, c->constants_buf, NULL);
    if (c->constants_mem) vk.vkFreeMemory(V.dev, c->constants_mem, NULL);
    free(c);
}

// Eden's ComputeBarrier: one compute pass's writes before the next pass reads or overwrites them.
static void compute_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

static void chain_bind(const lsfg_chain *c, VkCommandBuffer cb, size_t set, size_t slot, uint64_t frame_count) {
    const uint32_t offset = (uint32_t)constants_offset(slot, frame_count);
    vk.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipeline_layout, 0, 1, &c->sets[set], 1, &offset);
}

static void chain_dispatch(const lsfg_chain *c, VkCommandBuffer cb, VkPipeline pipe, size_t iteration, VkExtent2D extent, uint32_t tile) {
    vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    const lpush push = {.first_iteration = iteration == 0 ? 1u : 0u, .iteration = (uint32_t)iteration};
    vk.vkCmdPushConstants(cb, c->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof push, &push);
    vk.vkCmdDispatch(cb, group_count(extent.width, tile), group_count(extent.height, tile), 1);
}

// Once, before the first copy into the input: every chain image from UNDEFINED to GENERAL. Targets are not touched here: each generation transitions
// its own target in lsfg_chain_generate. (TRANSFER is in the destination scope for Peanuts' copy/blit into frames.)
void lsfg_chain_prepare(lsfg_chain *c, VkCommandBuffer cb) {
    if (!c || c->prepared) return;
    c->prepared = 1;
    VkImageMemoryBarrier barriers[MAX_IMAGES];
    uint32_t n = 0;
    for (int i = 0; i < c->nimg; i++) {
        VkImageMemoryBarrier *b = &barriers[n++];
        memset(b, 0, sizeof *b);
        b->sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b->srcAccessMask = 0;
        b->dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        b->oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b->newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b->srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b->dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b->image = c->images[i].image;
        b->subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        b->subresourceRange.baseMipLevel = 0;
        b->subresourceRange.levelCount = 1;
        b->subresourceRange.baseArrayLayer = 0;
        b->subresourceRange.layerCount = VK_REMAINING_ARRAY_LAYERS;
    }
    if (!n) return;
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, n, barriers);
}

VkImage lsfg_chain_input(lsfg_chain *c, uint64_t count, uint32_t *layer) {
    if (layer) *layer = (uint32_t)(count % 2);
    return c ? c->frames->image : VK_NULL_HANDLE;
}

// Eden's VisitDebugImages: 34 images (in0, flow_mip0..6, alpha0..6, beta0..5, motion0..6, delta_motion0..2, delta_detail0..2), layer 0.
int lsfg_chain_debug_images(lsfg_chain *c, lsfg_dbg_img *out, int max) {
    static const char *const flow_names[MIPS] = {"flow_mip0", "flow_mip1", "flow_mip2", "flow_mip3", "flow_mip4", "flow_mip5", "flow_mip6"};
    static const char *const alpha_names[MIPS] = {"alpha0", "alpha1", "alpha2", "alpha3", "alpha4", "alpha5", "alpha6"};
    static const char *const beta_names[BETA_OUTPUTS] = {"beta0", "beta1", "beta2", "beta3", "beta4", "beta5"};
    static const char *const motion_names[MIPS] = {"motion0", "motion1", "motion2", "motion3", "motion4", "motion5", "motion6"};
    static const char *const delta_motion_names[DELTA_N] = {"delta_motion0", "delta_motion1", "delta_motion2"};
    static const char *const delta_detail_names[DELTA_N] = {"delta_detail0", "delta_detail1", "delta_detail2"};
    if (!c || !out || max <= 0) return 0;
    int n = 0;
#define DBG_ADD(im, name) do { if (n < max && (im)) out[n++] = (lsfg_dbg_img){(im)->image, (im)->extent, (im)->format, (name), 0}; } while (0)
    DBG_ADD(c->frames, "in0");
    for (int i = 0; i < MIPS; i++) DBG_ADD(c->flow_mips[i], flow_names[i]);
    for (int i = 0; i < MIPS; i++) DBG_ADD(c->history[i], alpha_names[i]);
    for (int i = 0; i < BETA_OUTPUTS; i++) DBG_ADD(c->beta_output[i], beta_names[i]);
    for (int i = 0; i < MIPS; i++) DBG_ADD(c->motion[i], motion_names[i]);
    for (int i = 0; i < DELTA_N; i++) DBG_ADD(c->delta_motion[i], delta_motion_names[i]);
    for (int i = 0; i < DELTA_N; i++) DBG_ADD(c->delta_detail[i], delta_detail_names[i]);
#undef DBG_ADD
    return n;
}

// Eden's LsfgChain::DispatchShared: mipmaps of the new frame, the 4 alpha stages at every level, beta.
void lsfg_chain_shared(lsfg_chain *c, VkCommandBuffer cb, uint64_t count) {
    if (!c) return;
    chain_bind(c, cb, 0, 0, count);
    // Peanuts copied/blitted the game frame into frames (transfer) before this: make that write visible to MIPMAPS, and the previous compute writes
    // visible as Eden's first ComputeBarrier does.
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    chain_dispatch(c, cb, c->pipe_mipmaps, 0, c->flow_mips[0]->extent, MIPMAP_TILE);

    for (size_t stage = 0; stage < ALPHA_STAGES; stage++) {
        compute_barrier(cb);
        limg *const *outputs = stage < 2 ? c->alpha_first : c->history;
        for (size_t i = 0; i < MIPS; i++) {
            chain_dispatch(c, cb, c->pipe_alpha[stage], i, outputs[i]->extent, NETWORK_TILE);
        }
    }

    for (size_t stage = 0; stage < BETA_STAGES; stage++) {
        compute_barrier(cb);
        const int last = stage + 1 == BETA_STAGES;
        chain_dispatch(c, cb, c->pipe_beta[stage], 0, c->beta_first[0]->extent, last ? BETA_OUTPUT_TILE : NETWORK_TILE);
    }
}

// Eden's LsfgChain::DispatchGeneration: gamma at each level (delta at the finest three) for the generation's slot, then generate into its target.
void lsfg_chain_generate(lsfg_chain *c, VkCommandBuffer cb, uint64_t count, size_t ngen, size_t gen) {
    if (!c || gen >= LSFG_MAX_GENERATIONS || ngen > LSFG_MAX_GENERATIONS || gen >= ngen) return;
    const size_t slot = generation_slot(ngen, gen);
    chain_bind(c, cb, gen, slot, count);

    for (size_t wave = 0; wave < GENERATION_WAVES; wave++) {
        const size_t level = wave / GAMMA_STAGES;
        const size_t stage = wave % GAMMA_STAGES;
        const VkExtent2D extent = c->history[level]->extent;
        compute_barrier(cb);
        chain_dispatch(c, cb, c->pipe_gamma[stage], level, extent, NETWORK_TILE);
        if (level >= FIRST_DELTA_LEVEL) {
            const size_t delta = level - FIRST_DELTA_LEVEL;
            chain_dispatch(c, cb, c->pipe_delta_motion[stage], delta, extent, NETWORK_TILE);
            chain_dispatch(c, cb, c->pipe_delta_detail[stage], delta, extent, NETWORK_TILE);
        }
    }

    compute_barrier(cb);
    VkImageMemoryBarrier target_barrier = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    target_barrier.srcAccessMask = 0;
    target_barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    target_barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    target_barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    target_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    target_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    target_barrier.image = c->targets[gen];
    target_barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    target_barrier.subresourceRange.baseMipLevel = 0;
    target_barrier.subresourceRange.levelCount = 1;
    target_barrier.subresourceRange.baseArrayLayer = 0;
    target_barrier.subresourceRange.layerCount = VK_REMAINING_ARRAY_LAYERS;
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &target_barrier);
    chain_dispatch(c, cb, c->pipe_generate, 0, c->frames->extent, GENERATE_TILE);
    // Eden's COMPUTE -> FRAGMENT target barrier for its present; Peanuts' present samples the output in a fragment shader after the full barrier at the end of
    // vka_framegen.c's command buffer and the submission's timeline wait, and fg_dump waits on the submission's fence.
    target_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    target_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    target_barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    target_barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &target_barrier);
}
