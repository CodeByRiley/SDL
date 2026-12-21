/*
  Copyright (C) 1997-2026 Sam Lantinga <slouken@libsdl.org>

  This software is provided 'as-is', without any express or implied
  warranty.  In no event will the authors be held liable for any damages
  arising from the use of this software.

  Permission is granted to anyone to use this software for any purpose,
  including commercial applications, and to alter it and redistribute it
  freely.
*/

/* Validates the EmbersWake bindless table extension (SDL_GPUBindlessTable).
 *
 * Vulkan: renders headless through a table and reads every pixel back. The
 * fragment shader selects slots per pixel and per draw from uniforms, without
 * rebinding textures. It covers slots written while earlier work is pending,
 * a texture and the sampler released while registered, pipeline switches
 * between bindless and ordinary pipelines, releasing a table that pending
 * work still uses, argument validation, cross-device rejection and the
 * ordinary sampler path (SDL_BlitGPUTexture).
 *
 * Direct3D 12: checks that the backend reports tables as unsupported and that
 * the ordinary sampler path still works.
 *
 * Usage: testgpu_bindless [vulkan] [direct3d12]   (default: both)
 * Devices are created in debug mode. Install the Vulkan validation layer and
 * set VK_KHRONOS_VALIDATION_VALIDATE_SYNC=1 for synchronization checks; any
 * "Validation Error" in the output is a failure. Exit status is nonzero if a
 * check fails.
 */

#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include "testgpu_bindless.vert.spv.h"
#include "testgpu_bindless.frag.spv.h"
#include "testgpu_bindless_solid.frag.spv.h"

#define TABLE_CAPACITY 4096
#define COLUMNS        16

static int failures = 0;

#define CHECK(cond, ...)                \
    do {                                \
        if (!(cond)) {                  \
            SDL_Log("FAIL: " __VA_ARGS__); \
            failures += 1;              \
        }                               \
    } while (0)

/* Matches cbuffer Params in testgpu_bindless.frag.hlsl (std140). */
typedef struct BindlessParams
{
    Uint32 slots[COLUMNS];
    Uint32 mode;
    Uint32 draw_slot;
    Uint32 padding[2];
} BindlessParams;

static const SDL_FColor solid_color = { 12.0f / 255.0f, 34.0f / 255.0f, 56.0f / 255.0f, 1.0f };

static SDL_Color SlotColor(Uint32 slot)
{
    SDL_Color color;
    color.r = (Uint8)(slot * 53 + 17);
    color.g = (Uint8)(slot * 101 + 7);
    color.b = (Uint8)(slot * 29 + 101);
    color.a = 255;
    return color;
}

static SDL_GPUDevice *CreateDevice(const char *backend)
{
    SDL_PropertiesID props = SDL_CreateProperties();
    SDL_SetStringProperty(props, SDL_PROP_GPU_DEVICE_CREATE_NAME_STRING, backend);
    SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_DEBUGMODE_BOOLEAN, true);
    SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_SHADERS_SPIRV_BOOLEAN, true);
    SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_SHADERS_DXIL_BOOLEAN, true);
    SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_SHADERS_DXBC_BOOLEAN, true);
    SDL_GPUDevice *device = SDL_CreateGPUDeviceWithProperties(props);
    SDL_DestroyProperties(props);
    return device;
}

/* 2x2 texture. Sampler 2D textures are filled with one colour; the upload is
 * queued ahead of later submissions, so it needs no wait. */
static SDL_GPUTexture *CreateTexture(SDL_GPUDevice *device, SDL_GPUTextureType type, SDL_GPUTextureUsageFlags usage, SDL_Color color)
{
    SDL_GPUTextureCreateInfo info;
    SDL_zero(info);
    info.type = type;
    info.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    info.usage = usage;
    info.width = 2;
    info.height = 2;
    info.layer_count_or_depth = 1;
    info.num_levels = 1;
    SDL_GPUTexture *texture = SDL_CreateGPUTexture(device, &info);
    if (!texture || type != SDL_GPU_TEXTURETYPE_2D || !(usage & SDL_GPU_TEXTUREUSAGE_SAMPLER)) {
        return texture;
    }

    SDL_GPUTransferBufferCreateInfo transferInfo;
    SDL_zero(transferInfo);
    transferInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    transferInfo.size = 4 * sizeof(SDL_Color);
    SDL_GPUTransferBuffer *transfer = SDL_CreateGPUTransferBuffer(device, &transferInfo);
    SDL_Color *texels = (SDL_Color *)SDL_MapGPUTransferBuffer(device, transfer, false);
    for (int i = 0; i < 4; i += 1) {
        texels[i] = color;
    }
    SDL_UnmapGPUTransferBuffer(device, transfer);

    SDL_GPUCommandBuffer *cb = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass *copy = SDL_BeginGPUCopyPass(cb);
    SDL_GPUTextureTransferInfo source;
    SDL_zero(source);
    source.transfer_buffer = transfer;
    SDL_GPUTextureRegion destination;
    SDL_zero(destination);
    destination.texture = texture;
    destination.w = 2;
    destination.h = 2;
    destination.d = 1;
    SDL_UploadToGPUTexture(copy, &source, &destination, false);
    SDL_EndGPUCopyPass(copy);
    SDL_SubmitGPUCommandBuffer(cb);
    SDL_ReleaseGPUTransferBuffer(device, transfer);
    return texture;
}

static SDL_GPUTexture *CreateTarget(SDL_GPUDevice *device, Uint32 width, Uint32 height)
{
    SDL_GPUTextureCreateInfo info;
    SDL_zero(info);
    info.type = SDL_GPU_TEXTURETYPE_2D;
    info.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    info.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET;
    info.width = width;
    info.height = height;
    info.layer_count_or_depth = 1;
    info.num_levels = 1;
    return SDL_CreateGPUTexture(device, &info);
}

static SDL_GPUTransferBuffer *CreateReadback(SDL_GPUDevice *device, Uint32 pixels)
{
    SDL_GPUTransferBufferCreateInfo info;
    SDL_zero(info);
    info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    info.size = pixels * sizeof(SDL_Color);
    return SDL_CreateGPUTransferBuffer(device, &info);
}

static void Download(SDL_GPUCommandBuffer *cb, SDL_GPUTexture *texture, Uint32 width, Uint32 height, SDL_GPUTransferBuffer *readback)
{
    SDL_GPUCopyPass *copy = SDL_BeginGPUCopyPass(cb);
    SDL_GPUTextureRegion source;
    SDL_zero(source);
    source.texture = texture;
    source.w = width;
    source.h = height;
    source.d = 1;
    SDL_GPUTextureTransferInfo destination;
    SDL_zero(destination);
    destination.transfer_buffer = readback;
    SDL_DownloadFromGPUTexture(copy, &source, &destination);
    SDL_EndGPUCopyPass(copy);
}

static void ExpectPixels(SDL_GPUDevice *device, SDL_GPUTransferBuffer *readback, const SDL_Color *expected, Uint32 count, const char *what)
{
    const SDL_Color *pixels = (const SDL_Color *)SDL_MapGPUTransferBuffer(device, readback, false);
    if (!pixels) {
        CHECK(false, "%s: map failed: %s", what, SDL_GetError());
        return;
    }
    int mismatches = 0;
    for (Uint32 i = 0; i < count; i += 1) {
        const SDL_Color a = pixels[i], e = expected[i];
        if (a.r != e.r || a.g != e.g || a.b != e.b || a.a != e.a) {
            CHECK(false, "%s pixel %u: got %u,%u,%u,%u expected %u,%u,%u,%u",
                  what, i, a.r, a.g, a.b, a.a, e.r, e.g, e.b, e.a);
            mismatches += 1;
        }
    }
    SDL_UnmapGPUTransferBuffer(device, readback);
    SDL_Log("%s: %u pixels checked, %d mismatches", what, count, mismatches);
}

/* Ordinary sampler binding through SDL's built-in blit pipeline. */
static void TestBlit(SDL_GPUDevice *device)
{
    const SDL_Color color = { 200, 100, 50, 255 };
    SDL_GPUTexture *source = CreateTexture(device, SDL_GPU_TEXTURETYPE_2D, SDL_GPU_TEXTUREUSAGE_SAMPLER, color);
    SDL_GPUTexture *target = CreateTarget(device, 4, 4);
    SDL_GPUTransferBuffer *readback = CreateReadback(device, 16);
    if (!source || !target || !readback) {
        CHECK(false, "blit resources: %s", SDL_GetError());
        return;
    }

    SDL_GPUCommandBuffer *cb = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUBlitInfo blit;
    SDL_zero(blit);
    blit.source.texture = source;
    blit.source.w = 2;
    blit.source.h = 2;
    blit.destination.texture = target;
    blit.destination.w = 4;
    blit.destination.h = 4;
    blit.load_op = SDL_GPU_LOADOP_DONT_CARE;
    blit.filter = SDL_GPU_FILTER_NEAREST;
    SDL_BlitGPUTexture(cb, &blit);
    Download(cb, target, 4, 4, readback);
    SDL_GPUFence *fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cb);
    CHECK(fence, "blit submit: %s", SDL_GetError());
    if (fence) {
        SDL_WaitForGPUFences(device, true, &fence, 1);
        SDL_ReleaseGPUFence(device, fence);
        SDL_Color expected[16];
        for (int i = 0; i < 16; i += 1) {
            expected[i] = color;
        }
        ExpectPixels(device, readback, expected, 16, "ordinary sampler blit");
    }

    SDL_ReleaseGPUTransferBuffer(device, readback);
    SDL_ReleaseGPUTexture(device, target);
    SDL_ReleaseGPUTexture(device, source);
}

static SDL_GPUShader *CreateShader(SDL_GPUDevice *device, SDL_GPUShaderStage stage, const Uint8 *code, size_t size, Uint32 uniforms, bool bindless)
{
    SDL_GPUShaderCreateInfo info;
    SDL_zero(info);
    info.code = code;
    info.code_size = size;
    info.entrypoint = "main";
    info.format = SDL_GPU_SHADERFORMAT_SPIRV;
    info.stage = stage;
    info.num_uniform_buffers = uniforms;
    info.props = SDL_CreateProperties();
    SDL_SetBooleanProperty(info.props, SDL_PROP_GPU_SHADER_CREATE_BINDLESS_TEXTURE_TABLE_BOOLEAN, bindless);
    SDL_GPUShader *shader = SDL_CreateGPUShader(device, &info);
    SDL_DestroyProperties(info.props);
    return shader;
}

static SDL_GPUGraphicsPipeline *CreatePipeline(SDL_GPUDevice *device, SDL_GPUShader *vertex, SDL_GPUShader *fragment)
{
    SDL_GPUColorTargetDescription target;
    SDL_zero(target);
    target.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;

    SDL_GPUGraphicsPipelineCreateInfo info;
    SDL_zero(info);
    info.vertex_shader = vertex;
    info.fragment_shader = fragment;
    info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
    info.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
    info.target_info.color_target_descriptions = &target;
    info.target_info.num_color_targets = 1;
    return SDL_CreateGPUGraphicsPipeline(device, &info);
}

static void SetColumn(SDL_GPURenderPass *pass, Uint32 column)
{
    SDL_GPUViewport viewport = { (float)column, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f };
    SDL_SetGPUViewport(pass, &viewport);
}

static void DrawSlot(SDL_GPUCommandBuffer *cb, SDL_GPURenderPass *pass, Uint32 column, Uint32 slot)
{
    BindlessParams params;
    SDL_zero(params);
    params.mode = 1;
    params.draw_slot = slot;
    SetColumn(pass, column);
    SDL_PushGPUFragmentUniformData(cb, 0, &params, sizeof(params));
    SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
}

static void DrawColumns(SDL_GPUCommandBuffer *cb, SDL_GPURenderPass *pass, const Uint32 *slots)
{
    BindlessParams params;
    SDL_zero(params);
    SDL_memcpy(params.slots, slots, sizeof(params.slots));
    SDL_GPUViewport viewport = { 0.0f, 0.0f, (float)COLUMNS, 1.0f, 0.0f, 1.0f };
    SDL_SetGPUViewport(pass, &viewport);
    SDL_PushGPUFragmentUniformData(cb, 0, &params, sizeof(params));
    SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
}

static SDL_GPURenderPass *BeginPass(SDL_GPUCommandBuffer *cb, SDL_GPUTexture *target)
{
    SDL_GPUColorTargetInfo color;
    SDL_zero(color);
    color.texture = target;
    color.load_op = SDL_GPU_LOADOP_CLEAR;
    color.store_op = SDL_GPU_STOREOP_STORE;
    return SDL_BeginGPURenderPass(cb, &color, 1, NULL);
}

static void TestVulkan(void)
{
    SDL_Log("== vulkan ==");
    SDL_GPUDevice *device = CreateDevice("vulkan");
    if (!device) {
        CHECK(false, "vulkan device: %s", SDL_GetError());
        return;
    }

    const Uint32 max_capacity = SDL_GetGPUBindlessTableMaxCapacity(device);
    SDL_Log("max bindless table capacity: %u", max_capacity);
    if (max_capacity < TABLE_CAPACITY) {
        CHECK(false, "bindless tables unavailable: %s", SDL_GetError());
        SDL_DestroyGPUDevice(device);
        return;
    }

    TestBlit(device);

    SDL_GPUSamplerCreateInfo samplerInfo;
    SDL_zero(samplerInfo);
    samplerInfo.min_filter = SDL_GPU_FILTER_NEAREST;
    samplerInfo.mag_filter = SDL_GPU_FILTER_NEAREST;
    samplerInfo.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
    samplerInfo.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    samplerInfo.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    samplerInfo.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    SDL_GPUSampler *sampler = SDL_CreateGPUSampler(device, &samplerInfo);

    CHECK(!SDL_CreateGPUBindlessTable(device, 0, sampler), "capacity 0 was accepted");
    if (max_capacity < SDL_MAX_UINT32) {
        CHECK(!SDL_CreateGPUBindlessTable(device, max_capacity + 1, sampler), "capacity above the maximum was accepted");
    }
    SDL_GPUBindlessTable *table = SDL_CreateGPUBindlessTable(device, TABLE_CAPACITY, sampler);
    if (!table) {
        CHECK(false, "table creation: %s", SDL_GetError());
        SDL_ReleaseGPUSampler(device, sampler);
        SDL_DestroyGPUDevice(device);
        return;
    }
    // The table holds its own sampler reference.
    SDL_ReleaseGPUSampler(device, sampler);

    static const Uint32 first_slots[] = { 0, 5, 63, 1000, TABLE_CAPACITY - 1 };
    static const Uint32 later_slots[] = { 2000, 7 };
    SDL_GPUTexture *textures[SDL_arraysize(first_slots) + SDL_arraysize(later_slots)];
    SDL_zeroa(textures);
    for (Uint32 i = 0; i < SDL_arraysize(first_slots); i += 1) {
        textures[i] = CreateTexture(device, SDL_GPU_TEXTURETYPE_2D, SDL_GPU_TEXTUREUSAGE_SAMPLER, SlotColor(first_slots[i]));
        CHECK(SDL_SetGPUBindlessTexture(device, table, first_slots[i], textures[i]), "register slot %u: %s", first_slots[i], SDL_GetError());
    }

    // Argument validation
    CHECK(!SDL_SetGPUBindlessTexture(device, table, 0, textures[1]), "occupied slot was rewritten");
    SDL_Log("rewrite rejected: %s", SDL_GetError());
    CHECK(SDL_SetGPUBindlessTexture(device, table, 0, textures[0]), "re-registering the same texture failed: %s", SDL_GetError());
    CHECK(!SDL_SetGPUBindlessTexture(device, table, TABLE_CAPACITY, textures[0]), "out-of-range slot was accepted");
    SDL_Log("out of range rejected: %s", SDL_GetError());
    CHECK(!SDL_SetGPUBindlessTexture(device, table, 1, NULL), "NULL texture was accepted");
    SDL_GPUTexture *target_only = CreateTarget(device, 2, 2);
    CHECK(!SDL_SetGPUBindlessTexture(device, table, 1, target_only), "texture without SAMPLER usage was accepted");
    SDL_Log("non-sampler texture rejected: %s", SDL_GetError());
    SDL_GPUTexture *array_texture = CreateTexture(device, SDL_GPU_TEXTURETYPE_2D_ARRAY, SDL_GPU_TEXTUREUSAGE_SAMPLER, SlotColor(0));
    CHECK(!SDL_SetGPUBindlessTexture(device, table, 1, array_texture), "2D array texture was accepted");
    SDL_ReleaseGPUTexture(device, target_only);
    SDL_ReleaseGPUTexture(device, array_texture);

    SDL_GPUShader *bad_vertex = CreateShader(device, SDL_GPU_SHADERSTAGE_VERTEX, testgpu_bindless_vert_spv, testgpu_bindless_vert_spv_len, 0, true);
    CHECK(!bad_vertex, "bindless vertex shader was accepted");
    SDL_Log("bindless vertex shader rejected: %s", SDL_GetError());

    SDL_GPUDevice *other = CreateDevice("vulkan");
    if (other) {
        CHECK(!SDL_SetGPUBindlessTexture(other, table, 1, textures[0]), "table used through another device");
        SDL_Log("cross-device use rejected: %s", SDL_GetError());
        SDL_ReleaseGPUBindlessTable(other, table); // must be refused; the table stays valid
        SDL_DestroyGPUDevice(other);
    } else {
        SDL_Log("skipping cross-device check: %s", SDL_GetError());
    }

    SDL_GPUShader *vertex = CreateShader(device, SDL_GPU_SHADERSTAGE_VERTEX, testgpu_bindless_vert_spv, testgpu_bindless_vert_spv_len, 0, false);
    SDL_GPUShader *fragment = CreateShader(device, SDL_GPU_SHADERSTAGE_FRAGMENT, testgpu_bindless_frag_spv, testgpu_bindless_frag_spv_len, 1, true);
    SDL_GPUShader *solid = CreateShader(device, SDL_GPU_SHADERSTAGE_FRAGMENT, testgpu_bindless_solid_frag_spv, testgpu_bindless_solid_frag_spv_len, 1, false);
    SDL_GPUGraphicsPipeline *bindless_pipeline = vertex && fragment ? CreatePipeline(device, vertex, fragment) : NULL;
    SDL_GPUGraphicsPipeline *solid_pipeline = vertex && solid ? CreatePipeline(device, vertex, solid) : NULL;
    SDL_GPUTexture *target_a = CreateTarget(device, COLUMNS, 1);
    SDL_GPUTexture *target_b = CreateTarget(device, COLUMNS, 1);
    SDL_GPUTransferBuffer *readback_a = CreateReadback(device, COLUMNS);
    SDL_GPUTransferBuffer *readback_b = CreateReadback(device, COLUMNS);
    if (!bindless_pipeline || !solid_pipeline || !target_a || !target_b || !readback_a || !readback_b) {
        CHECK(false, "pipeline or target creation: %s", SDL_GetError());
        goto cleanup;
    }

    /* Pass A: per-pixel slots, then per-draw slots around a switch to an
     * ordinary pipeline. The table is bound once, before any pipeline. */
    static const Uint32 a_columns[COLUMNS] = { 0, 5, 63, 1000, 4095, 0, 5, 63, 1000, 4095, 0, 5, 63, 1000, 4095, 0 };
    static const Uint32 a_draws[] = { 4095, 1000, 63, 5, 0, 4095, 1000 }; // columns 8-14
    SDL_GPUCommandBuffer *cb = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPURenderPass *pass = BeginPass(cb, target_a);
    SDL_BindGPUBindlessTable(pass, table);
    SDL_BindGPUGraphicsPipeline(pass, bindless_pipeline);
    DrawColumns(cb, pass, a_columns);
    DrawSlot(cb, pass, 8, a_draws[0]);
    DrawSlot(cb, pass, 9, a_draws[1]);
    SDL_BindGPUGraphicsPipeline(pass, solid_pipeline);
    SetColumn(pass, 15);
    SDL_PushGPUFragmentUniformData(cb, 0, &solid_color, sizeof(solid_color));
    SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
    SDL_BindGPUGraphicsPipeline(pass, bindless_pipeline);
    for (Uint32 i = 2; i < SDL_arraysize(a_draws); i += 1) {
        DrawSlot(cb, pass, 8 + i, a_draws[i]);
    }
    SDL_EndGPURenderPass(pass);
    Download(cb, target_a, COLUMNS, 1, readback_a);
    SDL_GPUFence *fences[2];
    fences[0] = SDL_SubmitGPUCommandBufferAndAcquireFence(cb);
    CHECK(fences[0], "pass A submit: %s", SDL_GetError());

    /* While pass A may still execute: fill empty slots and release the
     * caller's handle of a registered texture (slot 5). */
    for (Uint32 i = 0; i < SDL_arraysize(later_slots); i += 1) {
        Uint32 t = SDL_arraysize(first_slots) + i;
        textures[t] = CreateTexture(device, SDL_GPU_TEXTURETYPE_2D, SDL_GPU_TEXTUREUSAGE_SAMPLER, SlotColor(later_slots[i]));
        CHECK(SDL_SetGPUBindlessTexture(device, table, later_slots[i], textures[t]), "register pending slot %u: %s", later_slots[i], SDL_GetError());
    }
    SDL_ReleaseGPUTexture(device, textures[1]);
    textures[1] = NULL;

    // Pass B: the new slots, the released texture and every earlier slot.
    static const Uint32 b_columns[COLUMNS] = { 2000, 7, 0, 5, 63, 1000, 4095, 2000, 7, 0, 5, 63, 1000, 4095, 2000, 7 };
    cb = SDL_AcquireGPUCommandBuffer(device);
    pass = BeginPass(cb, target_b);
    SDL_BindGPUGraphicsPipeline(pass, bindless_pipeline);
    SDL_BindGPUBindlessTable(pass, table);
    DrawColumns(cb, pass, b_columns);
    SDL_EndGPURenderPass(pass);
    Download(cb, target_b, COLUMNS, 1, readback_b);
    fences[1] = SDL_SubmitGPUCommandBufferAndAcquireFence(cb);
    CHECK(fences[1], "pass B submit: %s", SDL_GetError());

    if (fences[0] && fences[1]) {
        SDL_WaitForGPUFences(device, true, fences, 2);
        SDL_Color expected[COLUMNS];
        for (Uint32 i = 0; i < COLUMNS; i += 1) {
            expected[i] = SlotColor(a_columns[i]);
        }
        for (Uint32 i = 0; i < SDL_arraysize(a_draws); i += 1) {
            expected[8 + i] = SlotColor(a_draws[i]);
        }
        expected[15].r = 12;
        expected[15].g = 34;
        expected[15].b = 56;
        expected[15].a = 255;
        ExpectPixels(device, readback_a, expected, COLUMNS, "pass A (per-pixel, per-draw, pipeline switch)");
        for (Uint32 i = 0; i < COLUMNS; i += 1) {
            expected[i] = SlotColor(b_columns[i]);
        }
        ExpectPixels(device, readback_b, expected, COLUMNS, "pass B (slots written while pending, released texture)");
    }
    for (int i = 0; i < 2; i += 1) {
        if (fences[i]) {
            SDL_ReleaseGPUFence(device, fences[i]);
        }
    }

    /* Release the table and all textures while a submitted buffer still uses
     * them. Destruction must wait for that buffer (the validation layer
     * reports a destroyed pool or image in use otherwise). */
    cb = SDL_AcquireGPUCommandBuffer(device);
    pass = BeginPass(cb, target_b);
    SDL_BindGPUBindlessTable(pass, table);
    SDL_BindGPUGraphicsPipeline(pass, bindless_pipeline);
    DrawColumns(cb, pass, b_columns);
    SDL_EndGPURenderPass(pass);
    CHECK(SDL_SubmitGPUCommandBuffer(cb), "pass C submit: %s", SDL_GetError());

cleanup:
    SDL_ReleaseGPUBindlessTable(device, table);
    for (Uint32 i = 0; i < SDL_arraysize(textures); i += 1) {
        if (textures[i]) {
            SDL_ReleaseGPUTexture(device, textures[i]);
        }
    }
    CHECK(SDL_WaitForGPUIdle(device), "idle wait: %s", SDL_GetError());

    SDL_ReleaseGPUTransferBuffer(device, readback_a);
    SDL_ReleaseGPUTransferBuffer(device, readback_b);
    SDL_ReleaseGPUTexture(device, target_a);
    SDL_ReleaseGPUTexture(device, target_b);
    SDL_ReleaseGPUGraphicsPipeline(device, bindless_pipeline);
    SDL_ReleaseGPUGraphicsPipeline(device, solid_pipeline);
    SDL_ReleaseGPUShader(device, vertex);
    SDL_ReleaseGPUShader(device, fragment);
    SDL_ReleaseGPUShader(device, solid);
    SDL_DestroyGPUDevice(device);
}

static void TestDirect3D12(void)
{
    SDL_Log("== direct3d12 ==");
    SDL_GPUDevice *device = CreateDevice("direct3d12");
    if (!device) {
        CHECK(false, "direct3d12 device: %s", SDL_GetError());
        return;
    }

    SDL_ClearError();
    CHECK(SDL_GetGPUBindlessTableMaxCapacity(device) == 0, "direct3d12 reports bindless support");
    CHECK(*SDL_GetError() != '\0', "direct3d12 unsupported capacity set no error");
    SDL_Log("unsupported: %s", SDL_GetError());

    SDL_GPUSamplerCreateInfo samplerInfo;
    SDL_zero(samplerInfo);
    SDL_GPUSampler *sampler = SDL_CreateGPUSampler(device, &samplerInfo);
    CHECK(!SDL_CreateGPUBindlessTable(device, 16, sampler), "direct3d12 created a bindless table");
    SDL_ReleaseGPUSampler(device, sampler);

    // The property is rejected before the backend parses the bytecode.
    static const Uint8 dummy[4] = { 0 };
    SDL_GPUShaderCreateInfo info;
    SDL_zero(info);
    info.code = dummy;
    info.code_size = sizeof(dummy);
    info.entrypoint = "main";
    info.format = SDL_GPU_SHADERFORMAT_DXIL;
    info.stage = SDL_GPU_SHADERSTAGE_FRAGMENT;
    info.props = SDL_CreateProperties();
    SDL_SetBooleanProperty(info.props, SDL_PROP_GPU_SHADER_CREATE_BINDLESS_TEXTURE_TABLE_BOOLEAN, true);
    CHECK(!SDL_CreateGPUShader(device, &info), "direct3d12 accepted a bindless shader");
    SDL_Log("bindless shader rejected: %s", SDL_GetError());
    SDL_DestroyProperties(info.props);

    TestBlit(device);
    SDL_DestroyGPUDevice(device);
}

int main(int argc, char *argv[])
{
    bool vulkan = argc <= 1, direct3d12 = argc <= 1;
    for (int i = 1; i < argc; i += 1) {
        if (SDL_strcasecmp(argv[i], "vulkan") == 0) {
            vulkan = true;
        } else if (SDL_strcasecmp(argv[i], "direct3d12") == 0) {
            direct3d12 = true;
        } else {
            SDL_Log("Usage: %s [vulkan] [direct3d12]", argv[0]);
            return 2;
        }
    }

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        SDL_Log("SDL_Init failed: %s", SDL_GetError());
        return 1;
    }
    if (vulkan) {
        TestVulkan();
    }
    if (direct3d12) {
        TestDirect3D12();
    }
    SDL_Quit();

    SDL_Log("%s: %d failure(s)", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
