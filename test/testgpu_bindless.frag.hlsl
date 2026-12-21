// Bindless table test shader (testgpu_bindless.c).
// Fragment uniforms live in space3 (Vulkan set 3); the table in space4 (set 4).

cbuffer Params : register(b0, space3) {
    uint4 slots[4]; // slot per framebuffer column, used when mode == 0
    uint mode;      // 0: per-pixel slot lookup, 1: one slot for the whole draw
    uint draw_slot;
};

SamplerState BindlessSampler : register(s0, space4);
Texture2D BindlessTextures[] : register(t1, space4);

float4 main(float4 position : SV_Position) : SV_Target0
{
    uint column = (uint)position.x;
    uint slot = mode == 0 ? slots[column >> 2][column & 3] : draw_slot;
    return BindlessTextures[NonUniformResourceIndex(slot)].Sample(BindlessSampler, float2(0.5, 0.5));
}
