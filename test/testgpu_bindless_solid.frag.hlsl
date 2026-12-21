// Ordinary (non-bindless) pipeline for testgpu_bindless.c: its layout has no
// set 4, so switching to it and back exercises bindless rebinding.

cbuffer Params : register(b0, space3) {
    float4 color;
};

float4 main() : SV_Target0
{
    return color;
}
