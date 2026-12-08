// W3 Volumetric Light - shadow debug view, drawn over the finished frame.
//
// Every pixel's world position is rebuilt from the scene depth, looked up in the sun's cascaded shadow map, and tinted
// green where the sun reaches it and red where it is in shadow. If the tint follows the game's own shadows, the
// matrices and the depth are read right. Other modes show the cascades, the depth and a 1 m world grid.

#include "W3VolumetricLight.fxh"

texture W3VL_BackBufferTex : COLOR;
sampler sBackBuffer { Texture = W3VL_BackBufferTex; };

float4 ShadowDebugPS(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
	const float3 color = tex2D(sBackBuffer, uv).rgb;
	if (W3VL_Params.x < 0.5)
		return float4(color, 1.0);

	// Debug mode 3: the depth itself (reverse Z: 0.2 / distance), magenta where there is none
	if (W3VL_Params.y > 2.5 && W3VL_Params.y < 3.5)
	{
		const float depth = tex2Dlod(sDepth, float4(uv, 0, 0)).x;
		return depth <= 0.0 ? float4(1.0, 0.0, 1.0, 1.0) : float4(sqrt(saturate(depth * 25.0)).xxx, 1.0);
	}

	float3 world;
	if (!WorldPosition(uv, world))
		return float4(color, 1.0);

	// Debug mode 4: a 1 m grid on the rebuilt world position (lines should stay put on the ground while the camera moves)
	if (W3VL_Params.y > 3.5)
	{
		const float3 f = abs(frac(world) - 0.5);
		const float line = step(0.46, max(f.x, f.y));
		return float4(lerp(color, float3(1.0, 1.0, 0.0), line * 0.8), 1.0);
	}

	int cascade;
	const float vis = SunVisibility(world, cascade);
	float3 tint;
	if (vis < 0.0)
		tint = float3(0.5, 0.5, 0.5); // outside the shadow map: grey
	else if (W3VL_Params.y < 0.5)
		tint = vis > 0.5 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
	else if (W3VL_Params.y < 1.5)
		tint = cascade == 0 ? float3(0.1, 0.3, 1.0) : cascade == 1 ? float3(0.1, 1.0, 0.2) : cascade == 2 ? float3(1.0, 0.9, 0.1) : float3(1.0, 0.1, 1.0);
	else
		return float4(color * (vis < 0.0 ? 1.0 : lerp(0.15, 1.0, vis)), 1.0); // our shadow drawn as darkening

	const float luma = max(dot(color, float3(0.333, 0.333, 0.333)), 0.15);
	return float4(lerp(color, tint * luma * 2.0, W3VL_Params.w), 1.0);
}

technique W3VL_ShadowDebug < ui_label = "W3 Volumetric Light: shadow debug"; ui_tooltip = "Turned on and off by the W3 Volumetric Light add-on."; >
{
	pass
	{
		VertexShader = FullscreenVS;
		PixelShader = ShadowDebugPS;
	}
}
