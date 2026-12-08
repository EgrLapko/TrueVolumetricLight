// W3 Volumetric Light - shared by the effects. Everything here is driven by W3VolumetricLight.addon64, which binds the
// textures and sets the uniforms every frame; without it W3VL_Params.x stays 0 and the effects do nothing.
//
// Conventions found in the game's constants:
//   depth: reverse Z (1 near, 0 sky), clip = (uv.x * 2 - 1, 1 - uv.y * 2, depth, 1)
//   W3VL_InvViewProj: rows of the inverse of the main view's camera-relative world to clip; p - camera = (rows . clip) / w
//   W3VL_Cascades[c * 4 + r]: row r of cascade c's world to clip (orthographic; clip xy -1..1, z 0..1, standard depth,
//                             1 = far, cleared to 1); row 3 .w = 0 marks a cascade not seen yet
//   W3VL_SunDir.xyz: direction TO the sun, world, Z up; W3VL_SunColor.rgb: the sun's light in the game's HDR units

// No initializers on these: in ReShade's performance mode a uniform with an initializer is compiled in as a constant,
// and the add-on could no longer set it
uniform float4 W3VL_Params < hidden = true; >; // x valid, y debug mode, z depth bias, w tint
uniform float4 W3VL_InvViewProj[4] < hidden = true; >;
uniform float4 W3VL_CameraPos < hidden = true; >;
uniform float4 W3VL_Cascades[16] < hidden = true; >;
uniform float4 W3VL_SunDir < hidden = true; >;
uniform float4 W3VL_SunColor < hidden = true; >;
uniform float4 W3VL_Fog < hidden = true; >;   // x scattering per metre at the camera's height, y height falloff (m), z anisotropy g, w intensity
uniform float4 W3VL_March < hidden = true; >; // x max distance (m), y steps, z dim the scene behind the medium, w show the light alone
uniform uint W3VL_FrameCount < source = "framecount"; >;

texture W3VL_DepthTex : W3VL_DEPTH;
sampler sDepth { Texture = W3VL_DepthTex; MinFilter = POINT; MagFilter = POINT; MipFilter = POINT; };

texture W3VL_CSM0Tex : W3VL_CSM0;
texture W3VL_CSM1Tex : W3VL_CSM1;
texture W3VL_CSM2Tex : W3VL_CSM2;
texture W3VL_CSM3Tex : W3VL_CSM3;
sampler sCSM0 { Texture = W3VL_CSM0Tex; MinFilter = POINT; MagFilter = POINT; MipFilter = POINT; AddressU = CLAMP; AddressV = CLAMP; };
sampler sCSM1 { Texture = W3VL_CSM1Tex; MinFilter = POINT; MagFilter = POINT; MipFilter = POINT; AddressU = CLAMP; AddressV = CLAMP; };
sampler sCSM2 { Texture = W3VL_CSM2Tex; MinFilter = POINT; MagFilter = POINT; MipFilter = POINT; AddressU = CLAMP; AddressV = CLAMP; };
sampler sCSM3 { Texture = W3VL_CSM3Tex; MinFilter = POINT; MagFilter = POINT; MipFilter = POINT; AddressU = CLAMP; AddressV = CLAMP; };

static const float PI = 3.14159265;
static const float SKY_DISTANCE = 10000.0;

void FullscreenVS(in uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD)
{
	uv = float2((id == 2) ? 2.0 : 0.0, (id == 1) ? 2.0 : 0.0);
	pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}

// Camera-relative position of a pixel at a given depth
float3 RelativePosition(float2 uv, float depth)
{
	const float4 clip = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
	const float4 rel = float4(dot(W3VL_InvViewProj[0], clip), dot(W3VL_InvViewProj[1], clip), dot(W3VL_InvViewProj[2], clip), dot(W3VL_InvViewProj[3], clip));
	return rel.xyz / rel.w;
}

// World position of a pixel, from the scene depth (false for the sky)
bool WorldPosition(float2 uv, out float3 world)
{
	world = 0;
	const float depth = tex2Dlod(sDepth, float4(uv, 0, 0)).x;
	if (depth <= 0.0)
		return false;
	world = W3VL_CameraPos.xyz + RelativePosition(uv, depth);
	return true;
}

// Distance from the camera to what a pixel shows (SKY_DISTANCE for the sky)
float ViewDistance(float2 uv)
{
	const float depth = tex2Dlod(sDepth, float4(uv, 0, 0)).x;
	return depth <= 0.0 ? SKY_DISTANCE : length(RelativePosition(uv, depth));
}

// Position in cascade c: xy the shadow map uv, z the depth
float3 CascadePosition(int c, float3 world)
{
	const float4 p = float4(world, 1.0);
	const float3 clip = float3(dot(W3VL_Cascades[c * 4 + 0], p), dot(W3VL_Cascades[c * 4 + 1], p), dot(W3VL_Cascades[c * 4 + 2], p));
	return float3(clip.xy * float2(0.5, -0.5) + 0.5, clip.z);
}

bool InCascade(int c, float3 sp)
{
	return W3VL_Cascades[c * 4 + 3].w > 0.5 && all(sp.xy > 0.002) && all(sp.xy < 0.998) && sp.z > 0.0 && sp.z < 1.0;
}

// 1 where the sun reaches the position sp of cascade c, 0 in shadow
float ShadowTest(int c, float3 sp)
{
	float stored;
	if (c == 0)      stored = tex2Dlod(sCSM0, float4(sp.xy, 0, 0)).x;
	else if (c == 1) stored = tex2Dlod(sCSM1, float4(sp.xy, 0, 0)).x;
	else if (c == 2) stored = tex2Dlod(sCSM2, float4(sp.xy, 0, 0)).x;
	else             stored = tex2Dlod(sCSM3, float4(sp.xy, 0, 0)).x;
	return (sp.z - W3VL_Params.z <= stored) ? 1.0 : 0.0;
}

// Sun visibility of a world position: 1 lit, 0 shadow, -1 outside every cascade; cascade gets the one used
float SunVisibility(float3 world, out int cascade)
{
	// The most detailed cascade that holds the position
	const float3 sp0 = CascadePosition(0, world), sp1 = CascadePosition(1, world), sp2 = CascadePosition(2, world), sp3 = CascadePosition(3, world);
	float3 sp = sp3;
	cascade = InCascade(3, sp3) ? 3 : -1;
	if (InCascade(2, sp2)) { cascade = 2; sp = sp2; }
	if (InCascade(1, sp1)) { cascade = 1; sp = sp1; }
	if (InCascade(0, sp0)) { cascade = 0; sp = sp0; }
	if (cascade < 0)
		return -1.0;
	return ShadowTest(cascade, sp);
}
