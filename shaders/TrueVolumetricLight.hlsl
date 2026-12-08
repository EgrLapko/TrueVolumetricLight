// True Volumetric Light - the volumetric sunlight as compute shaders of the add-on, run inside the game's frame: after DLSS
// has produced the full resolution HDR image and before the game's bloom and tone mapping read it. The add-on compiles
// this file itself (cs_5_1) and compiles it again when it changes, so it can be edited while the game runs.
//
// Single scattering of sunlight in a medium that thins out with height. Along each view ray, from the camera to what the
// pixel shows (at most March.x metres), every step asks the sun's shadow map whether the sun reaches that point of air;
// the lit points scatter sunlight towards the camera by the Henyey-Greenstein phase function, dimmed by the medium
// between them and the camera:
//   L = sun * phase(cos angle to the sun) * sum over steps of  T(camera..step) * visibility * (1 - exp(-sigma * ds))
// (the scattering and the extinction coefficient are taken as equal: no absorption).
//
// The medium is the game's own fog (its density and height falloff, times the add-on's sliders), and the light is in
// the colour the game gives its haze in that direction (HazeColor: toward the sun, across, away from it). The game's
// haze is lit everywhere alike: no shadows in it. So the light is applied in two parts:
//   - the shadows in the game's haze: the game's haze is taken as the same medium lit everywhere (L_lit, the same sum
//     with visibility 1), and the part of it that is in shadow (L_lit - L) is taken out, times Haze.x (the share of the
//     haze the sun lights, less under clouds). Shafts then show as darker wedges in the haze, as in real air, without
//     the picture getting brighter;
//   - extra sunlit haze on top (L times Fog.w), for brighter shafts.
//
// Conventions found in the game's constants:
//   depth: reverse Z (1 near, 0 sky), clip = (uv.x * 2 - 1, 1 - uv.y * 2, depth, 1)
//   InvViewProj: rows of the inverse of the main view's camera-relative world to clip; p - camera = (rows . clip) / w
//   Cascades[c * 4 + r]: row r of cascade c's world to clip (orthographic; clip xy -1..1, z 0..1, standard depth, 1 far);
//                        row 3 .w = 0 marks a cascade not seen yet
//   SunDir.xyz: direction TO the sun, world, Z up; SunColor.rgb: the sun's light in the game's HDR units

cbuffer Constants : register(b0)
{
	float4 Params;         // x valid, y 1: the lights' list was just made, z shadow bias, w 1: the scatter pass sums the haze (u2)
	float4 InvViewProj[4];
	float4 CameraPos;
	float4 Cascades[16];
	float4 SunDir;
	float4 SunColor;
	float4 Fog;            // x scattering per metre at the camera's height, y height falloff (m), z wisps, w extra sunlit haze
	float4 March;          // x max distance (m), y steps, z dim the scene behind the medium, w show the light alone
	float4 Haze;           // x how much the shadowed air takes out of the game's own haze, y most of a pixel that can take out,
	                       // z the extra sunlit haze's glow toward the sun (see SunGlow), w soft shaft edges (see RayVisibility)
	float4 HazeColor[3];   // the game's haze colour toward the sun, across and away from it
	float4 PrevViewProj[4]; // last frame's camera-relative world to clip (rows), relative to PrevCameraPos
	float4 PrevCameraPos;
	float4 DepthRect;      // the part of the depth texture the scene fills (x, y, width, height): dynamic resolution
	float4 OutputRect;     // the part of the game's image it fills
	uint4 Frame;           // x frame number, y 1 when last frame's light (HistoryTex) can be blended in
	uint4 OutputSize;      // xy the HDR image, zw the half resolution light
	uint4 InputSize;       // xy the depth (render resolution), zw the shadow map
	float4 Lights;         // x 1: the game's lights glow (picked into u2), y strength, z turbulence, w seconds
	float4 PointShadow;    // x 1: the point lights' shadow atlas is bound (t5), y its width, z 1: their cubes are (t6), w the cubes' width
	float4 Terrain;        // x 1: the terrain's shadows are bound (t7, with its b13 at b2), y their width
	float4 Dust;           // x how bright the dust in the sunlit air near the camera (0: none), y 1 by moonlight, z how far (m), w its wind (m/s)
	float4 Wind;           // xy how far the wisps have drifted with the wind (world, m), zw the dust
	float4 Veil;           // x how much of the scene's light the haze spreads around (see CSVeilApply; 0: none),
	                       // y how much the sunlit haze takes the sun's colour (SunlitHazeColor), z how many of the game's
	                       // lights glow at most (32 or 128), w how far a light's glow fades in or out this frame (0..1)
	float4 Rays;           // x 1: the fires' shadows this frame come from rays cast into the game's path-tracing scene
	                       // (t8, CSRayShadows), not from its shadow atlas
};

// The game's b13 (its lighting constants: the lights from row 98), rows 34 to 46 of which say where the levels of its
// terrain's shadows lie (scatter pass): 34 the number of levels (x, uint) and how sharply the shadow begins (z, w);
// 35 the farthest distance (x), a fade (y, z) and the heights' range (w); 36 the lowest height (x); 37.. each level's
// corner (xy); 42.. each level's axes (xy, zw), the level's uv from the point's offset from that corner
cbuffer GameTerrainRows : register(b2)
{
	float4 TR[64];
};

// The game's global constants (b12), read by CSCopyGlobals; for CSPickLights, the game's lights (b13 of its lighting
// pass)
cbuffer GameGlobals : register(b1)
{
	float4 G[3520];
};
RWByteAddressBuffer GlobalsOut : register(u2);   // our copy, read back a few frames later; in the scatter pass the frame's haze (bytes 0 sunlit, 4 all, x SUM_SCALE)

Texture2D<float> DepthTex : register(t0);        // the scene depth, render resolution
Texture2DArray<float> ShadowTex : register(t1);  // the sun's four cascades
Texture2D<float4> ScatterTex : register(t2);     // the half resolution light: last frame's (scatter pass), this frame's (composite pass)
Texture2D<float2> AccumTex : register(t3);       // last frame's light at full resolution (composite pass)
Texture2D<float3> GlowTex : register(t4);        // last frame's glow of the fires at full resolution (composite pass)
Texture2D<float> PointShadowTex : register(t5);  // the game's shadow atlas of its point lights (when PointShadow.x)
Texture2DArray<float> PointCubeTex : register(t6); // their cube shadow maps, six faces a cube (when PointShadow.z)
Texture2DArray<float> TerrainShadowTex : register(t7); // the game's shadows of its terrain (when Terrain.x, scatter pass)
Texture2D<uint4> RayShadowTex : register(t8);    // the fires' shadows by rays, at the light's resolution (when Rays.x, composite pass)
RWTexture2D<float4> Output : register(u0);       // the half resolution light (scatter pass), the game's HDR image (composite pass)
RWTexture2D<float2> AccumOut : register(u1);     // this frame's light at full resolution (composite pass)
RWTexture2D<float3> GlowOut : register(u3);      // this frame's glow of the fires at full resolution (composite pass)

static const float SKY_DISTANCE = 10000.0;

float SceneDepth(float2 uv)
{
	const int2 p = clamp(int2(DepthRect.xy + uv * DepthRect.zw), int2(0, 0), int2(InputSize.xy) - 1);
	return DepthTex.Load(int3(p, 0));
}

// Camera-relative position of a pixel at a given depth
float3 RelativePosition(float2 uv, float depth)
{
	const float4 clip = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
	const float4 rel = float4(dot(InvViewProj[0], clip), dot(InvViewProj[1], clip), dot(InvViewProj[2], clip), dot(InvViewProj[3], clip));
	return rel.xyz / rel.w;
}

// Distance from the camera to what a pixel shows (SKY_DISTANCE for the sky)
float ViewDistance(float2 uv)
{
	const float depth = SceneDepth(uv);
	return depth <= 0.0 ? SKY_DISTANCE : length(RelativePosition(uv, depth));
}

// Position in cascade c: xy the shadow map uv, z the depth
float3 CascadePosition(int c, float3 world)
{
	const float4 p = float4(world, 1.0);
	const float3 clip = float3(dot(Cascades[c * 4 + 0], p), dot(Cascades[c * 4 + 1], p), dot(Cascades[c * 4 + 2], p));
	return float3(clip.xy * float2(0.5, -0.5) + 0.5, clip.z);
}

bool InCascade(int c, float3 sp)
{
	return Cascades[c * 4 + 3].w > 0.5 && all(sp.xy > 0.002) && all(sp.xy < 0.998) && sp.z > 0.0 && sp.z < 1.0;
}

// How much the sun reaches position sp of cascade c (1 lit, 0 shadow). The four texels around it are tested and
// blended: one alone made the far cascades shimmer as the steps moved.
// blocker: metres from sp to what shadows it toward the sun (the texels that do, averaged), unchanged if none does
float ShadowTest(int c, float3 sp, inout float blocker)
{
	const float2 texel = sp.xy * InputSize.zw - 0.5;
	const int2 base = int2(floor(texel));
	const float2 f = texel - base;
	const int2 last = int2(InputSize.zw) - 1;
	// The bias is in depth units, tens of metres in the near cascades and hundreds in the far ones, where it was more
	// than a wall is thick and the sun shone through walls: held within MAX_BIAS_METRES (row 2 gives depth per metre)
	static const float MAX_BIAS_METRES = 0.1;
	const float z = sp.z - min(Params.z, MAX_BIAS_METRES * length(Cascades[c * 4 + 2].xyz));
	const float4 d = float4(ShadowTex.Load(int4(clamp(base, 0, last), c, 0)), ShadowTex.Load(int4(clamp(base + int2(1, 0), 0, last), c, 0)),
		ShadowTex.Load(int4(clamp(base + int2(0, 1), 0, last), c, 0)), ShadowTex.Load(int4(clamp(base + int2(1, 1), 0, last), c, 0)));
	const float4 lit = z <= d ? 1.0 : 0.0;
	const float lit00 = lit.x, lit10 = lit.y, lit01 = lit.z, lit11 = lit.w;
	const float shadowing = 4.0 - dot(lit, 1.0);
	if (shadowing > 0.0)
		blocker = dot((sp.z - d) * (1.0 - lit), 1.0) / (shadowing * max(length(Cascades[c * 4 + 2].xyz), 1e-6));
	// Past the near cascade a texel is as thick as a wall, and blended a thin wall let half the light through: there
	// the air is lit only where all four texels are
	if (c > 0)
		return min(min(lit00, lit10), min(lit01, lit11));
	return lerp(lerp(lit00, lit10, f.x), lerp(lit01, lit11, f.x), f.y);
}

float ShadowTest(int c, float3 sp)
{
	float blocker = 0.0;
	return ShadowTest(c, sp, blocker);
}

// Where a point (relative to last frame's camera) was on last frame's screen; false if behind that camera
bool PrevScreen(float3 rel, out float2 prev_uv)
{
	const float4 p = float4(rel, 1.0);
	const float4 clip = float4(dot(PrevViewProj[0], p), dot(PrevViewProj[1], p), dot(PrevViewProj[2], p), dot(PrevViewProj[3], p));
	prev_uv = float2(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
	return clip.w > 1e-4;
}

// Whether v is all numbers (no NaN or infinity), by the exponent bits: the compiler may leave isnan() out
bool AllFinite(float4 v)
{
	return all((asuint(v) & 0x7F800000u) != 0x7F800000u);
}

// Interleaved gradient noise (Jimenez 2014): a per-pixel start offset, so few steps give noise instead of banding
float GradientNoise(float2 pixel)
{
	return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

// A texel of the half resolution light covers several of the image's pixels, and at the edge of something in front of
// the haze (a post, a branch against far hills) some of them show it and some what is behind it, with very different
// haze in front. One distance a texel was not enough: each pixel took the neighbours of about its own distance, the
// depth (jittered by DLSS every frame) chose them, and the edges shimmered, the more the denser the haze. So since
// 0.3.2: a texel's ray goes to the farthest of what its pixels show (far) and keeps what it had gathered by the
// nearest (near): both sides of an edge read their haze from the same texels, each at its own distance.
// x sunlit haze, y all the haze (as if all sunlit), both 0..1
struct Layers
{
	float2 far_haze, near_haze;
	float far_d, near_d;
};

// In the half resolution light (32 bit floats): r and a the far haze, g the near haze as two halves, b the far and near
// distances as two halves. Bit 30 of g is set so that small hazes do not make a denormal the GPU would flush to 0
// (the halves are 0..1: their bit 14 is 0); the distances are at least 0.01 m, which keeps b normal.
float4 PackLayers(Layers l)
{
	const uint near_bits = (f32tof16(saturate(l.near_haze.x)) << 16) | f32tof16(saturate(l.near_haze.y)) | 0x40000000u;
	const uint d_bits = (f32tof16(clamp(l.far_d, 0.01, 60000.0)) << 16) | f32tof16(clamp(l.near_d, 0.01, 60000.0));
	return float4(l.far_haze.x, asfloat(near_bits), asfloat(d_bits), l.far_haze.y);
}

Layers UnpackLayers(float4 s)
{
	Layers l;
	const uint near_bits = asuint(s.g) & ~0x40000000u, d_bits = asuint(s.b);
	l.far_haze = s.ra;
	l.near_haze = float2(f16tof32(near_bits >> 16), f16tof32(near_bits & 0xFFFFu));
	l.far_d = f16tof32(d_bits >> 16);
	l.near_d = min(f16tof32(d_bits & 0xFFFFu), l.far_d);
	return l;
}

// The haze along a texel's ray to distance d (x sunlit, y all), and how far d lies outside what the texel saw (gap,
// metres: 0 between its near and far). Between near and far it is blended by the distance within what was marched
// (March.x: a hillside at 900 m behind a post takes the far haze, not a blend toward the post's); nearer than near, the
// near haze in proportion
float2 HazeAt(Layers l, float d, out float gap)
{
	gap = max(max(l.near_d - d, d - l.far_d), 0.0);
	const float n = min(l.near_d, March.x), f = min(l.far_d, March.x);
	const float2 between = lerp(l.near_haze, l.far_haze, saturate((min(d, March.x) - n) / max(f - n, 1e-3)));
	return d <= l.near_d ? l.near_haze * saturate(d / max(l.near_d, 1e-3)) : between;
}

// The game's haze colour seen in direction dir: blended from its colours toward the sun, across and away from it
float3 HazeColorToward(float3 dir)
{
	const float c = dot(dir, normalize(SunDir.xyz));
	return c >= 0.0 ? lerp(HazeColor[1].rgb, HazeColor[0].rgb, c) : lerp(HazeColor[1].rgb, HazeColor[2].rgb, -c);
}

// The colour of the sunlit haze: air in a shaft is lit by the sun and takes its colour (warm with the sun low), while
// the game's haze colour is mostly the sky's light (grey-blue under clouds), which made the shafts look cold. So the
// haze's colour toward the sun's (SunColor: the light the shadows are of, the moon's by night), as bright as it was, by
// Veil.y (0: the game's haze colour, as before 0.2.6). Only for the light added; the shadows still take out the game's
// own haze, which is the colour it is.
float3 SunlitHazeColor(float3 haze)
{
	static const float3 LUMA = float3(0.3, 0.59, 0.11);
	const float3 sun = max(SunColor.rgb, 0.0);
	const float sun_luma = dot(sun, LUMA);
	return sun_luma > 1e-4 ? lerp(haze, sun * (dot(haze, LUMA) / sun_luma), Veil.y) : haze;
}

// Sun visibility at fraction t of a ray. The cascades are orthographic, so a point's position in each moves linearly
// along the ray: start a and end b are worked out per ray, blended per step. Air outside every cascade is sunlit.
//
// Soft edges (Haze.w): the sun is a disc, not a point, so a shadow's edge in the air blurs the more the farther it is
// from what casts it (from a roof's edge, a hand's width across a street; from a far tower, metres). Each step tests
// the shadow at a point of a disc around it (disc: a point in the unit disc, other at every step and frame), as wide
// as blocker (metres to what shadowed the steps before, carried along the ray) times the sun's size times SOFT_MOST
// at Haze.w 1, and at least a texel: along the ray and over frames the tests add up to the blur, for no more reads.
// Held within SOFT_MAX_METRES, so light does not come in from beyond a wall.
static const float SUN_TAN = 0.00465;       // the sun's radius seen from the earth (0.27 degrees)
static const float SOFT_MOST = 20.0;        // at Haze.w 1, as if the sun were that much wider
static const float SOFT_MAX_METRES = 3.0;
float RayVisibility(float t, float3 a[4], float3 b[4], float2 disc, inout float blocker)
{
	float visibility = 1.0;
	bool found = false;
	[unroll] for (int c = 0; c < 4; ++c)
	{
		float3 sp = lerp(a[c], b[c], t);
		if (!found && InCascade(c, sp))
		{
			[branch] if (Haze.w > 0.0)
			{
				// (uv per metre across the cascade, from its rows: clip is uv * 2)
				const float2 uv_per_metre = 0.5 * float2(length(Cascades[c * 4 + 0].xyz), length(Cascades[c * 4 + 1].xyz));
				const float texel_metres = 1.0 / max(uv_per_metre.x * InputSize.z, 1e-6);
				const float radius = min(Haze.w * max(blocker * SUN_TAN * SOFT_MOST, texel_metres), SOFT_MAX_METRES);
				sp.xy += disc * radius * uv_per_metre;
			}
			visibility = ShadowTest(c, sp, blocker);
			found = true;
		}
	}
	return visibility;
}

// How much of the sun the terrain leaves at p, as the game's shadow pass works it out (mountains are not in the
// cascades: shafts shone through them). Its terrain shadows hold, over levels around the camera, the height under which
// the light is hidden; the first level p is in is read. Only while they are for our light: at night it is the moon, and
// the sun's terrain shadows covered everything (a town was taken as indoors). They lag behind the sun while time runs
// fast (meditation): anything within 60 degrees of our light counts (held to a few degrees, light shone out of rock in
// caves); the moon, opposite the sun, does not.
bool TerrainShadowsForOurLight()
{
	const float2 sun = SunDir.xy, axis = TR[42].xy;
	return dot(sun, sun) < 0.0025 || dot(normalize(axis), normalize(sun)) < -0.5;
}

float TerrainVisibility(float3 p)
{
	const float dist = length(p.xy - CameraPos.xy);
	const uint levels = Terrain.x > 0.5 && dist < TR[35].x && TerrainShadowsForOurLight() ? min(asuint(TR[34].x), 8u) : 0;
	const int last = int(Terrain.y) - 1;
	float visibility = 1.0;
	[loop] for (uint i = 0; i < levels; ++i)
	{
		const float2 d = p.xy - TR[37 + i].xy;
		const float2 uv = float2(dot(d, TR[42 + i].xy), dot(d, TR[42 + i].zw));
		if (all(uv > 0.0) && all(uv < 1.0))
		{
			const float stored = TerrainShadowTex.Load(int4(clamp(int2(uv * Terrain.y), 0, last), i, 0));
			const float height = TR[36].x - 0.1 + stored * TR[35].w;
			const float sharpness = TR[34].z / max(1.0, TR[34].w * dist);
			const float hidden = saturate((height - p.z) * sharpness);
			const float fade = saturate((TR[35].y + dist) * TR[35].z);
			visibility = 1.0 - hidden * (1.0 - fade);
			break;
		}
	}
	return visibility;
}

// The frame's haze summed by the scatter pass, sunlit and all, for the add-on: where hardly any is sunlit (rooms,
// caves) it takes out less of the game's haze. At most 1 a pixel, so 256ths fit 32 bits up to half of 8K.
static const float SUM_SCALE = 256.0;
groupshared uint g_sunlit, g_all, g_open;

// And how open the place around the camera is, whichever way it looks: OPEN_POINTS points around and above it at two
// distances, each sunlit by the cascades or not (outside them: sunlit), counted by the pass's first group
static const uint OPEN_POINTS = 64;
static const float OPEN_NEAR = 2.5, OPEN_FAR = 5.0;

float SunlitPoint(float3 world)
{
	float visibility = 1.0;
	bool found = false;
	[unroll] for (int c = 0; c < 4; ++c)
	{
		const float3 sp = CascadePosition(c, world);
		if (!found && InCascade(c, sp))
		{
			visibility = ShadowTest(c, sp);
			found = true;
		}
	}
	return visibility;
}

Layers Scatter(uint2 id, out float sunlit_cascades, out Layers history, out float2 keep);

// This frame's sunlit haze of the group's 8 x 8 texels, far and near (below 0: outside the image). Last frame's is kept
// within what the texels around hold now: kept as it was, the shadow of something that moves (a character in a shaft of
// light, a swaying tree) stayed in the haze for half a second and trailed behind it.
groupshared float2 g_haze_now[64];
static const int CLAMP_REACH = 2; // texels each way (fewer at the group's edge)

// Pass 1, half resolution: the haze along each texel's ray, far and near (see Layers, PackLayers)
[numthreads(8, 8, 1)]
void CSScatter(uint3 id : SV_DispatchThreadID, uint index : SV_GroupIndex, uint3 group : SV_GroupID)
{
	Layers current = (Layers)0, history = (Layers)0;
	float2 keep = 0.0; // far, near
	const bool inside = all(id.xy < OutputSize.zw);
	if (index == 0)
	{
		g_sunlit = 0;
		g_all = 0;
		g_open = 0;
	}
	GroupMemoryBarrierWithGroupSync();
	if (all(group.xy == 0) && index < OPEN_POINTS && Params.w > 0.5)
	{
		// Directions spread evenly over the upper part of the sphere (not below: the ground is not in the cascades)
		const uint k = index % (OPEN_POINTS / 2);
		const float z = 0.15 + 0.85 * (k + 0.5) / (OPEN_POINTS / 2);
		const float phi = k * 2.39996323;
		const float3 dir = float3(sqrt(1.0 - z * z) * float2(cos(phi), sin(phi)), z);
		const float3 world = CameraPos.xyz + dir * (index < OPEN_POINTS / 2 ? OPEN_NEAR : OPEN_FAR);
		uint unused;
		if (SunlitPoint(world) > 0.5)
			InterlockedAdd(g_open, 1u, unused);
	}
	if (inside)
	{
		float sunlit_cascades;
		current = Scatter(id.xy, sunlit_cascades, history, keep);
		uint unused;
		InterlockedAdd(g_sunlit, uint(saturate(sunlit_cascades) * SUM_SCALE + 0.5), unused);
		InterlockedAdd(g_all, uint(saturate(current.far_haze.y) * SUM_SCALE + 0.5), unused);
	}
	g_haze_now[index] = inside ? float2(current.far_haze.x, current.near_haze.x) : -1.0;
	GroupMemoryBarrierWithGroupSync();
	if (inside)
	{
		Layers result = current;
		if (any(keep > 0.0))
		{
			const int2 at = int2(index % 8, index / 8);
			float2 low = g_haze_now[index], high = low;
			[unroll] for (int dy = -CLAMP_REACH; dy <= CLAMP_REACH; ++dy)
			{
				[unroll] for (int dx = -CLAMP_REACH; dx <= CLAMP_REACH; ++dx)
				{
					const int2 q = at + int2(dx, dy);
					const int2 held = clamp(q, 0, 7);
					const float2 v = all(q == held) ? g_haze_now[held.y * 8 + held.x] : -1.0;
					low = v.x >= 0.0 ? min(low, v) : low;
					high = v.x >= 0.0 ? max(high, v) : high;
				}
			}
			history.far_haze.x = clamp(history.far_haze.x, low.x, high.x);
			history.near_haze.x = clamp(history.near_haze.x, low.y, high.y);
			result.far_haze = lerp(current.far_haze, history.far_haze, keep.x);
			result.near_haze = lerp(current.near_haze, history.near_haze, keep.y);
		}
		Output[id.xy] = PackLayers(result);
	}
	if (index == 0 && Params.w > 0.5)
	{
		GlobalsOut.InterlockedAdd(0, g_sunlit);
		GlobalsOut.InterlockedAdd(4, g_all);
		if (all(group.xy == 0))
		{
			GlobalsOut.InterlockedAdd(8, g_open);
			GlobalsOut.InterlockedAdd(12, OPEN_POINTS);
		}
	}
}

float ValueNoise(float3 x);

// Wisps: the air is not even. Banks and wisps of denser and thinner haze, flattened (mist lies in layers), drifting with
// the wind (Wind.xy, summed by the add-on: the game's own wind where the companion gives it, 0.8 m/s calm to 4.5 in a
// storm; 2.85 m/s one way where nothing tells it; at 1.2 the drift could not be seen, only that other places were denser
// half a minute later) and turning over as they go (the finer octave drifts on another way at about 0.8 m/s and
// rises), so a shaft brightens and dims along its length and over time. Fog.z: how much (0: even air, as before 0.2.5).
//   - The density times 0.3 to 1.7 at Fog.z 1, about 1 on average, so the haze as a whole stays as bright (down to 0, a
//     thin patch in front of the camera took all the haze there away).
//   - Only within WISP_FAR of the camera, faded out from WISP_NEAR: farther, a ray goes through so many of them that they
//     average out anyway.
//   - The noise is worked out every WISP_SPACING metres along the ray and blended between, not at every step (at every
//     step it cost 2.3 ms at 128 steps): at most WISP_FAR / WISP_SPACING times a ray, whatever the steps, and at the
//     same distances on every ray, so a ray that ends at a tree and one that goes on past it see the same air.
//   - Large against the steps (the larger octave about WISP_SIZE across, a step of a far ray 8 to 20 m): finer than the
//     steps, they would be grain.
static const float WISP_SIZE = 24.0, WISP_SPACING = 8.0, WISP_NEAR = 100.0, WISP_FAR = 160.0;
float WispDensity(float3 p)
{
	const float time = Lights.w;
	const float3 q = (p - float3(Wind.xy, 0.0)) * (float3(1.0, 1.0, 2.5) / WISP_SIZE);
	const float n = ValueNoise(q) * 0.55 + ValueNoise(q * 2.7 + time * float3(-0.05, 0.07, 0.06) + 5.3) * 0.45;
	return 0.3 + 1.4 * smoothstep(0.35, 0.65, n);
}

// One march along a view ray (length_ metres, the cascades' start a and end b), steps started at jitter: x sunlit haze,
// y transmittance, z haze as if all sunlit, w sunlit haze by the cascades alone (for telling rooms from the open: a
// valley in a mountain's shadow is still the open); near: x sunlit haze and y all the haze gathered by near_length
// (the steps before it: blended over frames by the jitter, the haze up to it)
float4 MarchRay(float3 dir, float length_, float near_length, float3 a[4], float3 b[4], float jitter, int steps, out float2 near)
{
	near = 0.0;
	const float ds = length_ / steps;
	float transmittance = 1.0, light = 0.0, light_lit = 0.0, light_cascades = 0.0;
	// The wisps at wisp_d and wisp_d + WISP_SPACING along the ray
	const bool wisps = Fog.z > 0.0;
	float wisp_d = 0.0, wisp_a = 1.0, wisp_b = 1.0;
	[branch] if (wisps)
	{
		wisp_a = WispDensity(CameraPos.xyz);
		wisp_b = WispDensity(CameraPos.xyz + dir * WISP_SPACING);
	}
	// The points in the sun's disc the steps test their shadow at (see RayVisibility): turned on by the golden angle
	// every step, out from the middle in an order of their own, both started by the jitter
	float blocker = 0.0;
	float2 around;
	sincos(frac(jitter * 7.31) * 6.2831853, around.y, around.x);
	static const float GOLDEN_COS = -0.7373688, GOLDEN_SIN = 0.6754903; // 2.39996 radians
	[loop] for (int i = 0; i < steps; ++i)
	{
		around = float2(around.x * GOLDEN_COS - around.y * GOLDEN_SIN, around.x * GOLDEN_SIN + around.y * GOLDEN_COS);
		const float2 disc = around * sqrt(frac(i * 0.618034 + jitter * 3.17));
		const float t = (i + jitter) / steps;
		const float d = t * length_;
		const float height = dir.z * d; // above the camera
		const float3 p = CameraPos.xyz + dir * d;
		float density = 1.0;
		[branch] if (wisps && d < WISP_FAR)
		{
			[loop] while (d > wisp_d + WISP_SPACING)
			{
				wisp_d += WISP_SPACING;
				wisp_a = wisp_b;
				wisp_b = WispDensity(CameraPos.xyz + dir * (wisp_d + WISP_SPACING));
			}
			const float n = lerp(wisp_a, wisp_b, saturate((d - wisp_d) / WISP_SPACING));
			density = lerp(1.0, n, Fog.z * (1.0 - smoothstep(WISP_NEAR, WISP_FAR, d)));
		}
		const float sigma = Fog.x * exp(-max(height, -60.0) / Fog.y) * density;
		const float step_transmittance = exp(-sigma * ds);
		const float scattered = transmittance * (1.0 - step_transmittance);
		const float cascades = scattered * RayVisibility(t, a, b, disc, blocker);
		light += cascades * TerrainVisibility(p);
		light_cascades += cascades;
		light_lit += scattered;
		transmittance *= step_transmittance;
		if (d < near_length)
			near = float2(light, light_lit);
	}
	return float4(light, transmittance, light_lit, light_cascades);
}

// This frame's light at a texel of the half resolution light (far and near: see Layers), with last frame's at the same
// point of the world (history) and how much of each layer to keep (x far, y near; 0: none usable); the caller blends
// them and writes the texel
Layers Scatter(uint2 id, out float sunlit_cascades, out Layers history, out float2 keep)
{
	const float2 uv = (id.xy + 0.5) / float2(OutputSize.zw);

	const float depth = SceneDepth(uv);
	// The sky has no depth: take the direction from a far point instead
	const float3 far_point = RelativePosition(uv, depth > 0.0 ? depth : 1e-6);
	const float distance = depth > 0.0 ? length(far_point) : SKY_DISTANCE;
	const float3 dir = normalize(far_point);

	// The nearest and farthest of what the image's pixels in this texel show: the depth texels the composite pass reads
	// for them (the four around each), and one more each way (at most 8 x 8). DLSS moves the depth by up to half a
	// texel every frame: without the margin a pine needle or a gap of sky between needles, thinner than a depth texel,
	// went in and out of the texel's reach, its near or far distance jumped, its last frame was left out for being of
	// another distance and the edges of a forest against the sky flickered (0.3.2 test video of 2026-12-08, 09:27)
	float near_d = distance, far_d = distance;
	{
		const float2 size = float2(OutputSize.zw);
		const float2 lo = DepthRect.xy + (id.xy / size) * DepthRect.zw - 0.5;
		const float2 hi = DepthRect.xy + ((id.xy + 1.0) / size) * DepthRect.zw - 0.5;
		const int2 first = max(int2(floor(lo)) - 1, 0);
		const int2 last = min(min(int2(floor(hi)) + 2, int2(InputSize.xy) - 1), first + 7);
		[loop] for (int ty = first.y; ty <= last.y; ++ty)
		{
			[loop] for (int tx = first.x; tx <= last.x; ++tx)
			{
				const float d = DepthTex.Load(int3(tx, ty, 0));
				const float2 t_uv = (float2(tx, ty) + 0.5 - DepthRect.xy) / DepthRect.zw;
				const float dist = d <= 0.0 ? SKY_DISTANCE : length(RelativePosition(t_uv, d));
				near_d = min(near_d, dist);
				far_d = max(far_d, dist);
			}
		}
	}
	const float length_ = min(far_d, March.x), near_length = min(near_d, March.x);

	const float3 cam = CameraPos.xyz, end = cam + dir * length_;
	float3 a[4], b[4];
	[unroll] for (int c = 0; c < 4; ++c)
	{
		a[c] = CascadePosition(c, cam);
		b[c] = CascadePosition(c, end);
	}

	const int steps = clamp(int(March.y), 4, 128);
	// A different start every frame (golden ratio steps), so that blended over frames the steps fill the ray evenly
	const float jitter = frac(GradientNoise(float2(id.xy)) + float(Frame.x % 1024) * 0.618034);

	// Last frame's light at the same point of the world, each layer if it was for about as far a point
	history = (Layers)0;
	keep = 0.0;
	float2 weight = 0.0; // far, near
	float2 prev_uv = uv;
	if (Frame.y != 0)
	{
		const float3 point_ = depth > 0.0 ? cam + far_point : cam + dir * SKY_DISTANCE;
		const float3 rel = depth > 0.0 ? point_ - PrevCameraPos.xyz : dir * SKY_DISTANCE;
		float2 reprojected;
		if (PrevScreen(rel, reprojected))
		{
			prev_uv = reprojected;
			const float expected_far = far_d >= SKY_DISTANCE ? SKY_DISTANCE : length(cam + dir * far_d - PrevCameraPos.xyz);
			const float expected_near = near_d >= SKY_DISTANCE ? SKY_DISTANCE : length(cam + dir * near_d - PrevCameraPos.xyz);
			// Bilinear by hand, leaving out the texels that saw something at another distance
			const float2 texel = prev_uv * float2(OutputSize.zw) - 0.5;
			const int2 base = int2(floor(texel));
			const float2 f = texel - base;
			[unroll] for (int k = 0; k < 4; ++k)
			{
				const int2 p = base + int2(k & 1, k >> 1);
				if (any(p < 0) || any(p >= int2(OutputSize.zw)))
					continue;
				const Layers h = UnpackLayers(ScatterTex.Load(int3(p, 0)));
				const float bilinear = ((k & 1) ? f.x : 1.0 - f.x) * ((k >> 1) ? f.y : 1.0 - f.y);
				const float w_far = bilinear * (abs(h.far_d - expected_far) < 0.05 * expected_far + 1.0 ? 1.0 : 0.0);
				const float w_near = bilinear * (abs(h.near_d - expected_near) < 0.05 * expected_near + 1.0 ? 1.0 : 0.0);
				history.far_haze += h.far_haze * w_far;
				history.near_haze += h.near_haze * w_near;
				weight += float2(w_far, w_near);
			}
		}
	}

	// A NaN or infinity in the history (broken matrices at a load) would be kept frame after frame and reach the game's
	// image, where bloom spreads it into black or white squares: such history is dropped
	if (!AllFinite(float4(history.far_haze, history.near_haze)))
		weight = 0.0;

	float2 near;
	float4 marched = MarchRay(dir, length_, near_length, a, b, jitter, steps, near);
	// Air with little history (just come into view) is marched twice, the second time between the first one's steps, so
	// it is less grainy
	if (min(weight.x, weight.y) < 0.5)
	{
		float2 near2;
		marched = (marched + MarchRay(dir, length_, near_length, a, b, frac(jitter + 0.5), steps, near2)) * 0.5;
		near = (near + near2) * 0.5;
	}
	if (!AllFinite(float4(marched.xzw, near.x)) || !AllFinite(near.yyyy))
	{
		marched = float4(0.0, 1.0, 0.0, 0.0);
		near = 0.0;
	}
	Layers current;
	current.far_haze = marched.xz;
	current.near_haze = near;
	current.far_d = far_d;
	current.near_d = near_d;
	sunlit_cascades = marched.w;

	// Mostly last frame's; less where some of it was left out (so edges do not drag) and while the view moves (less lag;
	// held still, less shimmer)
	const float moved = length((prev_uv - uv) * float2(OutputSize.zw));
	const float most = lerp(0.97, 0.9, saturate(moved));
	if (weight.x > 0.05)
	{
		history.far_haze /= weight.x;
		keep.x = most * saturate(weight.x);
	}
	if (weight.y > 0.05)
	{
		history.near_haze /= weight.y;
		keep.y = most * saturate(weight.y);
	}
	return current;
}

// The glow of the game's point lights in the haze along a view ray, in closed form (no noise). A light lights the air
// as 1/d^2 - 1/r^2 (zero at its radius r; d softened by CORE_SQ so a flame looked at does not blow up), which
// integrates along the ray as int (1/(h^2 + c + (t - tc)^2) - 1/(r^2 + c)) dt = atan((t - tc)/k) / k - t/(r^2 + c), k^2
// = h^2 + c, over the part of the ray in the light's sphere (h: the light's distance from the ray, tc: where it passes
// closest). The medium is taken at the light's height. No shadows here: a light behind a thin wall glows through it,
// within its few metres.
static const float CORE_SQ = 0.25;
static const float PI = 3.14159265;
// How many glow at most (the setting Fire lights: Veil.z, 32 or 128; the places are made for 128), out of how many of
// the game's lights followed from frame to frame (64 with 32, all TRACKED with more). Only the first CACHED_TRACKED
// places have a block in the mod's copy of the shadows; the others read the game's atlas.
static const uint PICKED_LIGHTS = 128;
static const uint TRACKED = 192, CACHED_TRACKED = 64, TRACK_BASE = PICKED_LIGHTS * 32;
// After the tracked ones: for each picked light, its six places in the game's shadow atlas (rows 7 and 8 .xy of its
// entry in the game's list: one uint a cube face), then the faces' scale (row 5 .y), then its shadows: bit 0 in the
// atlas (row 5 .z above 0), bit 1 in a cube shadow map (row 6 .x above 0), bit 2 kept from an earlier frame (the
// light not in the game's list this one), bits 8..15 which cube (row 6 .y), bits 16..23 how dark they are, in 255ths
// (row 5 .w); zeros: no shadows (see PointShadowAt). Spot lights are left out:
// their shadows are read otherwise.
static const uint SHADOW_BASE = TRACK_BASE + TRACKED * 32;
// Then the same for each of the tracked ones, kept from frame to frame (see CSPickLights)
static const uint TRACK_SHADOW_BASE = SHADOW_BASE + PICKED_LIGHTS * 32;
// Then how far each picked light moved since the last frame (xyz, 16 bytes each): a torch carried along, for the blend
// of the glow over frames
static const uint MOTION_BASE = TRACK_SHADOW_BASE + TRACKED * 32;
// Then how far each tracked light is shown in the glow (a float each, 0..1, see CSPickLights)
static const uint SHOWN_BASE = MOTION_BASE + PICKED_LIGHTS * 16;

// Value noise in 3D (smooth, -), for the glow's turbulence
float Hash3(float3 p)
{
	p = frac(p * 0.3183099 + 0.1) * 17.0;
	return frac(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float ValueNoise(float3 x)
{
	const float3 i = floor(x), f = frac(x), u = f * f * (3.0 - 2.0 * f);
	return lerp(lerp(lerp(Hash3(i), Hash3(i + float3(1, 0, 0)), u.x), lerp(Hash3(i + float3(0, 1, 0)), Hash3(i + float3(1, 1, 0)), u.x), u.y),
		lerp(lerp(Hash3(i + float3(0, 0, 1)), Hash3(i + float3(1, 0, 1)), u.x), lerp(Hash3(i + float3(0, 1, 1)), Hash3(i + float3(1, 1, 1)), u.x), u.y), u.z);
}

// Two octaves of rising noise where the ray passes the light break the glow up like smoke (Lights.z: how much; 0 leaves
// it round)
float Turbulence(float3 p)
{
	const float3 q = p * 0.9 - float3(0.0, 0.0, Lights.w * 0.7);
	const float n = ValueNoise(q) * 0.65 + ValueNoise(q * 2.3 + 7.1) * 0.35;
	return lerp(1.0, 0.25 + 1.5 * n, Lights.z);
}

// How much of a point light reaches world point p (1: all, 0: in shadow), from the game's shadow atlas as its lighting
// pass reads it: the cube face of the direction from the light (+x, -x, +y, -y, +z, -z: a.xyzw, b.xy), its place in the
// atlas (a record: x, y and size in 4 texel units in bits 0..9, 10..19 and 20..29, the layer in 30..31), the face's
// scale b.z; the atlas holds the distance to the nearest thing in radii, tested exponentially as the game does
//
// The mod's own copy of those shadows (PointShadow.x is 2: t5 is the copy, not the game's atlas). The game gives a light
// its places in the atlas, takes them away and moves them as the camera moves (which lights have shadows, and how
// large), and leaves lights it takes for hidden out of its list: read straight from the atlas, the shadows in the glow
// came and went with the camera's angle. So each of our TRACKED lights has six tiles of its own (CSCacheShadows copies
// the game's into them every frame it has them), and its shadows stay for as long as we follow the light: of the
// things that do not move exactly, of people as they stood when the game last drew them.
static const int CACHE_TILE = 128, CACHE_ACROSS = 8; // the lights' blocks of 3 x 2 tiles, 8 across (and 8 down: CACHED_TRACKED)
static const float CACHE_NONE = 1.0;                 // nothing nearer than the light's radius
int2 CacheCorner(uint slot, uint face)
{
	return int2((slot % CACHE_ACROSS) * 3 + face % 3, (slot / CACHE_ACROSS) * 2 + face / 3) * CACHE_TILE;
}

// (b.w: bit 0 shadows in the game's atlas this frame, 1 in a cube shadow map, 2 kept from an earlier frame, 3 in the
// mod's copy, whose block is in bits 24..31 for the picked lights; 8..15 which cube, 16..23 how dark)
// A picked light (i) as its shadows are looked up: with the game's radius of this frame where it has one (the glow's is
// eased; see FOLLOW)
float4 ShadowLight(uint i, float4 light)
{
	const float game_radius = asfloat(GlobalsOut.Load(i * 32 + 28));
	return float4(light.xyz, game_radius > 0.0 ? game_radius : light.w);
}

float PointShadowAt(float3 p, float4 light, uint4 a, uint4 b)
{
	const float3 d = p - light.xyz;
	const float3 ad = abs(d);
	uint record = 0, face_index = 0;
	float2 face = 0.0;
	float depth = 0.0;
	if (ad.x >= max(ad.y, ad.z))
	{
		record = d.x < 0.0 ? a.x : a.y;
		face_index = d.x < 0.0 ? 0 : 1;
		face = d.x < 0.0 ? float2(d.y, d.z) : float2(-d.y, d.z);
		depth = ad.x;
	}
	else if (ad.y >= ad.z)
	{
		record = d.y < 0.0 ? a.z : a.w;
		face_index = d.y < 0.0 ? 2 : 3;
		face = d.y < 0.0 ? float2(-d.x, d.z) : float2(d.x, d.z);
		depth = ad.y;
	}
	else
	{
		record = d.z < 0.0 ? b.x : b.y;
		face_index = d.z < 0.0 ? 4 : 5;
		face = d.z < 0.0 ? float2(d.x, d.y) : float2(d.x, -d.y);
		depth = ad.z;
	}
	const float size = ((record >> 20) & 0x3FF) * 4.0;
	const bool in_atlas = size > 0.0 && (record >> 30) == 0 && depth > 0.0 && PointShadow.y > 0.0;
	const float2 ndc = face * (asfloat(b.z) / max(depth, 1e-6));
	const float2 corner = float2((record & 0x3FF) * 4.0, ((record >> 10) & 0x3FF) * 4.0);
	const float2 in_face = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
	const float2 texel = corner + in_face * size;
	const float receiver = 0.99 * length(d) / light.w;
	float lit = 1.0;
	if (PointShadow.x > 1.5)
	{
		if ((b.w & 8) != 0 && depth > 0.0)
		{
			const int2 tile = CacheCorner(b.w >> 24, face_index);
			const float stored = PointShadowTex.Load(int3(clamp(tile + int2(floor(in_face * CACHE_TILE)), tile, tile + CACHE_TILE - 1), 0));
			lit = saturate(exp((stored - receiver) * 144.27));
		}
	}
	else if (in_atlas && (b.w & 1) != 0 && PointShadow.x > 0.5)
	{
		const float stored = PointShadowTex.Load(int3(clamp(int2(texel), int2(corner), int2(corner + size) - 1), 0));
		lit = saturate(exp((stored - receiver) * 144.27));
	}
	// The cube shadow map (the game's for the lights nearest the camera), read the way a cube is: the face of the
	// direction toward the light (+x, -x, +y, -y, +z, -z), its coordinates as Direct3D lays them out
	if ((b.w & 2) != 0 && PointShadow.z > 0.5)
	{
		const float3 v = -d, av = ad;
		uint cube_face;
		float2 st;
		float major;
		if (av.x >= max(av.y, av.z))
		{
			cube_face = v.x > 0.0 ? 0 : 1;
			st = v.x > 0.0 ? float2(-v.z, -v.y) : float2(v.z, -v.y);
			major = av.x;
		}
		else if (av.y >= av.z)
		{
			cube_face = v.y > 0.0 ? 2 : 3;
			st = v.y > 0.0 ? float2(v.x, v.z) : float2(v.x, -v.z);
			major = av.y;
		}
		else
		{
			cube_face = v.z > 0.0 ? 4 : 5;
			st = v.z > 0.0 ? float2(v.x, -v.y) : float2(-v.x, -v.y);
			major = av.z;
		}
		const float2 uv_cube = st / max(major, 1e-6) * 0.5 + 0.5;
		const uint layer = ((b.w >> 8) & 255) * 6 + cube_face;
		const int last = int(PointShadow.w) - 1;
		const float stored = PointCubeTex.Load(int4(clamp(int2(uv_cube * PointShadow.w), 0, last), layer, 0));
		lit *= saturate(exp((stored - receiver) * 144.27));
	}
	return 1.0 + ((b.w >> 16) & 255) / 255.0 * (lit - 1.0);
}

// Points along a ray within a light looked up in its shadows (different ones each frame, blended over frames), for the
// first SHADOWED_LIGHTS picked lights
static const uint SHADOW_SAMPLES = 8, SHADOWED_LIGHTS = 8;
// By rays (CSRayShadows): the first RAY_SLOTS lights the ray passes through, RAY_SAMPLES points each
static const uint RAY_SLOTS = 8, RAY_SAMPLES = 4; // (8 until 0.3.1: up to 64 rays a texel, some 16 ms in Novigrad at night on an RTX 5070)
static const float SHADOW_ROOM = 0.15; // (0.2 until 0.2.4: a shadow that had moved away stayed at a fifth of its darkness)

// For the four depth texels around the pixel (distance), blended by weight: with one texel, jittered by DLSS, the glow
// behind edges in front of a fire flickered. low, high: the least and most of the four for the blend over frames (a
// float4 per colour: no arrays); with shadows, the range the samples along the ray allow. jitter: 0..1 per pixel and
// frame.
// A picked light's (key: its place + 1) share of the glow its shadows leave, from one texel of the rays' texture (see
// CSRayShadows); found: whether that texel has it
float RaySlotSeen(uint4 packed, uint key, out bool found)
{
	found = false;
	float seen = 1.0;
	[unroll] for (uint s = 0; s < RAY_SLOTS; ++s)
	{
		const uint entry = (packed[s >> 1] >> ((s & 1) * 16)) & 0xFFFF;
		if ((entry >> 8) == key)
		{
			found = true;
			seen = (entry & 255) / 255.0;
		}
	}
	return seen;
}

float3 PointLightGlow(float3 dir, float4 distance, float4 weight, float jitter, float2 ray_texel, out float3 low, out float3 high, out float2 seen_range,
	out float anchor, out float3 anchor_motion)
{
	// With the shadows by rays: the 3 x 3 texels of the rays' texture nearest the pixel, weighted by a tent 1.5 texels
	// wide each way, among those that have the light (a texel whose ray ends before it, at a character in front, does
	// not). The four around it alone left the shadows grainy: 8 rays a texel, each lit or not; nine texels take 72.
	const int2 ray_centre = int2(floor(ray_texel + 0.5));
	const int2 ray_last = int2(OutputSize.zw) - 1;
	float anchor_sum = 0.0, anchor_weight = 0.0;
	float3 motion_sum = 0.0;
	float4 red = 0.0, green = 0.0, blue = 0.0;
	float4 red_low = 0.0, green_low = 0.0, blue_low = 0.0, red_high = 0.0, green_high = 0.0, blue_high = 0.0;
	// (the brightness of what this frame's points saw, without the room: seen_range)
	float4 seen_least = 0.0, seen_most = 0.0;
	static const float3 LUMA = float3(0.3, 0.59, 0.11);
	uint shadowed = 0;
	const float far = max(max(distance.x, distance.y), max(distance.z, distance.w));
	[loop] for (uint i = 0; i < PICKED_LIGHTS; ++i)
	{
		const float4 light = asfloat(GlobalsOut.Load4(i * 32));
		if (light.w <= 0.0)
			break; // the picked ones come first, the rest have no radius
		const float3 to = light.xyz - CameraPos.xyz;
		const float tc = dot(to, dir);
		const float h_sq = max(dot(to, to) - tc * tc, 0.0);
		const float r_sq = light.w * light.w;
		if (h_sq >= r_sq)
			continue;
		const float half_chord = sqrt(r_sq - h_sq);
		const float t0 = max(tc - half_chord, 0.0);
		if (min(tc + half_chord, far) <= t0)
			continue;
		const float4 t1 = max(min(tc + half_chord, distance), t0);
		const float k = sqrt(h_sq + CORE_SQ);
		const float start = atan((t0 - tc) / k);
		const float4 integral = max((atan((t1 - tc) / k) - start) / k - (t1 - t0) / (r_sq + CORE_SQ), 0.0);
		const float sigma = Fog.x * exp(-max(light.z - CameraPos.z, -60.0) / Fog.y);
		const float3 colour = asfloat(GlobalsOut.Load3(i * 32 + 16));
		const float4 corners = integral * (sigma * exp(-Fog.x * t0) * Turbulence(CameraPos.xyz + dir * clamp(tc, t0, max(max(t1.x, t1.y), max(t1.z, t1.w)))));

		// The part of the glow the light's shadows leave: points along the ray within the light, spread evenly in the
		// angle the light is seen at (closer near the light, where it glows most), each weighted by its glow; per depth
		// texel, the points before its end
		float4 seen = 1.0, seen_low = 1.0, seen_high = 1.0, tight_low = 1.0, tight_high = 1.0;
		const uint4 a = GlobalsOut.Load4(SHADOW_BASE + i * 32), b = GlobalsOut.Load4(SHADOW_BASE + i * 32 + 16);
		if (Rays.x > 0.5)
		{
			float sum = 0.0, sum2 = 0.0, total = 0.0, least = 1.0, most = 0.0;
			[unroll] for (int c = 0; c < 9; ++c)
			{
				const int2 texel = ray_centre + int2(c % 3 - 1, c / 3 - 1);
				const float2 apart = abs(float2(texel) - ray_texel);
				const float w = max(1.5 - apart.x, 0.0) * max(1.5 - apart.y, 0.0);
				bool found;
				const float v = RaySlotSeen(RayShadowTex.Load(int3(clamp(texel, int2(0, 0), ray_last), 0)), i + 1, found);
				const bool counted = found && w > 0.0;
				sum += counted ? w * v : 0.0;
				sum2 += counted ? w * v * v : 0.0;
				total += counted ? w : 0.0;
				least = counted ? min(least, v) : least;
				most = counted ? max(most, v) : most;
			}
			if (total > 1e-4)
			{
				// The range the blend over frames keeps last frame's glow within, fully: what the texels around say,
				// their mean and spread within their extremes (as the atlas's points give theirs). Held to the mean
				// alone (until the second ray build), last frame's glow was let go at once and the rays' grain stayed.
				const float v = sum / total;
				const float spread = sqrt(max(sum2 / total - v * v, 0.0));
				const float low = max(least, v - 1.5 * spread), high = min(most, v + 1.5 * spread);
				seen = v;
				seen_low = max(low - SHADOW_ROOM, 0.0);
				seen_high = min(high + SHADOW_ROOM, 1.0);
				tight_low = low;
				tight_high = high;
			}
		}
		else if ((PointShadow.x > 0.5 || PointShadow.z > 0.5) && (b.w & 11) != 0 && shadowed < SHADOWED_LIGHTS)
		{
			++shadowed;
			const float angle1 = atan((max(max(t1.x, t1.y), max(t1.z, t1.w)) - tc) / k);
			float4 sum = 0.0, total = 0.0, least = 1.0, most = 0.0;
			[loop] for (uint s = 0; s < SHADOW_SAMPLES; ++s)
			{
				const float angle = lerp(start, angle1, (s + jitter) / SHADOW_SAMPLES);
				const float t = tc + k * tan(angle);
				const float off = t - tc;
				const float w = max(1.0 - (h_sq + CORE_SQ + off * off) / (r_sq + CORE_SQ), 0.0);
				const float v = PointShadowAt(CameraPos.xyz + dir * t, ShadowLight(i, light), a, b);
				const float4 before = t < t1 ? 1.0 : 0.0;
				sum += before * w * v;
				total += before * w;
				least = before > 0.0 ? min(least, v) : least;
				most = before > 0.0 ? max(most, v) : most;
			}
			// The range the blend over frames keeps last frame's glow within: what this frame's points saw, with room
			// each way (held to it exactly, a thin shadow missed this frame cleared what earlier frames found and the
			// shafts flickered; let free, the glow trailed behind a carried torch)
			const bool4 any_point = total > 1e-6;
			seen = any_point ? sum / max(total, 1e-6) : 1.0;
			seen_low = any_point ? max(least - SHADOW_ROOM, 0.0) : 1.0;
			seen_high = any_point ? min(most + SHADOW_ROOM, 1.0) : 1.0;
			tight_low = any_point ? least : 1.0;
			tight_high = any_point ? most : 1.0;
		}
		seen_least += dot(colour, LUMA) * corners * tight_low;
		seen_most += dot(colour, LUMA) * corners * tight_high;
		red += colour.r * corners * seen;
		green += colour.g * corners * seen;
		blue += colour.b * corners * seen;
		red_low += colour.r * corners * seen_low;
		green_low += colour.g * corners * seen_low;
		blue_low += colour.b * corners * seen_low;
		red_high += colour.r * corners * seen_high;
		green_high += colour.g * corners * seen_high;
		blue_high += colour.b * corners * seen_high;
		// Where along the ray the glow mostly is: by the light, where the ray passes it closest
		const float amount = dot(colour, LUMA) * dot(corners, weight);
		anchor_sum += amount * clamp(tc, t0, max(max(t1.x, t1.y), max(t1.z, t1.w)));
		anchor_weight += amount;
		motion_sum += amount * asfloat(GlobalsOut.Load3(MOTION_BASE + i * 16));
	}
	anchor = anchor_weight > 0.0 ? anchor_sum / anchor_weight : 0.0;
	anchor_motion = anchor_weight > 0.0 ? motion_sum / anchor_weight : 0.0;
	const float scale = Lights.y / (4.0 * PI);
	low = float3(min(min(red_low.x, red_low.y), min(red_low.z, red_low.w)), min(min(green_low.x, green_low.y), min(green_low.z, green_low.w)),
		min(min(blue_low.x, blue_low.y), min(blue_low.z, blue_low.w))) * scale;
	high = float3(max(max(red_high.x, red_high.y), max(red_high.z, red_high.w)), max(max(green_high.x, green_high.y), max(green_high.z, green_high.w)),
		max(max(blue_high.x, blue_high.y), max(blue_high.z, blue_high.w))) * scale;
	seen_range = float2(min(min(seen_least.x, seen_least.y), min(seen_least.z, seen_least.w)),
		max(max(seen_most.x, seen_most.y), max(seen_most.z, seen_most.w))) * scale;
	return float3(dot(red, weight), dot(green, weight), dot(blue, weight)) * scale;
}

// The game's glowing lights, kept in a list of TRACKED of our own (u2, after the PICKED_LIGHTS the composite reads) so
// they do not pop: the game drops lights it hides (occlusion culling), and with more lights than glow the chosen ones
// swapped as the camera moved. Each frame each of ours looks for itself in the game's list (same radius, within
// MATCH_METRES, so a carried torch is followed), takes the new position and moves its colour part way (fires flicker);
// not found, it fades out over a second or two if it is in plain view, and is kept for a few seconds if it is not (see
// InPlainView). The game's lights none of ours found are scored (bright, large, near
// within 120 m), sorted (bitonic, in groupshared memory), and the best fill the free places, fading in. Ours are then
// scored and the best PICKED_LIGHTS written for the composite (position and radius, colour; radius 0 ends the list).
// Params.y: the list was just made. The game's list (b13 of its lighting pass): the count at row 67 (y), ten rows a
// light from row 98.
static const uint LIGHT_COUNT_ROW = 67, FIRST_LIGHT_ROW = 98, LIGHT_ROWS = 10, MAX_GAME_LIGHTS = 342;
// (fires sway and breathe: position and radius change every frame, so matching allows some of both, or a campfire was
// new every frame and never lit up)
// FOLLOW: how far colour and radius move toward the game's each frame. The game's fires flicker in both, and up to 0.2.7
// the colour followed at 0.3 a frame and the radius at once: the glow in the haze pulsed with every flicker, the more
// the higher Fire glow in the haze (a player's report, 30 Nov 2026). At 0.08 the glow breathes over a fraction of a
// second and the flicker stays on the game's lit surfaces. The radius the shadows are looked up with stays the game's
// own of this frame (the cube shadows hold distance over it): the picked light's colour.w
static const float MATCH_METRES = 1.0, MATCH_RADIUS = 0.5, FOLLOW = 0.08, FADE = 0.93, FADED_FRAMES = 60.0, START = 0.6;
static const float SPOT_MARK = 1000.0;

// How well one of the game's lights fits one of ours: squared distance and radius difference; 1e30 where it cannot be
// the same. A fire is often a large light with shadows plus a small spot light: by position alone ours flipped between
// them and the shadows came and went.
float MatchCost(float4 p, bool p_spot, float4 pos, bool spot)
{
	const float3 d = p.xyz - pos.xyz;
	const float dr = p.w - pos.w;
	return p_spot == spot && abs(dr) < MATCH_RADIUS * pos.w && dot(d, d) < MATCH_METRES * MATCH_METRES ? dot(d, d) + dr * dr : 1e30;
}

bool IsSpot(uint l)
{
	return (asuint(G[FIRST_LIGHT_ROW + l * LIGHT_ROWS + 3].w) & 1) != 0;
}

// Whether two places in the shadow atlas (records: x, y, size in 4 texel units) overlap
bool PlacesOverlap(uint p, uint q)
{
	const uint ps = (p >> 20) & 0x3FF, qs = (q >> 20) & 0x3FF;
	const uint px = p & 0x3FF, py = (p >> 10) & 0x3FF, qx = q & 0x3FF, qy = (q >> 10) & 0x3FF;
	return ps != 0 && qs != 0 && px < qx + qs && qx < px + ps && py < qy + qs && qy < py + ps;
}

// Whether any of one light's six places overlaps any of another's (a: faces 0..3, b.xy: 4 and 5)
bool AnyPlaceOverlaps(uint4 a, uint2 b, uint4 c, uint2 d)
{
	bool hit = false;
	[loop] for (uint f = 0; f < 6; ++f)
	{
		const uint p = f == 0 ? a.x : f == 1 ? a.y : f == 2 ? a.z : f == 3 ? a.w : f == 4 ? b.x : b.y;
		hit = hit || PlacesOverlap(p, c.x) || PlacesOverlap(p, c.y) || PlacesOverlap(p, c.z) || PlacesOverlap(p, c.w) ||
			PlacesOverlap(p, d.x) || PlacesOverlap(p, d.y);
	}
	return hit;
}

// The shadows of the game's light l, as kept at SHADOW_BASE (zeros: none, or a spot light)
void ShadowsOf(uint l, out uint4 a, out uint4 b)
{
	const uint row = FIRST_LIGHT_ROW + min(l, MAX_GAME_LIGHTS - 1) * LIGHT_ROWS;
	const uint kinds = (G[row + 5].z > 0.0 ? 1u : 0u) | (G[row + 6].x > 0.0 ? 2u : 0u);
	const uint cube = min(uint(max(G[row + 6].y, 0.0)), 255u), darkness = uint(saturate(G[row + 5].w) * 255.0 + 0.5);
	const bool shadowed = kinds != 0 && !IsSpot(min(l, MAX_GAME_LIGHTS - 1));
	// (bit 3: with the mod's copy in use, shadows in the atlas go into it this frame)
	const uint copied = PointShadow.x > 1.5 && (kinds & 1) != 0 ? 8u : 0u;
	a = shadowed ? asuint(G[row + 7]) : uint4(0, 0, 0, 0);
	b = shadowed ? uint4(asuint(G[row + 8].xy), asuint(G[row + 5].y), kinds | copied | (cube << 8) | (darkness << 16)) : uint4(0, 0, 0, 0);
}

// Whether any light in the game's list (count of them) has shadows where one of ours kept its own (a, b as at
// SHADOW_BASE): any of its atlas places, wholly or in part, or its cube shadow map. Then what is kept is another
// light's by now.
bool ShadowsTaken(uint4 kept_a, uint4 kept_b, uint count)
{
	bool taken = false;
	const bool kept_cube = (kept_b.w & 2) != 0;
	const uint cube = (kept_b.w >> 8) & 255;
	[loop] for (uint l = 0; l < count; ++l)
	{
		const uint row = FIRST_LIGHT_ROW + l * LIGHT_ROWS;
		if (taken || IsSpot(l))
			continue;
		if (G[row + 5].z > 0.0)
			taken = AnyPlaceOverlaps(kept_a, kept_b.xy, asuint(G[row + 7]), asuint(G[row + 8].xy));
		if (!taken && kept_cube && G[row + 6].x > 0.0)
			taken = min(uint(max(G[row + 6].y, 0.0)), 255u) == cube;
	}
	return taken;
}

// Whether a point is in plain view: on last frame's screen and not behind what the depth shows there (this frame's
// depth, a frame apart: fine with these margins). The game leaves the lights it takes for hidden out of its list
// (behind a wall, in a building), and which those are changes with the camera's angle, while their glow in the haze
// still shows past whatever hides them. So one of ours that is not in the list and not in plain view is kept as it
// was for HOLD_FRAMES; one in plain view and not in the list has gone out.
static const float VIEW_EDGE = 0.02, HIDDEN_METRES = 0.75, HOLD_FRAMES = 300.0;
static const uint COPY_KEPT = 0x00FF0008u; // of b.w, what stays of shadows that go on from the mod's copy: bit 3 and how dark
bool InPlainView(float3 world)
{
	// (no early return: the compiler then warns of uninitialized values)
	float2 uv;
	const bool on_screen = PrevScreen(world - PrevCameraPos.xyz, uv) && all(uv > VIEW_EDGE) && all(uv < 1.0 - VIEW_EDGE);
	return on_screen && length(world - CameraPos.xyz) < ViewDistance(saturate(uv)) + HIDDEN_METRES;
}
static const uint REPLACE_TRIES = 8;
groupshared float g_score[512];
groupshared uint g_light[512];
groupshared uint g_taken[512];
groupshared float4 g_track_pos[TRACKED];
groupshared float4 g_track_colour[TRACKED]; // w: frames since the game's list last had it, SPOT_MARK more for a spot light
groupshared uint g_track_index[TRACKED];    // where in the game's list it is this frame (TRACK_NONE: not in it)
groupshared float3 g_track_motion[TRACKED]; // how far it moved since the last frame
groupshared uint4 g_track_shadow_a[TRACKED]; // its shadows, as at SHADOW_BASE
groupshared uint4 g_track_shadow_b[TRACKED];
groupshared float g_track_shown[TRACKED];   // how far it is shown in the glow (0: not, and it takes no place there)
groupshared uint g_out[PICKED_LIGHTS];      // the tracked ones shown, best first
groupshared uint g_out_count;
static const uint TRACK_NONE = 0xFFFFFFFFu;

// A tracked place's shadows as kept: only the first CACHED_TRACKED places have a block in the mod's copy (bit 3)
uint4 KeptShadowB(uint place, uint4 b)
{
	return place < CACHED_TRACKED ? b : uint4(b.xyz, b.w & ~8u);
}

// How many of the game's lights glow at most, and how many are followed for them
uint PickLimit()
{
	return Veil.z > 64.0 ? PICKED_LIGHTS : 32u;
}
uint TrackLimit()
{
	return Veil.z > 64.0 ? TRACKED : 64u;
}

static const float MIN_LUMINANCE = 1.5, GLOW_REFERENCE = 40.0, GLOW_EVENING = 0.75, GLOW_MOST_BOOST = 3.0;

float LightScore(float4 p, float3 c)
{
	const float luminance = dot(c, float3(0.3, 0.59, 0.11));
	const float gap = max(length(p.xyz - CameraPos.xyz) - p.w, 1.0);
	// (fails for NaN too; below MIN_LUMINANCE: the game's white helper lights, which light no fire)
	return p.w > 0.0 && p.w < 100.0 && luminance > MIN_LUMINANCE && luminance < 1e6 && gap < 120.0 ? luminance * p.w * p.w / (gap * gap) : -1.0;
}

// The game's lights differ five to ten times in brightness (a lantern 40, a big campfire 200 and more): the glow
// follows brightness only weakly, its colour scaled by (GLOW_REFERENCE / brightness)^GLOW_EVENING, at most
// GLOW_MOST_BOOST times for dim ones

float3 GlowColour(float3 c)
{
	const float luminance = max(dot(c, float3(0.3, 0.59, 0.11)), 1e-3);
	return c * min(pow(GLOW_REFERENCE / luminance, GLOW_EVENING), GLOW_MOST_BOOST);
}

// Sorts g_score (with g_light alongside), largest first; called by all 512 threads
void SortScores(uint i)
{
	for (uint k = 2; k <= 512; k <<= 1)
	{
		for (uint j = k >> 1; j > 0; j >>= 1)
		{
			const uint other = i ^ j;
			if (other > i)
			{
				const float a = g_score[i], b = g_score[other];
				if ((a < b) == ((i & k) == 0))
				{
					g_score[i] = b;
					g_score[other] = a;
					const uint t = g_light[i];
					g_light[i] = g_light[other];
					g_light[other] = t;
				}
			}
			GroupMemoryBarrierWithGroupSync();
		}
	}
}

[numthreads(512, 1, 1)]
void CSPickLights(uint3 id : SV_GroupThreadID)
{
	const uint i = id.x;
	const uint count = min(asuint(G[LIGHT_COUNT_ROW].y), MAX_GAME_LIGHTS);
	g_taken[i] = 0;
	GroupMemoryBarrierWithGroupSync();

	// Ours, followed into the game's list. Each of the game's lights goes to one of ours only (the brightest that found
	// it): two could take the same one and follow it together for good, the torch glowing twice as bright
	float4 pos = 0.0, colour = 0.0;
	float shown = 0.0;
	int found = -1;
	uint claim = 0;
	if (i < TRACKED)
	{
		pos = Params.y > 0.5 ? 0.0 : asfloat(GlobalsOut.Load4(TRACK_BASE + i * 32));
		colour = Params.y > 0.5 ? 0.0 : asfloat(GlobalsOut.Load4(TRACK_BASE + i * 32 + 16));
		shown = Params.y > 0.5 ? 0.0 : saturate(asfloat(GlobalsOut.Load(SHOWN_BASE + i * 4))); // (NaN: 0)
		g_track_shadow_a[i] = Params.y > 0.5 ? uint4(0, 0, 0, 0) : GlobalsOut.Load4(TRACK_SHADOW_BASE + i * 32);
		g_track_shadow_b[i] = Params.y > 0.5 ? uint4(0, 0, 0, 0) : GlobalsOut.Load4(TRACK_SHADOW_BASE + i * 32 + 16);
		if (!(pos.w > 0.0 && pos.w < 100.0) || any(!(abs(colour) < 1e6)))
			pos = colour = 0.0;
		if (pos.w > 0.0)
		{
			const bool spot = colour.w >= SPOT_MARK;
			float nearest = 1e29;
			[loop] for (uint l = 0; l < count; ++l)
			{
				const float cost = MatchCost(G[FIRST_LIGHT_ROW + l * LIGHT_ROWS], IsSpot(l), pos, spot);
				if (cost < nearest)
				{
					nearest = cost;
					found = int(l);
				}
			}
			if (found >= 0)
			{
				// brightness above, our place below (8 bits: TRACKED is 192; with 6, as 0.2.8 had, places 64 and up
				// overlapped the brightness and two could tie, both following one light): unique, and never 0 (free)
				claim = ((min(uint(max(dot(colour.rgb, float3(0.3, 0.59, 0.11)), 0.0) * 16.0), 0x7FFFFFu) << 8) | i) + 1;
				InterlockedMax(g_taken[min(uint(found), 511u)], claim);
			}
		}
	}
	GroupMemoryBarrierWithGroupSync();
	// One that lost its light looks once more among the ones nobody took (some fires have two lights in one place: each
	// of ours gets one)
	if (i < TRACKED && found >= 0 && g_taken[min(uint(found), 511u)] != claim)
	{
		found = -1;
		const bool spot = colour.w >= SPOT_MARK;
		float nearest = 1e29;
		[loop] for (uint l = 0; l < count; ++l)
		{
			const float cost = MatchCost(G[FIRST_LIGHT_ROW + l * LIGHT_ROWS], IsSpot(l), pos, spot);
			if (g_taken[l] == 0 && cost < nearest)
			{
				nearest = cost;
				found = int(l);
			}
		}
		if (found >= 0)
			InterlockedMax(g_taken[min(uint(found), 511u)], claim);
		else
			found = 512; // lost, with nothing left to take
	}
	GroupMemoryBarrierWithGroupSync();
	if (i < TRACKED)
	{
		g_track_index[i] = TRACK_NONE;
		g_track_motion[i] = 0.0;
		if (found >= 0 && found < 512 && g_taken[min(uint(found), 511u)] == claim)
		{
			g_track_motion[i] = G[FIRST_LIGHT_ROW + found * LIGHT_ROWS].xyz - pos.xyz;
			pos = float4(G[FIRST_LIGHT_ROW + found * LIGHT_ROWS].xyz, lerp(pos.w, G[FIRST_LIGHT_ROW + found * LIGHT_ROWS].w, FOLLOW));
			colour = float4(lerp(colour.rgb, G[FIRST_LIGHT_ROW + found * LIGHT_ROWS + 3].rgb, FOLLOW), colour.w >= SPOT_MARK ? SPOT_MARK : 0.0);
			g_track_index[i] = uint(found);
			uint4 a, b;
			ShadowsOf(uint(found), a, b);
			b = KeptShadowB(i, b);
			// In the list, but without the shadows it had (the game gives and takes them by the camera's place and
			// angle). With the mod's copy: the copy goes on (its scale and darkness kept, this frame's cube shadows
			// with it). Without: the game's places kept go on for up to 255 frames (counted in bits 24..31) while no
			// light in the list has shadows in their place.
			const uint kept_w = g_track_shadow_b[i].w, kept_frames = kept_w >> 24;
			if (PointShadow.x > 1.5 && (b.w & 1) == 0 && (kept_w & 8) != 0)
				g_track_shadow_b[i].w = (kept_w & COPY_KEPT) | 4u | (b.w & 0x0000FF02u);
			else if (PointShadow.x < 1.5 && (b.w & 3) == 0 && (kept_w & 3) != 0 && colour.w < SPOT_MARK && kept_frames < 255 &&
				!ShadowsTaken(g_track_shadow_a[i], g_track_shadow_b[i], count))
				g_track_shadow_b[i].w = (kept_w & 0x00FFFFFFu) | 4u | ((kept_frames + 1) << 24);
			else
			{
				g_track_shadow_a[i] = a;
				g_track_shadow_b[i] = b;
			}
		}
		else if (found >= 0)
			pos = colour = 0.0; // another of ours has this light: this one is let go at once
		else if (pos.w > 0.0)
		{
			// Not in the game's list this frame. It is kept as it was, glow and all, in two cases. A fire's large light
			// with shadows that is left out now and then, by the camera's angle, while it still lights: for as long as
			// the fire is still there (its small spot light within MATCH_METRES). And any light that is not in plain
			// view (InPlainView): for HOLD_FRAMES, counted in colour.w. Its shadows are kept with it while no light in
			// the list has shadows in their place (ShadowsTaken; only the first atlas place checked, another light's
			// shadows came through). Otherwise it fades out over FADED_FRAMES, colour.w counting on from HOLD_FRAMES.
			bool fire_there = false;
			[loop] for (uint l = 0; l < count; ++l)
			{
				const float3 d = G[FIRST_LIGHT_ROW + l * LIGHT_ROWS].xyz - pos.xyz;
				fire_there = fire_there || dot(d, d) < MATCH_METRES * MATCH_METRES;
			}
			const float mark = colour.w >= SPOT_MARK ? SPOT_MARK : 0.0;
			const uint kept_w = g_track_shadow_b[i].w;
			const bool had_shadows = (kept_w & 11) != 0;
			const bool copy_kept = PointShadow.x > 1.5 && (kept_w & 8) != 0; // (the mod's copy: nothing can take its place)
			const bool fire_kept = had_shadows && fire_there;
			if (fire_kept || (colour.w - mark < HOLD_FRAMES && !InPlainView(pos.xyz)))
			{
				if (copy_kept)
				{
					// The game goes on drawing the shadows of a fire's large light it leaves out of its list: they are
					// copied on from the places it last had (bit 0 stays) until a light in the list has shadows there;
					// from then on the copy stays as it is (without this such fires' shadows froze: people stood still)
					const bool drawn_on = (kept_w & 1) != 0 && !ShadowsTaken(g_track_shadow_a[i], g_track_shadow_b[i], count);
					g_track_shadow_b[i].w = (kept_w & (COPY_KEPT | (drawn_on ? 1u : 0u))) | 4u;
				}
				else if (had_shadows && !ShadowsTaken(g_track_shadow_a[i], g_track_shadow_b[i], count))
					g_track_shadow_b[i].w |= 4; // kept (bit 2: for the developer view)
				else
				{
					g_track_shadow_a[i] = uint4(0, 0, 0, 0);
					g_track_shadow_b[i] = uint4(0, 0, 0, 0);
				}
				colour.w += fire_kept ? 0.0 : 1.0;
			}
			else
			{
				// (fading out: with its shadows to the end where they are in the mod's copy)
				if (copy_kept)
					g_track_shadow_b[i].w = (kept_w & COPY_KEPT) | 4u;
				else
				{
					g_track_shadow_a[i] = uint4(0, 0, 0, 0);
					g_track_shadow_b[i] = uint4(0, 0, 0, 0);
				}
				colour = float4(colour.rgb * FADE, max(colour.w, mark + HOLD_FRAMES) + 1.0);
				if (colour.w - mark > HOLD_FRAMES + FADED_FRAMES)
					pos = colour = 0.0;
			}
		}
		else
		{
			g_track_shadow_a[i] = uint4(0, 0, 0, 0);
			g_track_shadow_b[i] = uint4(0, 0, 0, 0);
		}
		g_track_pos[i] = pos;
		g_track_colour[i] = colour;
		g_track_shown[i] = pos.w > 0.0 ? shown : 0.0;
	}
	GroupMemoryBarrierWithGroupSync();

	// The game's lights none of ours found, best first
	g_score[i] = i < count && g_taken[i] == 0 ? LightScore(G[FIRST_LIGHT_ROW + i * LIGHT_ROWS], G[FIRST_LIGHT_ROW + i * LIGHT_ROWS + 3].rgb) : -1.0;
	g_light[i] = i;
	GroupMemoryBarrierWithGroupSync();
	SortScores(i);

	// Into the free places (up to TrackLimit), dim at first; with all taken (a town has over a hundred lights), each of
	// the next best replaces the weakest of ours if it would glow over twice as much (else a fire coming into view
	// waited for a place), but never one that is shown in the glow: that one fades out first. One thread,
	// REPLACE_TRIES candidates.
	const uint track_limit = TrackLimit(), pick_limit = PickLimit();
	if (i == 0)
	{
		uint next = 0;
		for (uint t = 0; t < track_limit; ++t)
		{
			// (HLSL works out every operand: the index is kept within the array)
			if (g_track_pos[t].w > 0.0 || next >= 512 || g_score[min(next, 511)] <= 0.0)
				continue;
			g_track_pos[t] = G[FIRST_LIGHT_ROW + g_light[next] * LIGHT_ROWS];
			g_track_colour[t] = float4(G[FIRST_LIGHT_ROW + g_light[next] * LIGHT_ROWS + 3].rgb * START, IsSpot(g_light[next]) ? SPOT_MARK : 0.0);
			g_track_index[t] = g_light[next];
			g_track_motion[t] = 0.0;
			g_track_shown[t] = 0.0;
			uint4 a, b;
			ShadowsOf(g_light[next], a, b);
			g_track_shadow_a[t] = a;
			g_track_shadow_b[t] = KeptShadowB(t, b);
			++next;
		}
		for (uint tries = 0; tries < REPLACE_TRIES && next < 512 && g_score[min(next, 511)] > 0.0; ++tries, ++next)
		{
			uint weakest = 0;
			float weakest_score = 1e30;
			for (uint w = 0; w < track_limit; ++w)
			{
				const float score = max(LightScore(g_track_pos[w], g_track_colour[w].rgb), 0.0);
				if (g_track_shown[w] <= 0.0 && score < weakest_score)
				{
					weakest_score = score;
					weakest = w;
				}
			}
			if (weakest_score >= 1e30 || g_score[min(next, 511)] <= 2.0 * weakest_score)
				break;
			g_track_pos[weakest] = G[FIRST_LIGHT_ROW + g_light[min(next, 511)] * LIGHT_ROWS];
			g_track_colour[weakest] = float4(G[FIRST_LIGHT_ROW + g_light[min(next, 511)] * LIGHT_ROWS + 3].rgb * START, IsSpot(g_light[min(next, 511)]) ? SPOT_MARK : 0.0);
			g_track_index[weakest] = g_light[min(next, 511)];
			g_track_motion[weakest] = 0.0;
			g_track_shown[weakest] = 0.0;
			uint4 a, b;
			ShadowsOf(g_light[min(next, 511)], a, b);
			g_track_shadow_a[weakest] = a;
			g_track_shadow_b[weakest] = KeptShadowB(weakest, b);
		}
	}
	GroupMemoryBarrierWithGroupSync();

	// Which of ours glow. Up to 0.2.7 the best PICKED_LIGHTS (then 32) by score, cut hard: with more lights than that in
	// reach (a town at night), the ones at the cut swapped as the camera moved and their glow went fully on or off in one
	// frame (a player traced the flicker by fires to it, 2 Dec 2026, and fixed it in their own build much as here). Now
	// each one's glow fades in and out (Veil.w a frame: about half a second), one already shown counts twice as much,
	// and a new one only takes a place no shown one holds. The ones fading in score by the colour they are heading for.
	g_score[i] = i < TRACKED && g_track_pos[i].w > 0.0 ?
		(max(LightScore(g_track_pos[i], g_track_colour[i].rgb), 0.0) + 1e-6) * (g_track_shown[i] > 0.0 ? 2.0 : 1.0) : -1.0;
	g_light[i] = i;
	GroupMemoryBarrierWithGroupSync();
	SortScores(i);
	// (g_taken, done with: each place's rank)
	g_taken[min(g_light[i], 511u)] = i;
	GroupMemoryBarrierWithGroupSync();
	if (i < TRACKED && g_track_shown[i] > 0.0)
	{
		const uint rank = g_taken[i];
		const bool wanted = rank < pick_limit && g_score[min(rank, 511u)] > 0.0;
		g_track_shown[i] = wanted ? min(g_track_shown[i] + Veil.w, 1.0) : max(g_track_shown[i] - Veil.w, 0.0);
	}
	GroupMemoryBarrierWithGroupSync();
	// The wanted ones not shown yet into the places free, best first; then the shown ones, best first, for the composite
	// (the first SHADOWED_LIGHTS of them have their shadows looked up)
	if (i == 0)
	{
		uint used = 0;
		for (uint t = 0; t < TRACKED; ++t)
			used += g_track_shown[t] > 0.0 ? 1u : 0u;
		for (uint r = 0; r < pick_limit && used < pick_limit; ++r)
		{
			const uint t = min(g_light[r], TRACKED - 1);
			if (g_score[r] > 0.0 && g_track_shown[t] <= 0.0)
			{
				g_track_shown[t] = max(Veil.w, 1e-3);
				++used;
			}
		}
		uint n = 0;
		for (uint r2 = 0; r2 < TRACKED && n < PICKED_LIGHTS; ++r2)
		{
			const uint t = min(g_light[r2], TRACKED - 1);
			if (g_score[r2] > 0.0 && g_track_shown[t] > 0.0)
				g_out[n++] = t;
		}
		g_out_count = n;
	}
	GroupMemoryBarrierWithGroupSync();

	// Ours kept for the next frame, and the shown ones for the composite pass
	if (i < TRACKED)
	{
		GlobalsOut.Store4(TRACK_BASE + i * 32, asuint(g_track_pos[i]));
		GlobalsOut.Store4(TRACK_BASE + i * 32 + 16, asuint(g_track_colour[i]));
		GlobalsOut.Store4(TRACK_SHADOW_BASE + i * 32, g_track_shadow_a[i]);
		GlobalsOut.Store4(TRACK_SHADOW_BASE + i * 32 + 16, g_track_shadow_b[i]);
		GlobalsOut.Store(SHOWN_BASE + i * 4, asuint(g_track_shown[i]));
	}
	if (i < PICKED_LIGHTS)
	{
		const bool picked = i < g_out_count;
		const uint t = picked ? g_out[i] : 0u;
		GlobalsOut.Store4(i * 32, asuint(picked ? g_track_pos[t] : float4(0.0, 0.0, 0.0, 0.0)));
		// (w: the game's radius this frame, for the shadows; 0 where it is not in the game's list this frame)
		const float game_radius = g_track_index[t] < MAX_GAME_LIGHTS ? G[FIRST_LIGHT_ROW + g_track_index[t] * LIGHT_ROWS].w : 0.0;
		GlobalsOut.Store4(i * 32 + 16, asuint(picked ? float4(GlowColour(g_track_colour[t].rgb) * g_track_shown[t], game_radius) : float4(0.0, 0.0, 0.0, 0.0)));
		// Its shadows, and how far it moved
		GlobalsOut.Store4(SHADOW_BASE + i * 32, picked ? g_track_shadow_a[t] : uint4(0, 0, 0, 0));
		// (with its block in the mod's copy of the shadows: our place t)
		GlobalsOut.Store4(SHADOW_BASE + i * 32 + 16, picked ? uint4(g_track_shadow_b[t].xyz, (g_track_shadow_b[t].w & 0x00FFFFFFu) | (t << 24)) : uint4(0, 0, 0, 0));
		GlobalsOut.Store4(MOTION_BASE + i * 16, asuint(float4(picked ? g_track_motion[t] : 0.0, 0.0)));
	}
}

// The mod's copy of the lights' shadows (u0, the size of 8 x 8 blocks), after CSPickLights: each of our lights that has
// shadows in the game's atlas this frame (bit 0 and 3 of its b.w) gets its six places copied into its tiles, whatever
// their size in the atlas; the others' tiles stay as they are. A face without a place: nothing in the way.
[numthreads(8, 8, 1)]
void CSCacheShadows(uint3 id : SV_DispatchThreadID)
{
	const uint2 block = id.xy / uint2(3 * CACHE_TILE, 2 * CACHE_TILE);
	const uint2 within = id.xy % uint2(3 * CACHE_TILE, 2 * CACHE_TILE);
	const uint slot = min(block.y * CACHE_ACROSS + block.x, CACHED_TRACKED - 1);
	const uint4 a = GlobalsOut.Load4(TRACK_SHADOW_BASE + slot * 32), b = GlobalsOut.Load4(TRACK_SHADOW_BASE + slot * 32 + 16);
	if (block.x >= uint(CACHE_ACROSS) || block.y >= CACHED_TRACKED / CACHE_ACROSS || (b.w & 9) != 9)
		return;
	const uint face = (within.y / CACHE_TILE) * 3 + within.x / CACHE_TILE;
	const uint record = face == 0 ? a.x : face == 1 ? a.y : face == 2 ? a.z : face == 3 ? a.w : face == 4 ? b.x : b.y;
	const float size = ((record >> 20) & 0x3FF) * 4.0;
	float stored = CACHE_NONE;
	if (size > 0.0 && (record >> 30) == 0 && PointShadow.y > 0.0)
	{
		const float2 corner = float2((record & 0x3FF) * 4.0, ((record >> 10) & 0x3FF) * 4.0);
		const int2 low = int2(corner), high = int2(corner + size) - 1;
		const float2 in_face = (float2(within % CACHE_TILE) + 0.5) / CACHE_TILE;
		// The nearest of four points under this texel: the game's places are up to four times finer, and one point
		// alone lost thin things (a grate's bars) in some frames
		[unroll] for (uint k = 0; k < 4; ++k)
		{
			const float2 at = corner + (in_face + (float2(k & 1, k >> 1) - 0.5) * (0.5 / CACHE_TILE)) * size;
			stored = min(stored, PointShadowTex.Load(int3(clamp(int2(at), low, high), 0)));
		}
	}
	Output[id.xy] = float4(stored, 0.0, 0.0, 0.0);
}

// Dust near the camera, motes that catch the sun: at most one in each DUST_CELL cell, found by walking the cells the
// view ray passes (3D DDA) from DUST_NEAR to Dust.z metres or what the pixel shows. The grid drifts with a slow
// current; each mote wanders in its cell and twinkles. A mote is a few millimetres across: near, it covers pixels;
// further, it gives the pixel its share. Lit where the sun reaches it (cascades, terrain shadows), brightest toward the
// sun, and by the fires picked for it. (Bigger motes looked like snow; much fainter and sparser ones hardly showed.)
// Cost: 3 to 5 ms in 0.2, as every pixel walks its cells. So: a pass of its own (CSDust, not run with Dust at 0), the
// cell's numbers from one integer hash, the ray's distance to the mote's reach tested before its wander is worked out,
// the clumps' noise only for a mote the ray meets, the light once after the walk, and only to Dust.z metres.
static const float DUST_CELL = 0.3, DUST_NEAR = 0.25;
static const uint DUST_MAX_CELLS = 80;
static const float DUST_MOST = 0.65;
static const float DUST_WANDER = 0.13 * 1.733 * DUST_CELL; // (0.13 of a cell each way at most, along all three axes)

// Three random numbers of 32 bits from a cell (pcg3d, Jarzynski and Olano 2020)
uint3 DustHash(uint3 v)
{
	v = v * 1664525u + 1013904223u;
	v.x += v.y * v.z;
	v.y += v.z * v.x;
	v.z += v.x * v.y;
	v ^= v >> 16u;
	v.x += v.y * v.z;
	v.y += v.z * v.x;
	v.z += v.x * v.y;
	return v;
}
static const float DUST_SUN = 1.0, DUST_FIRE = 0.5, DUST_MOONLIGHT = 0.5;

// In the wind, not all motes go alike: each layer of cells (DUST_CELL high) drifts at its own speed, 0.55 to 1.45 times
// the wind's, and its own way, up to 25 degrees off it, so motes a hand apart in height pass each other, and the ones in
// a shaft no longer move as one sheet. The wind's drift (Wind.zw, summed by the add-on) turned and scaled for the layer,
// as an offset from the common drift: still air (indoors, Wind.zw not moving) leaves them where they are. Each layer's
// numbers fixed: changed over time, the summed drift times the change would make them jump.
float2 DustLayerShift(int z)
{
	const uint h = DustHash(uint3(asuint(z), 0x9E3779B9u, 0x85EBCA6Bu)).x;
	const float speed = 0.55 + 0.9 * (h & 0xFFFF) * (1.0 / 65536.0);
	float s, c;
	sincos(((h >> 16) * (1.0 / 65536.0) - 0.5) * 0.873, s, c); // (up to 25 degrees each way)
	const float2 w = Wind.zw;
	return float2(w.x * c - w.y * s, w.x * s + w.y * c) * speed - w;
}

float3 DustMotes(float3 dir, float scene_distance, float pixel_angle)
{
	const float far = min(Dust.z, scene_distance - 0.05);
	// (no early return: the compiler then warned of uninitialized values)
	const uint cells = Dust.x > 0.0 && far > DUST_NEAR ? DUST_MAX_CELLS : 0;
	const float time = Lights.w;
	const float3 drift = float3(0.045, 0.03, -0.012) * time + float3(Wind.zw, 0.0); // (a slow current, and the wind in the open)
	const float3 step = sign(dir);
	const float3 inv = 1.0 / (abs(dir) > 1e-6 ? dir : 1e-6);
	// The camera in the drifting grid, which is shifted again for each layer (DustLayerShift): the walk takes the x and
	// y of the cells again where it steps into another layer
	const float3 start_world = CameraPos.xyz - drift + dir * DUST_NEAR;
	int3 cell = int3(floor(start_world / DUST_CELL));
	float3 shift = drift + float3(DustLayerShift(cell.z), 0.0);
	float3 origin = CameraPos.xyz - shift;
	cell.xy = int2(floor((origin.xy + dir.xy * DUST_NEAR) / DUST_CELL));
	float3 next = ((cell + (step > 0.0 ? 1.0 : 0.0)) * DUST_CELL - origin) * inv; // ray distance to each next boundary
	const float3 delta = abs(DUST_CELL * inv);
	// In the wind each mote also flutters on its own, faster than its slow wander in still air (Dust.w: the dust's wind
	// speed, m/s); the two blended by how strong, not one sped up (a changed rate times the clock would jump)
	const float flutter = saturate(Dust.w / 0.25);
	const float forward = pow(saturate(dot(dir, normalize(SunDir.xyz)) * 0.5 + 0.5), 6.0);
	const float sun_strength = DUST_SUN * (0.06 + forward) * (Dust.y > 0.5 ? DUST_MOONLIGHT : 1.0);
	float seen = 0.0;          // the motes' share of the pixel, summed
	float3 seen_at = 0.0;      // where they are, weighted by it
	[loop] for (uint i = 0; i < cells; ++i)
	{
		const float3 c3 = float3(cell);
		// The cell's numbers: whether it can have a mote (DUST_MOST of the cells at most, the clumps' noise below says
		// which), where in it the mote sits, how it wanders and twinkles, how big it is
		const uint3 h = DustHash(asuint(cell));
		const float chance = (h.x & 0xFFFF) * (1.0 / 65536.0);
		const float3 r = float3(h.x >> 16, h.y & 0xFFFF, h.y >> 16) * (1.0 / 65536.0);
		const float3 place = (c3 + 0.5 + (r - 0.5) * 0.5) * DUST_CELL;
		const float3 place_rel = place - origin;
		const float place_along = dot(place_rel, dir);
		// (the ray far from anywhere the mote can wander to: most cells end here)
		[branch] if (chance < DUST_MOST && length(place_rel - dir * place_along) < DUST_WANDER + max(0.0015, (place_along + DUST_WANDER) * pixel_angle * 1.5))
		{
			const float phase = (h.z & 0xFFFF) * (6.2832 / 65536.0);
			const float3 wander = 0.13 * lerp(sin(time * float3(0.31, 0.27, 0.23) * (0.6 + r) + phase + float3(0.0, 2.1, 4.2)),
				sin(time * float3(1.7, 1.3, 2.1) * (0.6 + r.zxy) + phase * 2.0 + float3(1.0, 3.1, 5.2)), flutter);
			const float3 centre = place + wander * DUST_CELL;
			const float3 rel = centre - origin;
			const float along = dot(rel, dir);
			const float radius = 0.0005 + 0.001 * (h.z >> 16) * (1.0 / 65536.0);
			// (at least a pixel and a half across: smaller, a mote drifting between pixel centres sparkled)
			const float footprint = along * pixel_angle * 1.5;
			const float reach = max(radius, footprint);
			const float off = length(rel - dir * along);
			[branch] if (along > DUST_NEAR && along < far && off < reach)
			{
				// Clumps: more motes in some places than others (a slow noise over a few metres)
				const float density = saturate(ValueNoise(c3 * (DUST_CELL / 2.5) + time * 0.02) * 1.6 - 0.35) * DUST_MOST;
				if (chance < density)
				{
					const float s2 = saturate(1.0 - off / reach);
					// (the share of the pixel it covers, the same summed over the pixels it is spread over: four times
					// as much where it is far smaller than its reach, as the cone has a third of its peak on average)
					const float shrink = (radius * radius) / (reach * reach);
					const float cover = saturate(shrink * (4.0 - 3.0 * shrink) * s2);
					const float twinkle = 0.55 + 0.45 * sin(time * (1.5 + 3.0 * r.x) + phase * 3.0);
					const float fade = saturate((along - DUST_NEAR) * 4.0) * saturate((far - along) * 1.5);
					const float share = cover * twinkle * fade;
					seen += share;
					seen_at += (centre + shift) * share;
				}
			}
		}
		if (min(next.x, min(next.y, next.z)) > far)
			break;
		if (next.x <= next.y && next.x <= next.z)
		{
			cell.x += int(step.x);
			next.x += delta.x;
		}
		else if (next.y <= next.z)
		{
			cell.y += int(step.y);
			next.y += delta.y;
		}
		else
		{
			// Into another layer: its own shift, so the x and y of the cells over again from where the ray is
			const float t = next.z;
			cell.z += int(step.z);
			next.z += delta.z;
			shift = drift + float3(DustLayerShift(cell.z), 0.0);
			origin = CameraPos.xyz - shift;
			cell.xy = int2(floor((origin.xy + dir.xy * t) / DUST_CELL));
			next.xy = ((cell.xy + (step.xy > 0.0 ? 1.0 : 0.0)) * DUST_CELL - origin.xy) * inv.xy;
		}
	}
	// Their light, once: the sun where they are, and the fires near them
	float3 lit = 0.0;
	if (seen > 0.0)
	{
		const float3 world = seen_at / seen;
		lit = SunlitPoint(world) * TerrainVisibility(world) * sun_strength * SunColor.rgb;
		if (Lights.x > 0.5)
		{
			[loop] for (uint j = 0; j < PICKED_LIGHTS; ++j)
			{
				const float4 light = asfloat(GlobalsOut.Load4(j * 32));
				if (light.w <= 0.0)
					break;
				const float3 to_light = light.xyz - world;
				const float d_sq = dot(to_light, to_light);
				const float near_fire = max(1.0 / max(d_sq, 0.04) - 1.0 / (light.w * light.w), 0.0);
				if (near_fire > 0.0)
				{
					const float toward = pow(saturate(dot(dir, to_light * rsqrt(max(d_sq, 1e-6))) * 0.5 + 0.5), 4.0);
					lit += asfloat(GlobalsOut.Load3(j * 32 + 16)) * near_fire * (0.1 + toward) * DUST_FIRE * Lights.y;
				}
			}
		}
	}
	return lit * seen * Dust.x;
}

// Haze scatters light mostly forward: looking toward the sun the sunlit air is several times brighter than across, and
// the air in shadow next to it is no brighter, so the shafts between trees in front of a low sun stand out the most.
// The game's haze colours (toward the sun, across, away) give only some of that. So near the sun (or the moon, the light
// the shadows are of) the sunlit haze gets light added on top, (this - 1) x the extra sunlit haze, over the scene and
// the sky alike, and what the shadows take out of the game's haze is raised by this (within Haze.y as before), so the
// shafts gain contrast. 1 + Haze.z * 2 straight at it, about 1 + Haze.z at 15 degrees, a tenth of that at 30. Haze.z
// is already scaled by how strong the sun is (none under a heavy sky, where the sun is a pale patch).
// First tried: raising how far a pixel goes toward the haze colour (1 + 3 x Haze.z, wider, x2 at 30 degrees; then this
// narrower one): toward the sun the scene went flat and milky up to the haze colour, denser haze rather than bright
// haze, and under a heavy sky it only washed the picture out. Added light keeps what is behind it and goes past the
// haze colour, as air lit straight through does.
float SunGlow(float3 view_dir)
{
	const float toward = saturate(dot(view_dir, normalize(SunDir.xyz)));
	const float t2 = toward * toward, t4 = t2 * t2, t8 = t4 * t4;
	return 1.0 + Haze.z * 2.0 * t8 * t8;
}

// Pass 2, full resolution, into the game's HDR image: the 3x3 half resolution neighbours, weighted by how close their
// view distance is to this pixel's (so the light does not bleed across edges), which also smooths the noise of the
// jittered steps
[numthreads(8, 8, 1)]
void CSComposite(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= uint2(OutputRect.zw)))
		return;
	const uint2 pixel = id.xy + uint2(OutputRect.xy); // in the game's image
	const float2 uv = (id.xy + 0.5) / OutputRect.zw;
	const float distance = ViewDistance(uv);

	// The depth is at render resolution, coarser than the image with an upscaler: the light is worked out for each of
	// the four depth texels around the pixel and blended bilinearly (the nearest alone drew leaves in blocks)
	const float2 depth_texel = DepthRect.xy + uv * DepthRect.zw - 0.5;
	const int2 depth_base = int2(floor(depth_texel));
	const float2 depth_f = depth_texel - depth_base;
	float corner_distance[4], corner_weight[4];
	[unroll] for (int corner_a = 0; corner_a < 4; ++corner_a)
	{
		const int2 t = clamp(depth_base + int2(corner_a & 1, corner_a >> 1), int2(0, 0), int2(InputSize.xy) - 1);
		const float d = DepthTex.Load(int3(t, 0));
		const float2 t_uv = (t + 0.5 - DepthRect.xy) / DepthRect.zw;
		corner_distance[corner_a] = d <= 0.0 ? SKY_DISTANCE : length(RelativePosition(t_uv, d));
		corner_weight[corner_a] = ((corner_a & 1) ? depth_f.x : 1.0 - depth_f.x) * ((corner_a >> 1) ? depth_f.y : 1.0 - depth_f.y);
	}

	const int2 centre = int2(uv * OutputSize.zw);
	float3 corner_sum[4] = { (float3)0, (float3)0, (float3)0, (float3)0 }; // light, light_lit, weight
	// The range of the neighbours at about this pixel's distance, for the blend over frames below (all nine would let the
	// light of something in front through: a dark outline trailing a character who moves with the camera)
	float2 near_low = 1e9, near_high = -1e9, all_low = 1e9, all_high = -1e9;
	float2 near_sum = 0.0, near_sum2 = 0.0; // and their mean and spread
	float near_count = 0.0;
	float2 edge_low = 1e9, edge_high = -1e9, edge_sum = 0.0, edge_sum2 = 0.0; // both sides of edges, for a still view
	float edge_count = 0.0;
	[unroll] for (int y = -1; y <= 1; ++y)
	{
		[unroll] for (int x = -1; x <= 1; ++x)
		{
			const int2 p = clamp(centre + int2(x, y), int2(0, 0), int2(OutputSize.zw) - 1);
			const Layers s = UnpackLayers(ScatterTex.Load(int3(p, 0)));
			const float boost = (x == 0 && y == 0) ? 2.0 : 1.0;
			// Each depth texel around the pixel takes this neighbour's haze at its own distance, weighted by how far that
			// lies outside what the neighbour's ray saw (see Layers: an edge texel holds both sides)
			[unroll] for (int corner_b = 0; corner_b < 4; ++corner_b)
			{
				const float dc = corner_distance[corner_b];
				float gap;
				const float2 v = HazeAt(s, dc, gap);
				const float wk = exp(-gap / (0.05 * dc + 0.5));
				corner_sum[corner_b] += float3(v, 1.0) * wk * boost;
				all_low = min(all_low, v);
				all_high = max(all_high, v);
				// At an edge (a rope, a tower against the sky) the four depth texels are of both sides, and so is the
				// range: the light then evens out over frames as DLSS moves its samples, instead of keeping the depth's steps
				if (wk > 0.3)
				{
					near_low = min(near_low, v);
					near_high = max(near_high, v);
					near_sum += v;
					near_sum2 += v * v;
					near_count += 1.0;
					// A neighbour that sees an edge (both layers) gives both sides to the range: the depth texels around the
					// pixel, jittered by DLSS, are all of one side one frame and of the other the next, and a range of
					// this frame's side alone cut the kept light to it every frame (outlines of leaves against the haze
					// flickered, 0.3.2 test video of 2026-12-08). Only while the view holds still (below): as the camera
					// moves, the far side uncovered behind a branch kept the branch's light, a trail (video of 09:42)
					if (s.far_d > s.near_d * 1.1 + 1.0)
					{
						edge_low = min(edge_low, min(s.near_haze, s.far_haze));
						edge_high = max(edge_high, max(s.near_haze, s.far_haze));
						edge_sum += s.near_haze + s.far_haze;
						edge_sum2 += s.near_haze * s.near_haze + s.far_haze * s.far_haze;
						edge_count += 2.0;
					}
				}
			}
		}
	}
	float light = 0.0, light_lit = 0.0;
	[unroll] for (int corner_c = 0; corner_c < 4; ++corner_c)
	{
		const float3 c = corner_sum[corner_c].z > 1e-4 ? corner_sum[corner_c] / corner_sum[corner_c].z : float3(0.0, 0.0, 1.0);
		light += c.x * corner_weight[corner_c];
		light_lit += c.y * corner_weight[corner_c];
	}
	// (the medium only scatters: what does not get through is the haze along the ray)
	const float transmittance = 1.0 - light_lit;

	// The neighbours are chosen by the depth, coarser than the image and jittered by DLSS: at edges that flickers in
	// blocks. So the result is blended over frames at full resolution, like anti-aliasing: last frame's value where
	// this point was, kept within what the neighbours hold now (so nothing old is dragged out from behind things).
	const float depth = SceneDepth(uv);
	if (Frame.y != 0)
	{
		// The range: the neighbours' mean and spread (narrower than their extremes, which change with every jittered frame
		// and made the kept light shimmer), within their extremes
		const float3 rel_now = RelativePosition(uv, depth > 0.0 ? depth : 1e-6);
		float2 prev_uv;
		if (PrevScreen(depth > 0.0 ? CameraPos.xyz + rel_now - PrevCameraPos.xyz : normalize(rel_now) * SKY_DISTANCE, prev_uv) &&
			all(prev_uv > 0.0) && all(prev_uv < 1.0))
		{
			const float moved = length((prev_uv - uv) * OutputRect.zw);
			// Both sides of edges count fully while this point moves less than a pixel (DLSS's jitter), none from two
			const float still = 1.0 - smoothstep(0.5, 2.0, moved);
			const float count = near_count + edge_count * still;
			const bool any_near = count > 0.0;
			const float2 mean = any_near ? (near_sum + edge_sum * still) / count : 0.0;
			const float2 spread = any_near ? sqrt(max((near_sum2 + edge_sum2 * still) / count - mean * mean, 0.0)) : 0.0;
			const bool any_edge = still > 0.0 && edge_count > 0.0;
			const float2 range_low = any_edge ? min(near_low, edge_low) : near_low;
			const float2 range_high = any_edge ? max(near_high, edge_high) : near_high;
			const float2 low = any_near ? max(range_low, mean - 1.5 * spread) : all_low;
			const float2 high = any_near ? min(range_high, mean + 1.5 * spread) : all_high;
			// Bilinear by hand
			const float2 texel = OutputRect.xy + prev_uv * OutputRect.zw - 0.5;
			const int2 base = int2(floor(texel));
			const float2 f = texel - base;
			const int2 last = int2(OutputSize.xy) - 1;
			const float2 h00 = AccumTex.Load(int3(clamp(base, 0, last), 0));
			const float2 h10 = AccumTex.Load(int3(clamp(base + int2(1, 0), 0, last), 0));
			const float2 h01 = AccumTex.Load(int3(clamp(base + int2(0, 1), 0, last), 0));
			const float2 h11 = AccumTex.Load(int3(clamp(base + int2(1, 1), 0, last), 0));
			const float2 history = clamp(lerp(lerp(h00, h10, f.x), lerp(h01, h11, f.x), f.y), low, high);
			// Kept longer while the view holds still: the depth DLSS jitters every frame then evens out instead of shimmering
			const float2 blended = lerp(float2(light, light_lit), history, lerp(0.97, 0.85, saturate(moved * 0.5)));
			light = blended.x;
			light_lit = blended.y;
		}
	}
	AccumOut[pixel] = float2(light, light_lit);

	const float3 view_dir = normalize(RelativePosition(uv, depth > 0.0 ? depth : 1e-6));
	const float3 haze = HazeColorToward(view_dir);
	float3 glow = 0.0;
	if (Lights.x > 0.5)
	{
		float3 glow_low, glow_high;
		float2 glow_seen;
		float glow_at;
		float3 glow_moved;
		// (interleaved gradient noise, moved on by the golden ratio every frame)
		const float jitter = frac(frac(dot(float2(pixel), float2(0.06711056, 0.00583715))) * 52.9829189 + (Frame.x % 64) * 0.618034);
		glow = PointLightGlow(view_dir, float4(corner_distance[0], corner_distance[1], corner_distance[2], corner_distance[3]),
			float4(corner_weight[0], corner_weight[1], corner_weight[2], corner_weight[3]), jitter, uv * float2(OutputSize.zw) - 0.5,
			glow_low, glow_high, glow_seen, glow_at, glow_moved);
		// Blended over frames like the light: at an edge in front of a fire the range is wide and last frame's glow is
		// kept, so the edge evens out as DLSS moves its samples; elsewhere the range keeps nothing old (a carried fire
		// leaves no trail)
		if (Frame.y != 0 && any(glow_high > glow_low))
		{
			// Where it was last frame: at the light, not on what is behind it (the shafts shook as the camera turned),
			// and moving with the light (else a carried torch's glow trailed)
			const float3 rel_now = glow_at > 0.0 ? view_dir * glow_at - glow_moved : RelativePosition(uv, depth > 0.0 ? depth : 1e-6);
			float2 prev_uv;
			if (PrevScreen(glow_at > 0.0 || depth > 0.0 ? CameraPos.xyz + rel_now - PrevCameraPos.xyz : normalize(rel_now) * SKY_DISTANCE, prev_uv) &&
				all(prev_uv > 0.0) && all(prev_uv < 1.0))
			{
				const float2 texel = OutputRect.xy + prev_uv * OutputRect.zw - 0.5;
				const int2 base = int2(floor(texel));
				const float2 f = texel - base;
				const int2 last = int2(OutputSize.xy) - 1;
				const float3 h00 = GlowTex.Load(int3(clamp(base, 0, last), 0));
				const float3 h10 = GlowTex.Load(int3(clamp(base + int2(1, 0), 0, last), 0));
				const float3 h01 = GlowTex.Load(int3(clamp(base + int2(0, 1), 0, last), 0));
				const float3 h11 = GlowTex.Load(int3(clamp(base + int2(1, 1), 0, last), 0));
				const float3 history = clamp(lerp(lerp(h00, h10, f.x), lerp(h01, h11, f.x), f.y), glow_low, glow_high);
				const float moved = length((prev_uv - uv) * OutputRect.zw);
				// Last frame's glow that only the room for thin shadows keeps (darker or brighter than anything this
				// frame's points saw) goes several times faster once it is deep in that room: it is the shadow of
				// something that has moved away (a character by a fire, whatever a carried torch passes), which stayed
				// in the glow as a trail for a second
				static const float3 LUMA = float3(0.3, 0.59, 0.11);
				static const float KEEP_BEYOND = 0.6;
				const float bright = dot(history, LUMA);
				const float room_low = glow_seen.x - dot(glow_low, LUMA), room_high = dot(glow_high, LUMA) - glow_seen.y;
				const float beyond = max(room_low > 1e-6 ? (glow_seen.x - bright) / room_low : 0.0,
					room_high > 1e-6 ? (bright - glow_seen.y) / room_high : 0.0);
				const float keep = lerp(lerp(0.95, 0.82, saturate(moved * 0.5)), KEEP_BEYOND, smoothstep(0.5, 1.0, beyond));
				glow = lerp(glow, history, keep);
			}
		}
	}
	GlowOut[pixel] = glow;
	const float4 color = Output[pixel];
	// Extra haze where the sun reaches, as fog does it: what is darker than the haze goes toward its colour, what is
	// brighter (the sky around the sun) stays as it is, so far hills and the sky behind them meet in the same haze;
	// toward the sun, light added on top of that (SunGlow)
	const float sun_glow = SunGlow(view_dir);
	const float amount = saturate(light * Fog.w);
	const float3 haze_lit = SunlitHazeColor(haze);
	const float3 sun_bright = haze_lit * amount * (sun_glow - 1.0);                 // the light added toward the sun
	const float3 shadowed = max(light_lit - light, 0.0) * haze * Haze.x * sun_glow; // the game's haze that is in shadow
	if (March.w > 3.5)
	{
		// What the rays of the fires' shadows hit (CSRayShadows casts them from the camera for this view): each thing in
		// the game's scene in a colour of its own, each of its triangles a little lighter or darker (a coarser model far
		// away shows as larger patches), nearer brighter; nothing hit, or no scene, dark grey. Every eighth line blue
		// where the rays used the game's second scene (the one without the ground).
		const uint4 r = RayShadowTex.Load(int3(clamp(centre, int2(0, 0), int2(OutputSize.zw) - 1), 0));
		float3 shown = 0.03;
		if (Rays.x > 0.5 && r.y != 0)
		{
			const float3 hue = frac(float3(r.y * 0.6180339, r.y * 0.4142136, r.y * 0.7320508)) * 0.8 + 0.2;
			const float triangle_shade = 0.6 + 0.4 * frac(r.z * 0.6180339);
			shown = hue * triangle_shade * (0.25 + 0.75 / (1.0 + asfloat(r.x) * 0.05));
		}
		if (Rays.x > 0.5 && (r.w & 1) != 0 && (pixel.y % 8) == 0)
			shown = float3(0.1, 0.3, 1.0);
		Output[pixel] = float4(shown, color.a);
		return;
	}
	if (March.w > 2.5)
	{
		// The game's shadow atlas of its point lights over the left of the image, as tall as it (nearer to the light is
		// brighter; dark blue where nothing was drawn), the places of the picked lights framed in a colour each
		// (with the mod's own copy of the shadows in use, that copy instead, half as wide again: a block of 3 x 2
		// tiles for each of our lights, the picked ones' framed)
		const bool copy = PointShadow.x > 1.5;
		const float2 shown_size = copy ? float2(3, 2) * (CACHE_TILE * CACHE_ACROSS) : PointShadow.y;
		const float side = OutputRect.w;
		if (PointShadow.x < 0.5)
			return;
		if (float(id.x) >= side * shown_size.x / shown_size.y)
		{
			// Beside it, the scene tinted where the picked light with shadows that lights it most leaves it in shadow: blue
			// with the light's shadows in the atlas, magenta with a cube shadow map, yellow with shadows kept from an
			// earlier frame (the light not in the game's list this one): to be compared with the game's own lighting
			if (Lights.x < 0.5 || depth <= 0.0)
				return;
			const float3 world = CameraPos.xyz + RelativePosition(uv, depth);
			float lit = 1.0, most = 0.0;
			float3 tint = float3(0.1, 0.25, 1.0);
			[loop] for (uint j = 0; j < PICKED_LIGHTS; ++j)
			{
				const float4 light = asfloat(GlobalsOut.Load4(j * 32));
				if (light.w <= 0.0)
					break;
				const uint4 a = GlobalsOut.Load4(SHADOW_BASE + j * 32), b = GlobalsOut.Load4(SHADOW_BASE + j * 32 + 16);
				const float d_sq = dot(world - light.xyz, world - light.xyz);
				const float reach = dot(asfloat(GlobalsOut.Load3(j * 32 + 16)), float3(0.3, 0.59, 0.11)) * max(1.0 / max(d_sq, 0.01) - 1.0 / (light.w * light.w), 0.0);
				if ((b.w & 11) == 0 || reach <= most)
					continue;
				most = reach;
				lit = PointShadowAt(world, ShadowLight(j, light), a, b);
				tint = (b.w & 4) != 0 ? float3(1.0, 0.9, 0.1) : (b.w & 2) != 0 ? float3(1.0, 0.15, 0.9) : float3(0.1, 0.25, 1.0);
			}
			Output[pixel] = float4(color.rgb * lerp(tint, 1.0, lit), color.a);
			return;
		}
		const float2 at = (id.xy + 0.5) / side * shown_size.y; // in the atlas's texels
		const float v = PointShadowTex.Load(int3(min(int2(at), int2(shown_size) - 1), 0));
		// (the distance to the nearest thing in the light's radii: nearer is brighter)
		float3 shown = (v <= 0.0 || v >= 0.9999) ? float3(0.0, 0.0, 0.15) : saturate(1.0 - v);
		bool in_use = !copy; // (of the copy, only the blocks of lights that glow now hold anything current)
		if (Lights.x > 0.5)
		{
			const float edge = 1.5 * shown_size.y / side; // two pixels of the image
			[loop] for (uint i = 0; i < PICKED_LIGHTS; ++i)
			{
				if (asfloat(GlobalsOut.Load(i * 32 + 12)) <= 0.0)
					break;
				const uint4 a = GlobalsOut.Load4(SHADOW_BASE + i * 32), b = GlobalsOut.Load4(SHADOW_BASE + i * 32 + 16);
				const float3 hue = saturate(abs(frac(i * 0.618 + float3(0.0, 0.667, 0.333)) * 6.0 - 3.0) - 1.0);
				if (b.w == 0)
					continue;
				if (copy)
				{
					// (yellow: the game gave no shadows for it this frame, the copy goes on as it was)
					// (framed white: copied this frame; yellow: the game gives no shadows for it now, the copy stays as
					// it was; orange: not in the game's list, but its places in the atlas are still copied)
					const float2 low = float2(CacheCorner(b.w >> 24, 0)), high = low + float2(3, 2) * CACHE_TILE;
					if ((b.w & 8) != 0 && all(at >= low) && all(at < high))
					{
						in_use = true;
						if (any(at < low + edge || at >= high - edge))
							shown = (b.w & 4) == 0 ? float3(1.0, 1.0, 1.0) : (b.w & 1) != 0 ? float3(1.0, 0.45, 0.0) : float3(1.0, 0.9, 0.1);
					}
					continue;
				}
				[unroll] for (uint f = 0; f < 6; ++f)
				{
					const uint p = f == 0 ? a.x : f == 1 ? a.y : f == 2 ? a.z : f == 3 ? a.w : f == 4 ? b.x : b.y;
					const float size = ((p >> 20) & 0x3FF) * 4.0;
					if (size <= 0.0)
						continue;
					const float2 low = float2((p & 0x3FF) * 4.0, ((p >> 10) & 0x3FF) * 4.0);
					const float2 high = low + size;
					if (all(at >= low) && all(at < high) && any(at < low + edge || at >= high - edge))
						shown = hue;
				}
			}
		}
		shown *= in_use ? 1.0 : 0.15;
		Output[pixel] = float4(shown, color.a);
		return;
	}
	if (March.w > 1.5)
	{
		// The cascades: what each point is in, green nearest, then yellow, orange, red; blue in none (counted as sunlit)
		// (No array of the colours indexed in the loop: compiled into the game's shaders that way, it crashed the game at
		// start, the driver turning it into GPU code most likely; the cascade is picked as RayVisibility picks it.)
		const float3 world = CameraPos.xyz + RelativePosition(uv, depth > 0.0 ? depth : 1e-6);
		int found = -1;
		[unroll] for (int c = 0; c < 4; ++c)
			if (found < 0 && InCascade(c, CascadePosition(c, world)))
				found = c;
		const float3 tint = found == 0 ? float3(0.1, 1.0, 0.1) : found == 1 ? float3(1.0, 1.0, 0.1) :
			found == 2 ? float3(1.0, 0.5, 0.05) : found == 3 ? float3(1.0, 0.1, 0.1) : float3(0.2, 0.4, 1.0);
		Output[pixel] = float4(tint * (0.05 + dot(color.rgb, float3(0.3, 0.59, 0.11))), color.a);
		return;
	}
	if (March.w > 0.5)
	{
		// The light alone: extra haze, and the shadows taken out of the game's haze in red
		Output[pixel] = float4(haze_lit * amount + sun_bright + glow + float3(dot(shadowed, 0.333), 0.0, 0.0), color.a);
		return;
	}
	const float3 behind = March.z > 0.5 ? color.rgb * transmittance : color.rgb;
	// The shadows never take out more than Haze.y of a pixel: the game's haze is only part of what it shows
	const float3 shaded = max(behind - shadowed, behind * (1.0 - Haze.y));
	Output[pixel] = float4(shaded + max(haze_lit - shaded, 0.0) * amount + sun_bright + glow, color.a);
}

// Pass 3, full resolution, after the composite: the dust's motes added to the game's image (not with Dust at 0, nor
// with the cascades or the shadow atlas shown)
[numthreads(8, 8, 1)]
void CSDust(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= uint2(OutputRect.zw)) || March.w > 1.5)
		return;
	const uint2 pixel = id.xy + uint2(OutputRect.xy);
	const float2 uv = (id.xy + 0.5) / OutputRect.zw;
	const float depth = SceneDepth(uv);
	const float3 view_dir = normalize(RelativePosition(uv, depth > 0.0 ? depth : 1e-6));
	// (one pixel's angle: the motes smaller than that give the pixel their share)
	const float pixel_angle = length(normalize(RelativePosition(uv + float2(1.0 / OutputRect.z, 0.0), depth > 0.0 ? depth : 1e-6)) - view_dir);
	const float3 dust = DustMotes(view_dir, ViewDistance(uv), pixel_angle);
	[branch] if (any(dust > 0.0))
	{
		const float4 color = Output[pixel];
		Output[pixel] = float4(color.rgb + dust, color.a);
	}
}

// The glow of the scene in the haze (Veil.x): air scatters the light of what is behind it a little to the side, mostly
// forward, so in hazy air a bright doorway, a window or the sky over the roofs glows into the air around it, more the
// more air there is in front of it, and the whole picture goes soft with distance. Thick air looks thick by that more
// than by its colour. Done as the light of the scene, blurred wide, put in place of a share of each pixel:
//   - VEIL_LEVELS images from a quarter of the game's image down to a 64th, each from the one before (CSVeilFirst,
//     CSVeilDown), then added up from the coarsest (CSVeilUp, in place), each level a wider blur than the last: the
//     spread falls off slowly, as light in haze does, a bright core with a long soft skirt;
//   - each pixel of the scene is counted by how much air is in front of it (the share of its light the haze scatters,
//     1 - exp(-optical depth) through the light's medium), and only that much: what is near the camera has little air in
//     front of it and spreads no light, so a dark post in front of the sky leaves no dark ring in the sky around it, and
//     a lamp next to the camera no halo (its light has hardly any air to go through);
//   - each pixel gives up that same share (times Veil.x) for the blurred light around it (CSVeilApply): no light is
//     made, it is moved, so the haze does not go milky as an added glow would, and near things stay sharp.
// Done after the composite, so the shafts glow too, and before the dust (motes by the camera are sharp).
static const uint VEIL_LEVELS = 5;
static const float VEIL_WIDE = 0.7;   // how much each level takes of the wider blur below it (the rest its own): the skirt
static const float VEIL_BRIGHTEST = 64.0; // a pixel counts as at most this bright (the sun's disc would spread as a blotch)

// The share of what a pixel shows that the haze in front of it scatters (the light's medium, without the wisps)
float VeilShare(float3 dir, float distance)
{
	const float d = min(distance, SKY_DISTANCE);
	// Optical depth through air thinning out with height: Fog.x d (1 - e^-k) / k, k = rise / Fog.y; under the camera at
	// most as dense as 60 m below it, as in the march
	const float k = max(dir.z * d / Fog.y, -60.0 / Fog.y);
	const float f = abs(k) < 1e-3 ? 1.0 - 0.5 * k : (1.0 - exp(-k)) / k;
	return 1.0 - exp(-Fog.x * d * f);
}

// Level 0, a quarter of the image each way: the scene's light, each pixel times its share, and the share (rgb, a)
[numthreads(8, 8, 1)]
void CSVeilFirst(uint3 id : SV_DispatchThreadID)
{
	uint w, h;
	Output.GetDimensions(w, h);
	if (any(id.xy >= uint2(w, h)))
		return;
	float4 sum = 0.0;
	[unroll] for (uint y = 0; y < 4; ++y)
	{
		[unroll] for (uint x = 0; x < 4; ++x)
		{
			const uint2 q = min(id.xy * 4 + uint2(x, y), uint2(OutputRect.zw) - 1);
			const float2 uv = (q + 0.5) / OutputRect.zw;
			const float depth = SceneDepth(uv);
			const float3 rel = RelativePosition(uv, depth > 0.0 ? depth : 1e-6);
			const float share = VeilShare(normalize(rel), depth > 0.0 ? length(rel) : SKY_DISTANCE);
			// (held within half floats: an infinity in the game's image gave infinity times 0, a NaN, which the levels
			// spread into squares)
			const float3 c = min(max(ScatterTex.Load(int3(q + uint2(OutputRect.xy), 0)).rgb, 0.0), 65504.0);
			const float bright = dot(c, float3(0.3, 0.59, 0.11));
			sum += float4(c * (bright > VEIL_BRIGHTEST ? VEIL_BRIGHTEST / bright : 1.0), 1.0) * share;
		}
	}
	Output[id.xy] = sum / 16.0;
}

// The next level, half as wide: a 4 x 4 tent of the level above (ScatterTex)
[numthreads(8, 8, 1)]
void CSVeilDown(uint3 id : SV_DispatchThreadID)
{
	uint w, h, iw, ih;
	Output.GetDimensions(w, h);
	ScatterTex.GetDimensions(iw, ih);
	if (any(id.xy >= uint2(w, h)))
		return;
	static const float WEIGHT[4] = { 1.0, 3.0, 3.0, 1.0 };
	float4 sum = 0.0;
	[unroll] for (int y = 0; y < 4; ++y)
	{
		[unroll] for (int x = 0; x < 4; ++x)
		{
			const int2 q = clamp(int2(id.xy) * 2 - 1 + int2(x, y), int2(0, 0), int2(iw, ih) - 1);
			sum += ScatterTex.Load(int3(q, 0)) * (WEIGHT[x] * WEIGHT[y]);
		}
	}
	Output[id.xy] = sum / 64.0;
}

// Bilinear by hand (no sampler in the layout), clamped to the image
float4 VeilBilinear(float2 texel, int2 size)
{
	const float2 at = texel - 0.5;
	const int2 base = int2(floor(at));
	const float2 f = at - base;
	const float4 a = ScatterTex.Load(int3(clamp(base, 0, size - 1), 0));
	const float4 b = ScatterTex.Load(int3(clamp(base + int2(1, 0), 0, size - 1), 0));
	const float4 c = ScatterTex.Load(int3(clamp(base + int2(0, 1), 0, size - 1), 0));
	const float4 d = ScatterTex.Load(int3(clamp(base + int2(1, 1), 0, size - 1), 0));
	return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

// A level gets the wider blur of the level below it (ScatterTex, already added up), a 3 x 3 tent of it, in place
[numthreads(8, 8, 1)]
void CSVeilUp(uint3 id : SV_DispatchThreadID)
{
	uint w, h, iw, ih;
	Output.GetDimensions(w, h);
	ScatterTex.GetDimensions(iw, ih);
	if (any(id.xy >= uint2(w, h)))
		return;
	const float2 at = (id.xy + 0.5) * (float2(iw, ih) / float2(w, h));
	float4 wide = 0.0;
	[unroll] for (int y = -1; y <= 1; ++y)
		[unroll] for (int x = -1; x <= 1; ++x)
			wide += VeilBilinear(at + float2(x, y), int2(iw, ih)) * ((x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0));
	Output[id.xy] = lerp(Output[id.xy], wide / 16.0, VEIL_WIDE);
}

// Into the game's image (Output): a share of each pixel, as much as the air in front of it scatters (but no more than
// the light around has to give: the scene around is near), goes to the light around it (level 0, ScatterTex)
[numthreads(8, 8, 1)]
void CSVeilApply(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= uint2(OutputRect.zw)))
		return;
	const uint2 pixel = id.xy + uint2(OutputRect.xy);
	const float2 uv = (id.xy + 0.5) / OutputRect.zw;
	const float depth = SceneDepth(uv);
	const float3 rel = RelativePosition(uv, depth > 0.0 ? depth : 1e-6);
	const float share = VeilShare(normalize(rel), depth > 0.0 ? length(rel) : SKY_DISTANCE);
	uint iw, ih;
	ScatterTex.GetDimensions(iw, ih);
	const float4 around = VeilBilinear((id.xy + 0.5) * 0.25, int2(iw, ih));
	const float give = Veil.x * min(share, around.a);
	[branch] if (give > 1e-4)
	{
		const float4 color = Output[pixel];
		Output[pixel] = float4(lerp(color.rgb, around.rgb / max(around.a, 1e-4), give), color.a);
	}
}

// The game's global constants into our buffer: the add-on reads them from there a few frames later, when the GPU is
// done, without touching the game's own buffer or its state (it is read here the way the game's shaders read it)
[numthreads(64, 1, 1)]
void CSCopyGlobals(uint3 id : SV_DispatchThreadID)
{
	if (id.x < 352)
		GlobalsOut.Store4(id.x * 16, asuint(G[id.x]));
}

// ------------------------------------------------------------------------------------------------------------------------
// The fires' shadows by rays (0.3.0), with ray tracing or path tracing on: the game builds a scene of everything for
// its rays every frame (a TLAS, the add-on finds it as it is built), and a ray from a point of the haze toward a fire
// tells whether anything is in between, whatever the game put in its shadow atlas this frame (it gives shadows to some
// fires only, and takes and moves them as the camera turns: the shafts came and went with the angle).
//   - Half resolution (the light's), the first RAY_SLOTS lights each view ray passes through, RAY_SAMPLES points along
//     it within each, spread and weighted as the glow's own shadow points (see PointLightGlow), different each frame.
//   - Per texel and light: 16 bits, the light's place + 1 (8 bits) and the share its shadows leave (8 bits, 255ths), two
//     to a channel of RayShadowOut (0: none). The composite looks its lights up in the four texels around its pixel.
//   - A ray stops RAY_CLEAR short of the light: the fire's own bowl, the hand holding the torch, a lamp's glass.
//   - A fire is not a point: each ray goes to a point of a disc across it (FlameRadius, turned toward the ray), different
//     for each point and frame, so the shadows of bars and branches have soft edges as real ones do. Only its bright
//     core: with the whole flame (0.25 m across a brazier's) the shadows of a cage's bars were gone a metre or two
//     out, and grainy.
//   - What the game leaves out of its scene casts nothing: it leaves out small things far from the camera (a brazier
//     some 20 m off is not in it, and comes in nearer), as its own path tracing sees them.
//   - What the game marks as not opaque (leaves) is let through: alpha tested, its holes are not in the scene, and each
//     leaf a ray crossed came back to the shader (in WET WET WET's cover map an AMD driver timed out on that).
// Compiled by DXC (Shader Model 6.5: inline rays) from the game's own dxcompiler.dll; FXC never sees it.
#ifdef __hlsl_dx_compiler
RaytracingAccelerationStructure RayScene0 : register(t9);  // the larger of the game's last two scenes
RaytracingAccelerationStructure RayScene1 : register(t10); // the other (only one of them has the ground in it)
RWTexture2D<uint4> RayShadowOut : register(u4);

static const float RAY_CLEAR = 0.3;

// How large a light's flame's bright core is taken to be (m): with its reach, a brazier's 0.07, a candle's 0.02
float FlameRadius(float reach)
{
	return clamp(reach * 0.012, 0.02, 0.07);
}

// Two random numbers 0..1 from three whole ones (pcg3d), with no pattern across the image: for the points of a flame's
// disc, per texel, frame and light. (Until the fifth ray build they came from the texel's jitter times 7.31 and 3.17:
// that noise is a fine gradient along lines, and folded so it lay over the shadows as stripes.)
float2 RayRandom(uint3 v)
{
	v = v * 1664525u + 1013904223u;
	v.x += v.y * v.z;
	v.y += v.z * v.x;
	v.z += v.x * v.y;
	v ^= v >> 16u;
	v.x += v.y * v.z;
	v.y += v.z * v.x;
	v.z += v.x * v.y;
	return float2(v.xy >> 8) * (1.0 / 16777216.0);
}

groupshared uint g_ray_relative;   // PickRayScene: bit n, scene n missed from the camera; bit n + 2, hit from its 0
groupshared float g_ray_down[32]; // PickRayScene: how far each ray down went (16 per scene)

// How far a ray goes in scene s before it hits something (-1: nothing within max_t). opaque_only: what is not opaque
// is let through; else everything is taken as opaque.
float RaySceneHit(uint s, float3 origin, float3 direction, float max_t, bool opaque_only)
{
	RayDesc ray;
	ray.Origin = origin;
	ray.Direction = direction;
	ray.TMin = 0.0;
	ray.TMax = max_t;
	RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
	const uint flags = opaque_only ? RAY_FLAG_CULL_NON_OPAQUE : RAY_FLAG_FORCE_OPAQUE;
	if (s == 0)
		query.TraceRayInline(RayScene0, flags, 0xFF, ray);
	else
		query.TraceRayInline(RayScene1, flags, 0xFF, ray);
	while (query.Proceed())
	{
	}
	return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? query.CommittedRayT() : -1.0;
}

// Whether anything opaque lies within max_t of the origin along the direction in scene s
bool RayBlocked(uint s, float3 origin, float3 direction, float max_t)
{
	RayDesc ray;
	ray.Origin = origin;
	ray.Direction = direction;
	ray.TMin = 0.02;
	ray.TMax = max_t;
	RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_NON_OPAQUE> query;
	if (s == 0)
		query.TraceRayInline(RayScene0, RAY_FLAG_NONE, 0xFF, ray);
	else
		query.TraceRayInline(RayScene1, RAY_FLAG_NONE, 0xFF, ray);
	while (query.Proceed())
	{
	}
	return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

// Which scene (bit 0), and whether it lies around the camera rather than in the world (bit 1: path tracing may keep it
// near the origin, for precision), as WET WET WET picks it: rays straight down from 30 m above the camera, 8 m apart
// around it, into both scenes; the one with the ground hits lower (the other has only roofs, trees and water there).
// The whole group casts them side by side, one ray a thread, and every thread gets the answer: until 0.3.1 one thread
// cast all 36 one after another while the other 63 waited, in each of some 14 000 groups a frame (as WET WET WET's
// cover map did before 1.2.3). Called by every thread of the group (it waits for the group).
uint PickRayScene(float3 camera, uint index)
{
	const float3 down = float3(0.0, 0.0, -1.0);
	if (index == 0)
		g_ray_relative = 0;
	GroupMemoryBarrierWithGroupSync();
	if (index < 4)
	{
		const uint n = index & 1;
		const bool from_camera = index < 2;
		const float t = RaySceneHit(n, from_camera ? camera : float3(0.0, 0.0, 0.0), down, 60.0, false);
		if (from_camera ? t < 0.0 : t >= 0.0)
			InterlockedOr(g_ray_relative, 1u << index);
	}
	GroupMemoryBarrierWithGroupSync();
	const uint flags = g_ray_relative;
	const bool relative0 = (flags & 5u) == 5u, relative1 = (flags & 10u) == 10u;
	if (index < 32)
	{
		const uint n = index >> 4, k = index & 15;
		const float3 at = float3(camera.xy + (float2(k % 4, k / 4) - 1.5) * 8.0, camera.z + 30.0);
		const bool relative = n == 0 ? relative0 : relative1;
		g_ray_down[index] = RaySceneHit(n, relative ? at - camera : at, down, 60.0, true);
	}
	GroupMemoryBarrierWithGroupSync();
	int lower0 = 0, lower1 = 0;
	[unroll] for (uint k = 0; k < 16; ++k)
	{
		const float t0 = g_ray_down[k], t1 = g_ray_down[16 + k];
		lower0 += t0 >= 0.0 && (t1 < 0.0 || t0 > t1 + 0.1) ? 1 : 0;
		lower1 += t1 >= 0.0 && (t0 < 0.0 || t1 > t0 + 0.1) ? 1 : 0;
	}
	const uint s = lower1 > lower0 ? 1u : 0u;
	return s | ((s == 0 ? relative0 : relative1) ? 2u : 0u);
}

[numthreads(8, 8, 1)]
void CSRayShadows(uint3 id : SV_DispatchThreadID, uint index : SV_GroupIndex)
{
	const uint picked = PickRayScene(CameraPos.xyz, index);
	if (any(id.xy >= OutputSize.zw))
		return;
	const uint scene = picked & 1;
	const float3 origin = (picked & 2) != 0 ? CameraPos.xyz : float3(0.0, 0.0, 0.0); // the world's point at the scene's 0

	const float2 uv = (id.xy + 0.5) / float2(OutputSize.zw);
	const float depth = SceneDepth(uv);
	const float3 far_point = RelativePosition(uv, depth > 0.0 ? depth : 1e-6);
	const float distance = depth > 0.0 ? length(far_point) : SKY_DISTANCE;
	const float3 dir = normalize(far_point);
	const float jitter = frac(frac(dot(float2(id.xy), float2(0.06711056, 0.00583715))) * 52.9829189 + (Frame.x % 64) * 0.618034);

	// The view of what the rays hit (Developer tools): one ray from the camera through the texel, what it hit (its
	// distance, the thing's index + 1 and the triangle's), and the scene used
	[branch] if (March.w > 3.5)
	{
		RayDesc ray;
		ray.Origin = CameraPos.xyz - origin;
		ray.Direction = dir;
		ray.TMin = 0.0;
		ray.TMax = 2000.0;
		RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_NON_OPAQUE> query;
		if (scene == 0)
			query.TraceRayInline(RayScene0, RAY_FLAG_NONE, 0xFF, ray);
		else
			query.TraceRayInline(RayScene1, RAY_FLAG_NONE, 0xFF, ray);
		while (query.Proceed())
		{
		}
		const bool hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
		RayShadowOut[id.xy] = hit ? uint4(asuint(query.CommittedRayT()), query.CommittedInstanceIndex() + 1, query.CommittedPrimitiveIndex(), picked) :
			uint4(0, 0, 0, picked);
		return;
	}

	uint4 result = 0;
	uint used = 0;
	[loop] for (uint i = 0; i < PICKED_LIGHTS && used < RAY_SLOTS; ++i)
	{
		const float4 light = asfloat(GlobalsOut.Load4(i * 32));
		if (light.w <= 0.0)
			break;
		const float3 to = light.xyz - CameraPos.xyz;
		const float tc = dot(to, dir);
		const float h_sq = max(dot(to, to) - tc * tc, 0.0);
		const float r_sq = light.w * light.w;
		if (h_sq >= r_sq)
			continue;
		const float half_chord = sqrt(r_sq - h_sq);
		const float t0 = max(tc - half_chord, 0.0), t1 = min(tc + half_chord, distance);
		if (t1 <= t0)
			continue;
		const float k = sqrt(h_sq + CORE_SQ);
		const float start = atan((t0 - tc) / k), end = atan((t1 - tc) / k);
		const float3 at = ShadowLight(i, light).xyz;
		const float flame = FlameRadius(light.w);
		const float2 random = RayRandom(uint3(id.xy, Frame.x * PICKED_LIGHTS + i));
		float2 around;
		sincos(random.x * 6.2831853, around.y, around.x);
		static const float GOLDEN_COS = -0.7373688, GOLDEN_SIN = 0.6754903; // 2.39996 radians
		float sum = 0.0, total = 0.0;
		[loop] for (uint s = 0; s < RAY_SAMPLES; ++s)
		{
			const float t = tc + k * tan(lerp(start, end, (s + jitter) / RAY_SAMPLES));
			const float off = t - tc;
			const float w = max(1.0 - (h_sq + CORE_SQ + off * off) / (r_sq + CORE_SQ), 0.0);
			const float3 p = CameraPos.xyz + dir * t;
			// A point of the flame's disc, across the way to its middle
			around = float2(around.x * GOLDEN_COS - around.y * GOLDEN_SIN, around.x * GOLDEN_SIN + around.y * GOLDEN_COS);
			const float2 disc = around * sqrt(frac(s * 0.618034 + random.y)) * flame;
			const float3 n = normalize(at - p);
			const float3 side = normalize(cross(n, abs(n.z) < 0.9 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0)));
			const float3 toward = at + side * disc.x + cross(n, side) * disc.y - p;
			const float len = length(toward);
			bool blocked = false; // (HLSL 2018's && does not stop at a false: no ray then, its end would be before its start)
			[branch] if (w > 0.0 && len > RAY_CLEAR + 0.05)
				blocked = RayBlocked(scene, p - origin, toward / len, len - RAY_CLEAR);
			sum += blocked ? 0.0 : w;
			total += w;
		}
		const float seen = total > 1e-6 ? sum / total : 1.0;
		const uint entry = (((i + 1) << 8) | uint(saturate(seen) * 255.0 + 0.5)) << ((used & 1) * 16);
		const uint word = used >> 1;
		result += uint4(word == 0 ? entry : 0, word == 1 ? entry : 0, word == 2 ? entry : 0, word == 3 ? entry : 0);
		++used;
	}
	RayShadowOut[id.xy] = result;
}
#endif
