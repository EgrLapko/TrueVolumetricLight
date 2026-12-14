True Volumetric Light 0.3.3 beta
================================

Volumetric sunlight for The Witcher 3: Wild Hunt next-gen (DirectX 12): shafts of light and shadow in the
game's own fog, worked out from the sun's shadow map, following the game's weather and time of day.


Requirements
------------
- The Witcher 3 next-gen update, DirectX 12 (bin\x64_dx12). DirectX 11 is not supported.
  Made for and tested on the 5.x builds of the game: 5.01 and patch 5.02 (from 0.2.7; with 0.2.6 and earlier on 5.02
  the haze is too thick and blocky and mountains no longer block the sun). The older next-gen 4.04 is not supported: the light
  does not start there (Details says "Waiting for the game's data" and "camera read 0").
- ReShade 6.x WITH FULL ADD-ON SUPPORT (the "add-on" version from reshade.me), installed for witcher3.exe in
  bin\x64_dx12. Tested with ReShade 6.8.0.


Installing
----------
1. Install ReShade with add-on support for bin\x64_dx12\witcher3.exe, DirectX 10/11/12.
2. Extract the archive into the game's folder (The Witcher 3\), or install it with a mod manager, so that you have:
     bin\x64_dx12\TrueVolumetricLight.addon64
     bin\x64_dx12\TrueVolumetricLight\TrueVolumetricLight.hlsl
3. Start the game. Open the ReShade overlay (Home by default): the settings are in the "True Volumetric Light" tab.

Uninstalling: delete TrueVolumetricLight.addon64 and the TrueVolumetricLight folder. The settings are kept in
ReShade.ini under [TrueVolumetricLight]; that section can be deleted too.


Settings
--------
Since 0.2.5 the sliders are in four groups: Air (the fog the light goes through), Sunlight in the haze, Firelight, and
Life in the air (what moves in it).

Volumetric sunlight      On/off. "Toggle key" picks a key to switch it while playing (none by default).
Follow the game's weather  The air the light goes through is the game's own fog (its density, height and
                         colours, which are dark in rain). Off: a clear day's fog, always.
Density                  Multiplies the game's fog. Fog mods that change the game's fog (e.g. Fog Remastered's
                         Density) change it here too, so with a denser fog mod a lower value may look better.
Height                   How high the dense air reaches.
Shadows in the game's haze  How much of the game's haze is taken out where the air is in shadow: the shafts,
                         without the picture getting brighter. Indoors (rooms, caves) this fades out by itself,
                         so the room is not darkened; Details shows it. Indoors is told by the game itself with
                         the optional Companion (see below); without it, it is guessed from the shadows: by the
                         air in view and around the camera, every place counting as outdoors at dusk, and by
                         moonlight for the fire glow. The guess can be wrong (shady streets, rooms with big
                         sunny windows): the Companion is recommended. From 0.2 a place the game calls outdoors
                         where no light reaches the air around (a tavern in Novigrad) counts as indoors too; from
                         0.2.5 only once that lasts 3 s with the sun well up (a deep shade outdoors, a close shot,
                         looking down, dropped the light to its indoor strength for a moment). The Companion's
                         answer is kept in photo mode and while its script is quiet, and where it does run out the
                         light eases into the guess instead of switching in one frame.
Shadows: most of a pixel  A limit on how dark those shadows can make a pixel.
Extra sunlit haze        Haze in the fog's colour added where the sun reaches: brighter shafts.
Extra sunlit haze indoors  The same indoors (0.1.12). 0.05 by default: a little light through windows without
                         hazing the room; 0 takes it out (and any light shining into a dark cave).
Haze kept at midday      The share of the mod's haze (Density and Extra sunlit haze together) that stays with the
                         sun high (0.2.1). Not a haze of its own: it scales the one set above. 0.5 by default keeps
                         half of it at noon (a clear noon stays clear and its colours vivid), 1 keeps all of it
                         (the same all day), 0 clears it at noon. Eased in as the sun climbs from 25 to 42 degrees,
                         so sunrise and sunset keep their shafts; not by moonlight. Rain and fog still follow the
                         game's weather.
Glow through the haze    Hazy air spreads the light of what is behind it (0.2.6): a bright doorway, a window or the
                         sky over the roofs glows into the air around it, and far things go soft, so the town lies
                         in layers, each farther one lighter and softer. The more air in front of something, the
                         more. The light is moved, not added: the haze does not go milky and what is near stays
                         sharp. Follows Density and the weather. 0.4 by default (1 is a lot), 0 turns it off.
Sun's colour in the haze  Air in a shaft is lit by the sun and takes its colour (0.2.6): warm with the sun low,
                         golden at sunset. The game's haze colour is mostly the sky's light (grey-blue under
                         clouds), so up to 0.2.5 the shafts in it looked cold. 0.75 by default; 1 the sun's colour,
                         0 the game's haze colour as before. As bright either way; the shadows still take out the
                         game's own haze in its own colour. Little change under a heavy sky, where the sun is weak.
Glow toward the sun     Haze lights up most when you look toward the sun (or the moon), as real haze does (0.2.5):
                         near it the sunlit haze is brighter and the shadows in it deeper, so shafts between trees
                         in front of a low sun stand out. The light is added on top, so what is behind the haze
                         stays sharp instead of going milky. It grows and shrinks with Extra sunlit haze; nothing
                         under a heavy sky. 0.6 by default, 0 the same whichever way you look.
Soft shaft edges         The sun is a disc, not a point, so a shadow's edge in the air blurs the more the farther it
                         is from what casts it (0.2.6): crisp right under a roof, soft across a square, wide behind
                         a far tower; shafts through a tree's crown fan out softly instead of standing as hard
                         stripes. Higher is as if the sun were wider (1: twenty times). It also smooths the steps
                         of the shadow map's pixels on far shafts. 0.45 by default, 0 every edge sharp as before.
                         Costs next to nothing (no more reads of the shadows than before).
Fire glow in the haze   Fires, torches and lamps light the haze around them in their own colour (0.1.8). The
                         lights come from the game's own list, so a torch in Geralt's hand glows too. 0 turns it
                         off; 0.5 by default. 0.1.9 evens out how bright the fires glow and no longer counts a
                         light twice (a torch could glow two or three times too bright): with settings kept from
                         0.1.8, "Reset to defaults" or 0.5 gives the new look. Up to 0.2.7 the glow flickered
                         around fires, more the higher this slider: it followed every flicker of the game's fire
                         lights, and with more lights in reach than glow at once, the ones at the cut swapped as
                         the camera moved, each switching fully on or off in one frame. From 0.2.8 a fire's glow
                         breathes over a fraction of a second, and a light joining or leaving the glowing ones
                         fades over half a second (from a player's analysis in the comments).
Fire glow indoors        The same indoors: rooms, cellars, caves (0.1.10). 0.25 by default: several braziers in a
                         small room made it very hazy.
                         The two are blended as you go in and out; Details shows how much of each is used.
Fire shadows in the haze (experimental)  The fires' glow in their own shadows, read from the game's shadow maps of
                         its lights: shafts of firelight through fences and between people (0.1.10). Off by
                         default. The game hands shadows to its fires, takes them away and moves them about as
                         the camera moves, so up to 0.2.3 these shafts came and went with the camera's angle. From
                         0.2.4 the mod keeps its own copy of each fire's shadows (about 13 MB of video memory) and
                         they stay. Still experimental: by a fire the game has stopped drawing shadows for,
                         people's shadows stay as they last stood; behind a moving torch the glow can leave a short
                         trail (a torch carried by a guard flickered up to 0.2.7; steady from 0.2.8). Costs about 0.3 to 0.6 ms more near
                         many fires (measured before 0.2.4).
                         By rays (ray or path tracing), 0.3.0: with the game's ray tracing or path tracing on, the
                         shadows come from rays cast into the game's own scene for its rays instead of its shadow
                         maps. On by default; off, they come from the shadow maps as without ray tracing (saved
                         from 0.3.1). Every lamp and fire the view passes through gets them (the game gives shadow maps
                         only to some: many tavern lamps had none), they do not come and go with the camera, and
                         their edges are soft, as a flame is not a point. Leaves and grass cast none (the game's
                         scene leaves grass out, and leaves are not solid in it). Needs a card that can cast rays
                         from a compute shader (DirectX 12 ray tracing 1.1: GeForce RTX, Radeon RX 6000 and newer);
                         the shader for it is compiled with the game's own compiler (bin\x64_dx12\dxcompiler.dll).
                         Details shows "Fire shadows by rays:" and whether they are used; Developer tools' "Show
                         what the rays hit" shows the game's scene for its rays. Cost: rays cost more than the
                         shadow maps where many fires are in view. On a bridge in Novigrad at night with six
                         braziers (RTX 5080, 3440x1440, Ultra): about 0.75 ms more from the shadow maps, 1.8 ms
                         more by rays (3.9 ms in 0.3.0, which cast twice as many rays and picked the game's scene
                         in a slow way). On a weaker card, or if you need the frames, turn "By rays" off.
Ray scene reach (0.3.0)  With ray or path tracing on: how far the game keeps small things (braziers, lamps, fences)
                         in its scene for rays. As the game has it, a brazier some 20 m off is left out and comes in
                         as you get closer, so the pattern of its fire's shadows changes. Twice as far / Three times
                         as far take them in sooner, with about four / nine times as many small things in the
                         scene, most in towns. It is the game's own setting, so its path tracing's shadows of small
                         things stop popping in too. Written to bin\config\platform\pc\tvl_rt_distance.ini ("As the
                         game has it" deletes that file); the game reads it when it starts, so restart the game. If
                         another mod sets the same thing (ProximityTLASObjectAngleSize), the tab says so: keep one.
Wisps in the haze        The air is not even (0.2.5): banks and wisps of denser and thinner haze drift with the
                         wind, so a shaft brightens and dims along its length and over time. 0.6 by default, 0 even
                         air as before. About 0.2 ms on Ultra.
Dust in the light        Motes of dust floating near you that catch the light (0.2): in shafts through windows and
                         doorways, in barns and ruins, and in the glow of fires and lamps; fainter by moonlight,
                         fewer in the open. 0.5 by default, 0 turns it off. From 0.2.5 in the open they ride the
                         wind, each layer of them at its own speed and slant, and each mote flutters on its own.
                         From 0.2.8 rain clears them from the open air (they fade out over a few seconds and come
                         back when it stops; under a roof they stay); "Dust in the rain" keeps them. With frame
                         generation the motes can look as if they ran at a lower frame rate while you move: they
                         are drawn in the frames the game renders, and the generated frames in between cannot
                         place them exactly.
Wind (0.2.5)             The wisps and the dust drift with the wind. With the Companion 0.2.5 it is the game's own
                         wind by Geralt (the one that moves the grass and trees): its way and strength, gentle by a
                         village, faster on an open hill, fastest in a storm. Without it, the mod guesses how strong
                         from the weather and keeps one way (on game patch 5.02 not even that: the weather's value
                         it read no longer follows the wind, so the haze drifts at one steady pace). Details shows
                         which ("Wind:").
Photo mode (0.2.5)       The wisps, the dust and the fires' flicker go by the game's own clock, so in photo mode
                         (and in menus) they hold still: the haze keeps its shape while you compose a shot.
Quality                  Low / Medium / High / Ultra (light resolution, steps, distance). Measured cost in 0.2.2 at
                         3440x1440 on an RTX 5080 (a demanding spot: lighter scenes cost less), per rendered
                         frame: 1.28 / 1.85 / 2.01 / 2.65 ms; with Dust at 0: 0.98 / 1.33 / 1.45 / 2.01 ms.
                         The wisps (0.2.5) add about 0.2 ms on Ultra, less with fewer steps.
Fire lights (0.2.8)      How many fires, torches and lamps glow in the haze at once, the brightest and nearest
                         first: Default 32, High 128 (for towns at night). High cost about 1 ms more in Novigrad
                         at night (Ultra, fire shadows on, RTX 5080), next to nothing where few fires burn. With
                         High, the mod's own copy of the fires' shadows covers the first 64 lights it follows; the
                         others' shadows are read from the game as before 0.2.4. In 0.2.8, with High, two of the
                         places the mod follows lights in could take the same light, and its glow doubled; fixed in
                         0.3.0.

Dim the scene behind the medium  Off by default; best left off with fog mods (the game's fog dims the distance
                         already).
Reset to defaults        Look and quality back to how the mod comes. The toggle key stays.

The GPU time of the effect is shown at the top of the tab. "Details" shows what the add-on reads from the game and,
from 0.2, how much CPU time it takes per frame; "Developer tools" are for bug reports.


Companion (optional, recommended)
---------------------------------
A separate download: TrueVolumetricLight.asi (bin\x64_dx12) and a tiny script mod (mods\modTrueVolumetricLight). The
game knows when Geralt is indoors; the Companion hands that to the add-on, so the indoor settings switch exactly at
the door instead of being guessed from the shadows. From 0.2.5 it also hands over the game's wind, which the wisps
and the dust drift with. It needs Witcher Native Bridge and an ASI loader (Native Bridge comes with one). Without
Native Bridge the script does not compile: do not install the Companion then. Updating from 0.1.13: replace BOTH the
.asi and the script (the new script with the old .asi does not compile either). Details shows "Indoors: told by the
game" and "Wind: the game's" when it works. The add-on works without it. The Companion also stops a crash at the game's
start from other add-ons (Fog Remastered and others leave a hook behind when ReShade unloads them as the game starts):
from Companion 0.1.13 ReShade no longer unloads them at all, so every add-on keeps its tab and RenoDX-based add-ons
work too (see README_Companion.txt).


Compatibility
-------------
Tested with: W3 Clouds (W3Atmos), Fog Remastered, Dynamic Fog, The Living Continent (W3 Living Sky); path tracing, ray
tracing and raster lighting; DLSS (with frame generation), FSR, no upscaler.
Other ReShade effects work as usual.
Fog Remastered 2.x lights its fog itself too, if you let it: "Sun and moon light" and "Sun rays" (sunlit haze and
shafts) and "Flame light" (the haze around fires). With this mod's light on as well, the two add up: the glow around
a fire doubles. Keep one of each: turn those off in Fog Remastered (its fog, colours and rooms stay), or this mod's
Volumetric sunlight / Fire glow. From 0.2.1 the mod's tab says so when it sees them on in w3fog.ini (it only reads it).
OptiScaler (0.1.9): OptiScaler makes a DirectX 11 device next to the game's DirectX 12 one; the add-on now leaves the
DirectX 11 one alone.
RenoDX (from 0.1.4): RenoDX replaces the game's tone mapper and draws it itself; the add-on finds the tone mapper by
the images it reads, whatever its shader, and with RenoDX puts the light in before RenoDX draws it. 0.1.5 fixes a crash
on the first frame with the light alongside RenoDX-based add-ons (e.g. Darker Nights). If Details ever
shows "Post-processing draw ... not seen", ReShade.log lists candidates, and one of them can be set as
PostShader=<hex> under [TrueVolumetricLight] in ReShade.ini.


Known limits of this beta
-------------------------
- Tested on one PC (NVIDIA). On AMD, versions before 0.1.4 could crash when a save finished loading (especially with
  FSR); 0.1.4 reads the game's depth and shadow map in their own formats, the likely cause. Reports from other GPUs,
  AMD especially, are very welcome. Some AMD setups with FSR (Native) report a far too bright picture; that is still
  being looked into (0.2.6 hands the game's own state back more completely after the light, which AMD drivers are
  stricter about: it may help, not confirmed). 0.1.11 and 0.1.12 could crash on AMD after fast travel or loading a save (the add-on could keep
  using a buffer the game had freed while loading); 0.2 fixes the likely cause.
- Fire glow: before 0.1.11 it worked with ray or path tracing only. It now finds the game's lighting pass by what it
  reads, so it works in raster too, and should with other lighting add-ons and on other cards.
- The shafts come from the sun's (or the moon's) shadow map and, from 0.1.11, the game's shadows of its terrain, so
  mountains block the sun. No shadows of clouds in the air yet.
- Fires glow in the haze; their shadows in it are experimental without ray tracing (see Settings). Without them,
  within a few metres of a fire the glow shows through thin walls.
- Fire shadows by rays (0.3.0) see what the game's scene for its rays holds: small things far away are left out
  until you come closer (see Ray scene reach), grass is not in it, and leaves cast no shadows.
- Fire shadows by rays in 0.3.0 and 0.3.1 could hang the GPU now and then (the game freezes, then "device removed"),
  with ray or path tracing on: the rays could go into the game's ray-traced scene while the game was still building a
  new one (it keeps each scene in three buffers and rebuilds them in turn). From 0.3.2 a new scene is used only once
  it has been built for 30 frames (about a second); meanwhile the fire shadows come from the shadow maps, and Details
  says so. In 0.3.2 that check went wrong in busy places (taverns with many people, a low frame rate): the game cycles
  its scenes through more buffers there than the mod kept track of, so it took them for new ones over and over and
  the fire shadows kept jumping between the rays and the shadow maps (lamps and candles flickered). Fixed in 0.3.3: a
  scene settles in half a second, the mod keeps track of up to 64 buffers, and one buffer still settling no longer
  stops the rays into the others (except for two seconds after a change of the render size, as before).
- Leaves, needles and thin branches against bright haze shimmered at their outlines: the haze is worked out at half
  resolution, and with DLSS the depth under it shifts a little every frame. From 0.3.2 each point of the haze holds
  both sides of such an edge, the near one and the far one: in a pine forest the shimmer is about two and a half times
  lower than in 0.3.1. A faint shimmer stays at the thinnest needles, and a faint fringe can follow thin branches
  when the camera moves fast.
- Next to a character moving with a torch the glow can leave a faint trail (shorter from 0.2.4).
- Up to 0.2.6 the whole picture could pulse between a brighter and a darker look several times a second, in some
  game sessions and not others (often from a dialogue with a vendor until a restart), with Details showing nothing
  wrong; NVIDIA, frame generation or not. A player tracked it down: the light's own pass, run in the short window
  between the game binding its tone mapper and drawing it, can make the tone mapping flip between two curves. From
  0.2.7 the light goes in just before that window. The old way is a checkbox in Developer tools ("Put the light in
  before the tone mapper's pipeline", on by default) for comparison.
- Game patch 5.02 rebuilt the game's shaders and shrank its weather constants: with 0.2.6 and earlier the light no
  longer read the game's fog (the haze went thick, blocky and bluish, as on a clear day) nor its terrain's shadows
  (mountains let the sun through). Fixed in 0.2.7, which reads both on 5.01 and 5.02.
- Up to 0.2.3 the shadow of something that moves (a character running through a shaft of light, a swaying tree)
  stayed in the haze behind it for half a second, as a dark trail. Fixed in 0.2.4.
- Cutscenes and dialogues: the light is not blended across a cut from one shot to the next. From 0.1.12 the cuts were
  counted (Details) but up to 0.2.2 the last shot's light still trailed into the new one for a moment; fixed in 0.2.3,
  which also takes a zoom between shots as a cut.
- Frame generation: before 0.2 the light could flicker at x3 and over, and at times in cutscenes (the generated frames
  were counted as the game's own, and the light's smoothing over frames dropped out). Fixed in 0.2. 0.2.4 takes the
  generated frames out of two more places: the light's grain was coarser at x3 and over, and the textures of the
  last image size were freed too early after a load (at x4 to x6, three or four of the game's frames later).
- Dialogues without the Companion: up to 0.2.3 the shadows in the haze could fade in and out with every shot, as
  the indoor guess followed each new view. From 0.2.4 the guess is held for a few seconds after a camera cut; in
  0.2.4 it then caught up with the new shot within a second, and some players saw the light change every 5 to 10
  seconds in dialogues. From 0.2.5 it eases over the next 12 seconds instead. The Companion avoids the guess.
- At some camera angles (in a forest under a heavy sky, in photo mode with the camera away from Geralt) the light
  could go out completely, or blink for a second or two as the camera swung, in 0.2.4 and earlier: the game skips
  drawing its nearest shadows now and then, and the mod took that for a menu. Fixed in 0.2.5. Photo mode, which draws
  no new shadows while the world stands still, could still turn the light off at some angles of the camera up to
  0.3.1; fixed in 0.3.2.
- Other add-ons: up to 0.2.3 the mod shared its bookkeeping in ReShade with add-ons built on the same ReShade helper
  code, and each could read or free what the other made. From 0.2.4 it keeps its own. If the game crashes right after
  a load only with this mod and another add-on together, please report both.
- 0.2 could make the whole picture blink in dialogues and cutscenes under load (the light went out for a frame or two
  when the game drew its shadows late), and the dust motes sparkled; both fixed in 0.2.1.
- The dust made 0.2 and 0.2.1 3 to 5 ms slower on any quality (and slowed the rest of the light a little even at 0).
  From 0.2.2 it is a pass of its own: about 0.3 ms on Low, 0.5 to 0.6 ms on the others, nothing at 0.
- 0.1.11 to 0.2.1 could crash the GPU right after a load, on any card (fast travel, a cutscene that changes location):
  for the first frames in a new place the light read from memory the game may already have freed. Fixed in 0.2.2.
- CPU: 0.2 takes about half the CPU time per frame it did (measured in a busy market: about 10 ms down to 6 ms, spread
  over the game's threads). From 0.2.3 most of the game's draw calls no longer wait on a lock shared by its threads.
  From 0.2.4 Details shows this time per frame of the game: before, it was per frame on screen, two to six times
  lower with frame generation.
- Rooms and caves: the shadows in the haze fade out where little sunlight is in view (0.1.6). In a big hall seen
  from far across, a little light can still show through thin walls: the game's coarser shadow cascades leave
  them out.


Reporting a problem
-------------------
Open "Details" in the add-on's tab and press "Copy report for a bug report" (0.1.12): it copies the version, your
GPU, the settings, the details, your other add-ons and the problems in ReShade.log (before 0.2 it often could not
open ReShade.log while the game ran). From 0.2.6 it also counts, since the game started, every time the light
was left out of a frame or lost its smoothing, with the reason and when it last happened: for flicker that comes and
goes, copy the report right after you see it. Paste it into your comment and
add your lighting mode (raster / ray tracing / path tracing), upscaler and frame generation. If the game crashes
before you get there, post ReShade.log (bin\x64_dx12) instead.
If the GPU crashes (DXGI_ERROR_DEVICE_HUNG or "device removed", AMD especially): add DRED=1 under
[TrueVolumetricLight] in ReShade.ini, play until it happens again, and post W3VL_dred.txt (bin\x64_dx12) with
ReShade.log. From 0.2.1 it also lists what the light was reading at that moment.
