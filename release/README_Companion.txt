True Volumetric Light Companion 0.2.5 beta
==========================================

Optional, for True Volumetric Light (the main file). The game knows when Geralt is indoors; on its own the add-on can
only guess that from the shadows, and guesses wrong at times (by moonlight, in shady streets, in rooms with big sunny
windows). The Companion asks the game and hands the answer to the add-on, so its indoor settings (Extra sunlit haze
indoors, Fire glow indoors, the shadows in the haze fading indoors) switch exactly at the door.

From 0.2.5 it also hands over the game's wind by Geralt (the one that moves the grass and trees), so the wisps in the
haze and the dust drift the way the wind blows and as fast: gently by a village, faster on an open hill, fastest in a
storm. Without the Companion the add-on guesses how strong from the weather and keeps one way.

It also stops a crash at the game's start that comes from other add-ons. ReShade unloads all add-ons once as the
game starts and loads them again (the game makes a device to try, lets go of it, then makes the real one), and some
(Fog Remastered, Dynamic Fog before, and others) leave something behind in the unloaded code, so the game crashed
about every other start. From 0.1.13 the Companion holds on to that first device until the game has its real one, so
ReShade never unloads the add-ons at all: each loads once, keeps its tab, and nothing is left pointing nowhere. No file
of theirs is changed. TrueVolumetricLight.asi.log says "keeping the device: made on <your GPU>", then "the game has it
too" and "let go". To turn it off: CompanionKeepDevice=0 under [TrueVolumetricLight] in ReShade.ini (bin\x64_dx12).
Before 0.1.13 it kept every add-on in memory instead; that crashed the game with RenoDX-based add-ons (Darker Nights,
Motion Blur Remastered, DLSS5...) and, with newer versions of Fog Remastered, Dynamic Fog and W3 Clouds, took their
tabs away. That is still there for an add-on that needs it, off by default: CompanionHold= with file names separated
by commas.


Changes
-------
0.2.5     Hands the game's wind to the add-on (for the wisps and the dust of True Volumetric Light 0.2.5). The .asi
          and the script must be updated TOGETHER: the new script with the old .asi does not compile (an error
          about TVL_Wind).
0.1.13    ReShade no longer unloads and reloads the add-ons at the game's start (the Companion holds the game's
          first device until it has its real one): no crash at the start from add-ons that leave a hook behind,
          no add-ons kept in memory any more, so RenoDX-based add-ons no longer crash and Fog Remastered,
          Dynamic Fog and W3 Clouds keep their tabs.
0.1.12.1  The game no longer crashes at the start with RenoDX installed.
0.1.12    First release.


Requirements
------------
- True Volumetric Light 0.1.12 or newer (the main file); the wind needs 0.2.5 or newer (older ones simply do not
  use it).
- Witcher Native Bridge, with the ASI loader that comes with it. WITHOUT IT THE GAME'S SCRIPTS DO NOT COMPILE: the
  game then stops with an error about TVL_Interior or TVL_Wind. Do not install the Companion without Native Bridge.


Installing
----------
Extract the archive into the game's folder (The Witcher 3\), or install it with a mod manager, so that you have:
  bin\x64_dx12\TrueVolumetricLight.asi
  mods\modTrueVolumetricLight\content\scripts\local\truevolumetriclight.ws
Updating from an older Companion: overwrite both files.
The script uses annotations only: no vanilla script is replaced, no Script Merger is needed.

Check: open the mod's tab in ReShade, "Details": it says "Indoors: told by the game" and "Wind: the game's, by
Geralt". If it says "guessed", the line says why (no Native Bridge, the script folder missing). If Indoors is told but
the wind is not, the .asi is older than 0.2.5. The Companion writes TrueVolumetricLight.asi.log next to it.

Uninstalling: delete both. The add-on then guesses again, as before.


After a game patch
------------------
Native Bridge finds its way into the game's code by itself; a game patch can break it until it is updated (the game's
scripts then fail to compile with errors about WNB_ functions). Update Native Bridge, or remove the Companion and
Native Bridge until then. The main add-on does not depend on either.
