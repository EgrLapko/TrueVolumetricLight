// True Volumetric Light companion - game side (optional; needs Witcher Native Bridge and TrueVolumetricLight.asi).
// A few times a second it tells the add-on whether Geralt is indoors, as the game knows it: the add-on can only guess
// that from the shadows, and guesses wrong by moonlight and in shady streets. And the game's wind by Geralt (what moves
// its grass and trees), which the haze's wisps and the dust drift with.
// Uses annotations only: no vanilla script is replaced, no Script Merger needed.
// This script and TrueVolumetricLight.asi go together: an older .asi has no TVL_Wind, and the scripts would not compile.

import function TVL_Interior( inside : bool );
import function TVL_Wind( x, y, z : float );

@addField( CR4Player ) var tvlStarted : bool;

// CombatCheck runs every 0.2 s from the moment the player spawns, so it (re)starts our timer after every load
@wrapMethod( CR4Player ) function CombatCheck( time : float, id : int )
{
	wrappedMethod( time, id );
	if ( !tvlStarted && this == thePlayer )
	{
		tvlStarted = true;
		AddTimer( 'TVL_Timer', 0.25, true );
	}
}

@addMethod( CR4Player ) timer function TVL_Timer( dt : float, id : int )
{
	var wind : Vector;
	TVL_Interior( IsInInterior() );
	wind = theGame.GetWindAtPointForVisuals( GetWorldPosition() );
	TVL_Wind( wind.X, wind.Y, wind.Z );
}
