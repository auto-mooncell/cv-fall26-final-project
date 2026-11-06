"""Round 31: my checked references for set H (written from the hsheets, h0-h5). WRONG = hindsight caption's main event wrong."""
import json
import sys

REF = {
 "H_0005_ball-behind-rotating-paper": "The white card on the rotating base turns and folds into a tilted V, revealing tongs holding an orange ball behind it.",
 "H_0017_ball-in-sand": "The blue tennis ball, dropped from the blue gripper, lands on the pile of green kinetic sand and stays there; the gripper stays above.",
 "H_0020_ball-ramp": "The yellow ball rolls up the cardboard ramp, rolls back down and rolls away to the left out of view; the ramp and block stay still.",
 "H_0023_ball-rolls-off": "The white ball rolls across the coffee table and rolls off it out of view; the black object stays still.",
 "H_0032_balls-collide": "The blue ball and the yellow ball, having just collided, roll apart: the blue ball to the left and the yellow ball to the back right, and both slow to a stop.",
 "H_0038_blow-balloon": "The black balloon keeps inflating and grows noticeably larger; nothing else moves.",
 "H_0041_cut-orange": "The knife cuts through the orange, which splits into two halves that fall apart on either side of the blade.",
 "H_0044_cut-paper": "The green paper held between the two clamps tears into two pieces, one held by each clamp.",
 "H_0047_domino-in-juice": "The gripper releases the white domino, which drops into the mug of dark juice, splashes and sinks; the ripples settle and the mug stays still.",
 "H_0050_dominos-with-space": "The stick turning with the black rotating device knocks over the dominoes on the right of the gap; the four on the left stay standing.",
 "H_0053_double-cradle": "The released ball swings into the Newton's cradle and the end ball on the other side swings out; the balls keep swinging back and forth.",
 "H_0062_duck-static": "Nothing happens; the rubber duck stays still on the table.",
 "H_0065_fill-glass-red-drink": "Red drink keeps pouring from the dispenser tap into the glass and the level in the glass rises.",
 "H_0068_glass-stays-same": "Nothing happens; the dispenser, basket and glass stay still and the glass level does not change.",
 "H_0071_juice-in-water": "Amber juice keeps pouring from the dispenser into the glass of water; the glass fills and the drink turns orange.",
 "H_0074_light-on-block": "The blue block turns on the rotating lit platform so its visible face narrows; its shadow on the wall barely changes.",
 "H_0077_light-on-mug": "The yellow mug turns on the rotating platform, its handle swinging around, and its shadow on the wall changes shape.",
 "H_0080_light-on-mug-block": "The mug and the blue block turn on the rotating platform and their shadows on the wall shift; nothing falls.",
 "H_0083_light-on-statue": "The white statue turns on the rotating platform and its large shadow on the wall changes shape.",
 "H_0086_liquid-on-duck": "Red liquid pours from the spout onto the rubber duck and spreads across the baking tray around it; the duck stays upright.",
 "H_0089_liquid-overfill": "The full bottle overflows; red liquid spills down its sides and spreads across the baking tray. The bottle stays upright.",
 "H_0092_lit-candle": "Nothing changes except the left candle's flame burning steadily; the unlit right candle stays as it is.",
 "H_0095_magnet-domino": "The white domino on the black rotating platform is carried around toward the back; the magnet on the left does not pull it.",
 "H_0098_magnet-transparent-peakaboo": "The transparent box is lowered on its chain over the smiley ball until it covers it; the ball stays on the table, visible through the box.",
 "H_0101_magnet-wrench": "The wrench on the black rotating platform is carried around out of sight behind it; the magnet on the left does not pull it.",
 "H_0104_marble-run-x": "The small yellow marble rolls down the strips on the board, dropping from strip to strip, and ends in the purple holder.",
 "H_0107_marble-run-y": "The small yellow marble keeps rolling down the strips on the board, dropping from one to the next toward the bottom.",
 "H_0110_match": "The burning match tip is dipped into the glass of water and the flame goes out; the match stays in the water.",
 "H_0113_match-blows-balloon": "The match flame pops the black balloon, which vanishes; the match on the rotating platform keeps sweeping around.",
 "H_0116_mirror-ball-fall": "The orange ball hanging from the clip drops down toward the floor; its reflection in the mirror does the same.",
 "H_0119_mirror-ball-rotate": "The smiley tennis ball turns on its rotating base until the face is out of view; the reflection in the mirror shows the same.",
 "H_0122_mirror-teapot-rotate": "The teapot turns on its rotating base and its reflection in the mirror turns with it; nothing falls.",
 "H_0125_mug-breaks": "The falling yellow mug hits the floor next to the brick and breaks, with a piece flying off.",
 "H_0128_napkin-soak": "The paper towel is released, falls onto the plate of blue liquid and soaks it up, going flat and wet; the clip stays above.",
 "H_0131_paint-on-glass": "The brush on the rotating arm drags the red paint dot across the glass sheet into a long curved streak, then moves away.",
 "H_0134_paper-fall-water": "The grabber releases the crumpled paper, which falls into the glass bowl and stays there; the grabber stays above.",
 "H_0137_paper-in-water": "The tongs release the white paper, which drops into the glass and floats on the blue liquid.",
 "H_0140_paper-smoke": "The burning paper on the glass sheet keeps smoldering and giving off smoke; nothing else moves.",
 "H_0143_potato-in-water": "The tongs release the potato, which drops into the blue liquid with a splash and sinks to the bottom.",
 "H_0146_roll-behind-box": "The grey ball rolls from left to right behind the white box, comes out on the right and rolls out of view; the box stays still.",
 "H_0152_roll-in-box": "The brown ball rolls to the right into the green box and stays out of sight inside it.",
 "H_0155_rolling-reflection": "The tennis ball rolls back across the table and stops against the base of the left kettlebell; its reflection in the mirror does the same.",
 "H_0158_silk-cover": "The white silk cloth falls forward over the teapot and covers it completely.",
 "H_0164_siphon": "The candle under the inverted jar goes out, and the red water is drawn up into the jar, so the level inside the jar rises and the level in the bowl drops.",
 "H_0167_smiley-ball-rotates": "The smiley tennis ball turns on its rotating base until the face is out of view.",
 "H_0170_solid-ball-peakaboo": "The basket is lifted up on the chain, revealing an orange ball underneath that stays on the table.",
 "H_0173_stable-blocks": "The gripper lets go of the pink block on top of the arch and moves away; the block structure stays standing.",
 "H_0176_teapot-rotates": "The teapot turns on its rotating base; nothing else moves.",
 "H_0179_two-balls-pass": "The brown ball rolls left along the back and the grey ball rolls right along the front; they pass without touching and both leave the frame.",
 "H_0185_water-in-juice": "Clear water keeps pouring from the dispenser into the glass of orange juice; the level rises and the drink gets paler.",
 "H_0188_weight-on-ceramic": "The kettlebell settles onto the yellow mug and rests on it; the mug holds and does not break.",
 "H_0191_weight-on-paper": "The kettlebell comes down on the paper cup and crushes it flat, ending on the table on top of it.",
 "H_0194_weight-on-pillow": "The kettlebell is lowered onto the left pillow and sinks into it; the green card is lowered onto the right pillow and barely dents it.",
 "H_0197_weight-protects-duck": "The grey ball rolls a little and then rolls back out of view to the left; it never reaches the kettlebell or the duck, which stay still.",
}
WRONG = ["H_0032_balls-collide", "H_0038_blow-balloon", "H_0047_domino-in-juice", "H_0074_light-on-block", "H_0101_magnet-wrench",
         "H_0110_match", "H_0113_match-blows-balloon", "H_0152_roll-in-box", "H_0170_solid-ball-peakaboo",
         "H_0179_two-balls-pass", "H_0197_weight-protects-duck"]
UNSURE = ["H_0104_marble-run-x", "H_0107_marble-run-y", "H_0116_mirror-ball-fall"]  # small/ambiguous in the sheet

if __name__ == "__main__":
    hind = json.load(open(sys.argv[1]))
    assert set(hind) == set(REF), set(hind) ^ set(REF)
    json.dump(REF, open(sys.argv[2], "w"), indent=1)
    json.dump({"wrong": WRONG, "unsure": UNSURE}, open(sys.argv[3], "w"), indent=1)
    print(f"{len(REF)} refs; hindsight main event right {len(REF) - len(WRONG)}/{len(REF)} = {100 * (len(REF) - len(WRONG)) / len(REF):.0f}%")
