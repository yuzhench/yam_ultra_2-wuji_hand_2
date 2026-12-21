# v0.8: corner support posts and a real gap in the middle

Following the annotated drawing, printed support posts were added around the four M5 connection holes of the dark blue lower base. Each post rises **5 mm** above the original base surface, with an outer diameter of **14 mm** and a **5.5 mm** through hole; at the root the outer diameter is at most **15 mm**, with a short cone blending into the post.

The light blue upper part rests on the tops of the four posts; once assembled there is a **real 5 mm gap** between its underside and the main surface of the lower base. This version no longer uses the large flat contact of v0.7. The load now goes mainly through the four posts and the connecting screws. The strength of the post roots, the layer bonding and the stiffness of the connection have not been verified; the added height must not be read as a higher load capacity.

## Nut pockets kept

| Location | Count | Hex across flats | Pocket depth | Inserted from |
| --- | --- | --- | --- | --- |
| Back of the dark blue base | 4 × M5 metal nuts | 8.8 mm | 5.2 mm | the back of the base |
| Back of the light blue upper part | 4 × M6 metal nuts | 11.0 mm | 6.2 mm | the underside of the upper part, with the two parts separated |

Both sets of openings keep a 0.5 mm chamfer, and the straight hex walls stop the nuts from turning. The pockets have no retaining clips, so hold the nut while driving the screw. The upper part's geometry is the same as v0.7, mounted 5 mm higher; its nut pockets on the underside are kept.

## Screw length changes

- **The four corner connections now use 4 × M5×25 fully threaded socket head screws** instead of the old M5×20, with M5 metal hex nuts. The extra 5 mm of screw length makes up for the new 5 mm post height.
- The X plate still uses 4 × M6×16 socket head screws with M6 metal hex nuts.
- The motor's black outer ring is still 6 × M3×8 (candidate size) on a 50 mm PCD. The actual motor version, hole positions and usable thread depth must be checked on the part. The silver gripper turntable is kept clear.

In the nominal assembly the tip of an M6×16 sits **1.8 mm** above the main surface of the lower base and **5.6 mm** from the bottom of the original local clearance hole. A nominal 5 mm thick M6 nut has **7.2 mm** from its underside to the bottom of the local recess in the lower base; the 5.8 mm thick larger nut that was checked also stays clear. Do not use longer screws at will; length tolerances still need checking.

## Assembly order

1. On the table, place the metal X plate in the recess of the upper part, insert the M6 nuts one by one from its underside and drive the four M6×16. The lower base must be separate at this point.
2. Fit the dark blue lower base over the motor's black housing and tighten the six axial M3 screws first.
3. Put the hand and upper part on, line the four outer corner holes up with the post holes, let the underside rest on the four post tops and check that there is a 5 mm gap in the middle.
4. Insert the M5 nuts one by one from the back of the lower base, drive the four M5×25 and tighten them alternately. Do not force the old short screws to engage.
5. To take it apart, loosen the M5 screws first, lift off the upper part with the hand, then deal with the M6 nuts or the six M3 screws.

## STL files and print orientation

- `YAM_Base_v08_5mm_Posts.stl`: 80×80×24 mm; the enclosing depth at the bottom is still 10 mm.
- `Wuji_Cap_v08_M5.stl`: 80×80×16 mm; keeps the four M6 nut pockets on the underside.
- Import in millimetres at 100% scale. Both sit at Z=0.
- **The lower base is oriented differently from the previous version**: enclosing sleeve down, posts up. The plate's underside overhangs the sleeve considerably, so set removable supports in the slicer and check the steps and holes inside the sleeve; or choose an orientation that suits your printing process. Do not reuse the old slicing job.
- The upper part stays underside down, X recess up; check that the supports at the top of the nut pockets and at the counterbore shoulders can be removed. The STL files contain no printer, material or support settings and no G-code.

## Checks and limits

`STL_checks.json` records the watertightness, normals, connected bodies and size/volume checks against the source model. On the upper part only known tiny stray faces were repaired; no functional hole was closed.

`Assembly_checks.json` contains two sets of nominal and larger nuts and screws, insertion paths following the assembly order, and the hex anti-rotation checks; the four post tops and the underside of the upper part are all 14 mm above the metal end face. The envelope used for the larger parts: M5 8.4 mm across flats, 4.8 mm thick; M6 10.6 mm across flats, 5.8 mm thick.

Not verified: the complete hand and its cables, room for the wrench and the fingers, the real motor housing's connectors and seams, printing tolerances and the actual load capacity. The support posts change the load path: do a trial fit first, then verify under load.

The source script and the Wuji reference STEP with its license are in `source/`. The model and checks are reproducible and need cadquery, numpy, matplotlib, trimesh and networkx. Candidate motor drawing: https://files.seeedstudio.com/products/Damiao/DM-J4310-en.pdf, page 5.
