# Split B failure review

Green marks ground truth. Orange marks predictions at the default 0.25 cutoff. These reduced excerpts from ViCoS MODD2 source kope81-00 illustrate hypotheses to test. The score threshold was fixed for this demo. AP uses the full ranking down to 0.001.

## kope81-00-00000560-00001080 / 00001000L

![Annotated test frame](00001000L.jpg)

The long, narrow target blends into the far shoreline. Its 21-pixel height shrinks to about eight model pixels. Test overlapping crops and measure recall on thin targets.

## kope81-00-00004330-00004850 / 00004366L

![Annotated test frame](00004366L.jpg)

A small dark patch below the breakwater triggers a 0.362 detection on a frame with no labels. This counts as a false positive. Check adjacent frames for a real unlabelled object before adding the patch as a hard negative.

## kope81-00-00015980-00016270 / 00016152L

![Annotated test frame](00016152L.jpg)

The pale ship sits against bright sky and reflected light. No prediction reaches 0.01. Compare recall on bright and overcast scenes, then test exposure augmentation.

## kope81-00-00021520-00022080 / 00021904L

![Annotated test frame](00021904L.jpg)

The model finds the marker at 0.588 but misses the ship spanning almost the entire width. The two targets have radically different scales. Add more large hull examples and report recall by box area.

## kope81-00-00022350-00022520 / 00022462L

![Annotated test frame](00022462L.jpg)

The bow enters at the right edge and most of the vessel is outside the image. The small second label also goes undetected. Test partial-vessel crops and measure edge recall separately.
