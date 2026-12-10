# Windpipes and Crests

An illustrated explainer on modelling animal calls from airway anatomy: a crane's coiled windpipe and the hollow crest of the dinosaur *Parasaurolophus*. A simple physical model (a vibrating flap feeding a long tube) is tuned on a sandhill crane recording, checked against a whooping crane, and then given the crest.

- Live site: https://janbrascamp.github.io/windpipes-and-crests/
- `index.html` is the page; `audio/` and `fig/` hold its sounds and figures.
- `code/crane_model.py` is the model; `code/rebuild.py` regenerates every sound and figure (`python rebuild.py <output folder>`, needs the packages in `code/requirements.txt` and the recordings below in a `recording/` folder next to `code/`).

## What the model does and doesn't show

- The crane check passed on pitch and failed on timbre: no single setting of the sound source fits both crane species.
- For the dinosaur, the airway's resonances (fixed by bone) are the firmest part; the source organ, passage width and soft tissue are guesses.
- The drawings are schematic, not anatomical reconstructions.

## Recordings and credits

- Sandhill crane: Yellowstone sound library, public domain ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Yellowstone_sound_library_-_Sandhill_Crane_-_001.mp3)).
- Whooping crane: J. Frank Goodwin, [xeno-canto XC329823](https://xeno-canto.org/329823), CC BY-NC-SA. The clip `audio/whooping_real_female.wav` is a trimmed, high-pass filtered excerpt shared under the same licence.
- All other sounds are simulations.

Literature sources are listed at the bottom of the page.
