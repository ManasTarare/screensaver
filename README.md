# Lakeside: an animated dot-matrix scene

A willow on the right bank of a wide, shining lake, a rope swing under it, light pouring
through a gap in its leaves, and a little white gazebo with a lantern on the left bank.
Drawn entirely from code as a grid of small square boxes with a soft haze and a bright,
mint-green palette, fullscreen. It drifts through the year on a loop (about 40 seconds a year):

* **summer**: thick sunlit crown, willow curtains, light rays, glittering water, butterflies, flowers
* **autumn**: the crown turns orange and red and lets its leaves go box by box; golden grass, leaf litter
* **winter**: bare limbs and twigs, snowy mountains, snowfall in three depths, ice at the shore,
  snow on the gazebo roof and its lantern glowing warm
* **spring**: leaves and wild flowers come back

Extras: fish rising (ripple rings), birds crossing the sky, a breeze in the willow, the swing rocking.

### Second scene: the terrace (terrace.py)

The porch of an old stone house high in the mountains: a rough fieldstone wall with an old arched
door, small uneven flagstones, a weathered plank railing with potted plants, a tea table with two
chairs, tea and biscuits, and beyond it a valley with drifting cloud and big snow-capped peaks.
Prayer flags flutter from the eave, a wind chime sways, smoke drifts from the chimney, an eagle
circles over the valley and cloud shadows slide across it. Through the year fallen leaves pile up
on the porch in autumn and snow builds up slowly through the winter.

```
python terrace.py --window                    # watch it
python terrace.py --video terrace.mp4         # a silent preview video
python terrace.py --sheet seasons.png         # the four seasons in one picture
```

### Third scene: Lord Vishnu (vishnu.py)

Made from your own picture, `art\vishnu.webp` (not shared in the repository: put it there
yourself). The picture is turned into the same boxes and brought to life: the view drifts slowly
closer and back, the nebulae shimmer, the stars twinkle, the Sudarshana Chakra glows and flashes,
light pulses from his chest, the cloth to the right ripples and golden sparkles rise.

## Run

Double-click `run.bat`, or:

```
pip install -r requirements.txt
python lakeside.py            # fullscreen
python lakeside.py --window   # in a window
```

| Key | Action |
| --- | --- |
| Esc | quit |
| Space | pause / resume |
| ← / → | previous / next season |
| H | show / hide the info bar |
| M | mute / unmute music |
| + / - | music volume |
| S | save a screenshot (PNG, in this folder) |

Options: `--year 80` (slower year), `--seed 3` (differently shaped tree), `--music path` (a song or
folder), `--mute`, `--cell 6` (pixels per box), `--shot out.png --at 14` (save one picture, no window).

## Music

Each scene has its own songs: put `.mp3`, `.ogg`, `.wav` or `.flac` files in **`music\lakeside`**, **`music\terrace`** and **`music\vishnu`** (songs straight in `music` are used by a scene that has no folder of its
own). They play in name order and loop, fading in gently. Both the program and the screensaver use
these folders. Songs are not part of this repository; add your own.

The picture keeps time with the song: the year is stretched a little so that a whole number of
years fits each song (4:50 song -> 7 years of 41.4 s), and when the song ends the song and the
seasons start again together, from summer. Pausing (Space) pauses both.

## Screensaver

1. Run `build_screensaver.bat`. It makes `Screensaver\lakeside\lakeside.scr` (run it again after
   changing `lakeside.py`).
2. Install it:

   ```
   powershell -ExecutionPolicy Bypass -File install_screensaver.ps1             # starts after 5 minutes
   powershell -ExecutionPolicy Bypass -File install_screensaver.ps1 -Minutes 1  # or after 1 minute
   ```

What happens then:

* After the set minutes without keyboard or mouse, the screensaver starts fullscreen with music.
* **The scenes take turns.** Each time the screensaver starts it shows the next scene in the
  `scenes` list in `settings.ini` (lakeside, then terrace, then vishnu, then lakeside again...), each with its own
  song. It remembers whose turn it is (in `.next_scene`), so it carries on after the laptop was
  turned off. A new scene is a `<name>.py` with a `SceneClass`, added to `SCENE_NAMES` in
  `lakeside.py` and to the list in `settings.ini`.
* Within the hour, any key, click or mouse movement closes it and takes you **straight back to your
  screen**, no password.
* If nobody comes back, after the screensaver has run **60 minutes** the song fades out, the laptop
  locks and **hibernates** (powers off completely). When you turn it on again you sign in with your
  PIN or password, and your open apps are back.

Change these in **`settings.ini`** (`lock_when_closed` = yes to ask for the password every time,
`off_after_minutes`, `off_action` = hibernate / sleep / shutdown). The screensaver reads it every time it starts; run the installer again after changing
`off_after_minutes` so Windows' own timers match.

The installer changes your screensaver settings (Lakeside, wait time, "On resume, display logon
screen") and, as a safety net, moves the power plan's "turn off screen" and "sleep" timers to just
after the turn-off time, so Windows doesn't cut the screensaver short. Your previous timers are saved
in `.power_backup.txt`. To remove everything and put them back:

```
powershell -ExecutionPolicy Bypass -File install_screensaver.ps1 -Uninstall
```

Keep the `Screensaver\lakeside` folder where it is: `lakeside.scr` needs the `_internal` folder
next to it.

## How it works (lakeside.py)

* **Canvas**: 288 x 162 boxes, scaled to fill the screen. Each frame is a numpy colour array; every
  value becomes one square box with a thin dark line around it, with a soft haze and bloom on top.
  The next frame is computed on a second core while the current one is drawn.
* **Noise**: value noise + fractal noise (`fbm`) for leaves, grass, bark, mist, mountains, ripples.
* **Season**: one class turns time into slow values (leaves, autumn colour, dry grass, snow, ice,
  grey sky, flowers) that everything else reads.
* **Tree**: leaning trunk; limbs, branches and twigs from Bezier curves; crown from noise clumped
  along the limbs and lit from the gap; willow curtains as swaying strands.
* **Gazebo**: built box by box: lattice skirt, steps, railings, posts, scalloped valance, shingled
  octagonal roof, cupola and a hanging lantern.
* **Lake**: mirrors the sky and far shore with a wobble, drifting ripples with light on every crest,
  and boxes that twinkle in and out along the sun's path.

## Keyboard shortcuts

Run `add_shortcuts.ps1` once (after building) to get these anywhere in Windows:

| Keys | What it does |
|---|---|
| Ctrl+Alt+0 | Start the screensaver now (the next scene in turn; any key closes it) |
| Ctrl+Alt+1 | Open the lakeside scene with its song |
| Ctrl+Alt+2 | Open the terrace scene with its song |
| Ctrl+Alt+3 | Open the Lord Vishnu scene with its song |

They live in Start > Screensaver; delete that folder to remove them.

When you open a scene yourself: **N** next scene (with its song), **Space** pause, **← / →** previous / next season,
**M** mute, **+ / −** volume, **H** season panel, **S** screenshot, **Esc** close.
