# Getting started with live parallax and OBF

This guide takes a new user from a fresh checkout to a live reconstruction at the microscope, and
a new contributor to a passing test suite. The [guide](GUIDE.md) is the reference for every
setting, the [CLI reference](CLI.md) lists every tool, and the
[pipeline guide](../holoscan_basic_ingest.md) covers the Holoscan application itself.

## What it is for

Defocused, large-step 4D-STEM (tilt-corrected bright field, or direct ptychography) is usually
acquired blind:
1. Focus on the HAADF image.
2. Set a nominal defocus.
3. Record.

The defocus and astigmatism you actually had are known only after offline processing. Live4D
reconstructs the parallax (tcBF) image, and optionally the optimum bright-field (OBF) image, frame
by frame while the scan runs, at the acquisition settings themselves.

![Blind and guided acquisitions](images/paper_workflow.png)

*From* Streaming direct ptychography *(manuscript in preparation). (a) The usual blind workflow;
(b) streaming: the live image and its power spectrum guide the tuning at the target settings;
(c) the sampling regimes.*

**The main use case:**
- **The YAML holds the targets.** It has the defocus C10, the astigmatism C12/φ12 and the rotation
  the reconstruction is built for.
- **You tune the microscope, not the YAML.** Turn the defocus and the stigmators until the live
  image is sharp and its power spectrum shows round, unbroken rings. This is the same feedback
  you get from HAADF near focus, but in the defocused, large-step regime.
- **Then record.** You then know the acquisition matches the target, rather than hoping a nominal
  defocus did.

![Stills from a live run while the microscope is tuned](images/paper_live_tuning.jpg)

*From* Streaming direct ptychography *(manuscript in preparation). The live phase-flipped image
(a–d) and its power spectrum (e–h) while the operator corrects the astigmatism and then the
defocus on the microscope. Live4D keeps the target geometry (C10 = −300 Å).*

A nominal defocus can miss the target by several depths of field. The objective's readout is
relative to the HAADF zero, which is not C10 = 0, and its scale is off. Tuning at the
acquisition parameters removes both errors:

![Tuning to the target defocus](images/paper_tuning.png)

*From* Streaming direct ptychography *(manuscript in preparation). (a) The defocus when the live
run started and at the recording, relative to the target. (b) The microscope's readout against
the calibrated C10.*

The viewer's sliders let you also change the targets live; with `latest` the frames held are
re-rendered at once. **Autotune** (below) fits C10, C12 and the rotation to the data every
second or two, and can either show the fit beside the sliders or apply it.

## How it works

![The streaming pipeline](images/paper_pipeline.png)

*From* Streaming direct ptychography *(manuscript in preparation).*
- **(a)** Frames reach GPU memory, compressed over ZMQ or by RDMA, and are decoded and batched.
  Each batch updates the virtual BF/ADF images, the parallax deposit and the OBF numerator.
- **(b)** Parallax adds each bright-field pixel at its own shift, set by the target aberrations and
  the rotation.
- **(c)** OBF normalizes the coherent sum by the aperture overlap, in a fixed share of each frame
  interval.

In code:
- **Numerics:** `holoscan_pipeline/python/live4d/algorithms/parallax/` (engine, readout,
  calibration) and `algorithms/obf/`. These import no Holoscan, so the same code runs live, in
  the offline replay and in the tests.
- **Holoscan operators:** `live4d/processing.py` holds the scheduling.
- **Runtime:** `live4d/parallax/` holds the runtime, the viewer and its tuning, OBF's and
  autotune's trackers, and the tools.

## A first run without a microscope

A laptop is enough: the offline replay runs the same numerics on the CPU (or Apple's MPS) without
Holoscan.

```bash
git clone https://github.com/electronmicroscopy/live4d && cd live4d
pip install -e './holoscan_pipeline[parallax,dev]'

# 1. a simulated scan: 128² positions, 4 passes, a detector whose columns are mirrored
python -m live4d.parallax.tools.simulate_4dstem --out sim/scan --format dstream \
  --scan 128 128 --detector 96 96 --semiangle 10 --angular-sampling 0.35 \
  --defocus -1000 --c12 60 --phi12 20 --rotation -15 --detector-layout rows,-cols --passes 4

# 2. calibrate it: only the energy, the semiangle and the scan step are given
#    (the simulator rounds the step: it is in sim/scan.json, "grid" / "scan_step")
python -m live4d.parallax.tools.calibrate sim/scan.dstream --scan 128 128 \
  --energy 300000 --semiangle 10 --scan-sampling 1.75781 --rotation-prior -15 \
  --out sim/cal --template holoscan_pipeline/config/basic_ingest.yaml

# 3. replay it with the calibrated settings and the viewer at http://127.0.0.1:8050
#    (edit sim/cal/pipeline.yaml: parallax.viewer_port: 8050, accumulate: latest)
python -m live4d.parallax.offline --config sim/cal/pipeline.yaml --source sim/scan.dstream \
  --device cpu --source-rate 20000
```

The calibration recovers what was simulated:

| Quantity | Simulated | Recovered |
| --- | --- | --- |
| C10 | −1000 Å | −999 ± 12 Å |
| Rotation | −15° | −14.8 ± 0.6° |
| Columns | flipped | flipped |
| Disk centre | | to a pixel |

The angular sampling is derived from the nominal semiangle (0.351 for 0.35 mrad/px).
`calibration.png` shows each step. In the viewer:
1. Switch on **fit aberrations**: the fit appears beside the sliders.
2. Move the C10 slider away from the target and watch the image and its spectrum degrade.
3. Switch on **apply fit** and watch it come back.

With a GPU host, the same YAML runs the live Holoscan application against DECTRIS's **daqsim**, a
DCU without a detector that can replay recorded series. The [validation records](VALIDATION.md)
show how, under Apptainer as well.

## Setting up the detector

Live4D reads the DCU's Stream2 output and changes no detector setting. Whatever software usually
drives the microscope does the arming. This section says what that software has to do, in the
DCU's SIMPLON REST terms (`http://<DCU>/{detector,stream}/api/<version>/…`; `GET
/detector/api/version/` gives the version). `python -m live4d.parallax.tools.detector_setup` is a
small, standard-library reference client that checks and applies them.

**The stream:**

| Setting | Value |
| --- | --- |
| `stream/config/mode` | `enabled` |
| `stream/config/format` | `cbor` |
| `detector/config/compression` | `bslz4` |
| `detector/config/binning_mode` | `2x2` (96² frames) or off (192²) on an ARINA |
| `filewriter/config/mode` | `disabled`, unless you also want the DCU's HDF5 files |

Set `stream/config/header_appendix` to a map `{"scan_width": NX, "scan_height": NY}` before
arming. Each series then carries its own scan size ([header_appendix keys](../header_appendix.md));
otherwise Live4D uses the YAML's `scan`.

**One frame per scan position.** Every frame must belong to one scan position, in raster order.
The trigger mode decides how the scan generator and the detector stay in step; the
[detector manual](https://www.dectris.com) is the authority on the details.

| How the scan drives the detector | `trigger_mode` | `ntrigger` | `nimages` | Notes |
| --- | --- | --- | --- | --- |
| A pulse at every scan position | `exts` | NY·NX | 1 | The most robust: flyback and line sync cannot shift frames. `detector_setup apply` sets this. |
| A pulse at every line start | `exts` | NY | NX | The detector times each line at `frame_time`, which must equal the dwell. Flyback falls between triggers. |
| The pixel clock gates each exposure | `exte` | NY·NX | 1 | The gate's length is the exposure. |
| No trigger cable: the scan starts with the detector | `ints` | 1 | NY·NX | Dwell = `frame_time`, and no positions without a frame (flyback) in the raster, or frames drift off their positions. daqsim works this way. |

**Frame time and count time:**
- `frame_time` is the time per frame (8.334 µs is 120 kHz).
- `count_time` is the frame time minus `detector_readout_time`.
- With a trigger per position, the dwell may be a little longer than the frame time.

**Every scan:**
1. **Start Live4D first** and wait for `[holoscan] ready`.
2. **Arm** (`PUT detector/api/<v>/command/arm`). The DCU then sends the series' START, which tells
   Live4D the frame size and the scan.
3. **Start the scan.**
4. **Disarm** when it has finished (`command/disarm`). The DCU then sends END, and Live4D reports
   completeness and saves.

```bash
DCU=http://<dcu-ip>; V=1.8.0; J='Content-Type: application/json'
curl -X PUT $DCU/detector/api/$V/config/trigger_mode -H "$J" -d '{"value": "exts"}'
curl -X PUT $DCU/detector/api/$V/config/ntrigger -H "$J" -d '{"value": 65536}'
curl -X PUT $DCU/detector/api/$V/config/nimages -H "$J" -d '{"value": 1}'
curl -X PUT $DCU/stream/api/$V/config/header_appendix -H "$J" \
  -d '{"value": {"scan_width": 256, "scan_height": 256}}'
curl -X PUT $DCU/detector/api/$V/command/arm
#   … start the scan on the scan generator, wait for it to finish …
curl -X PUT $DCU/detector/api/$V/command/disarm
```

The DCU's ZMQ socket hands each frame to one connected reader. While Live4D (or a recording)
runs, **nothing else may read the stream**, or each reader gets part of the frames.

## Commissioning: calibrate once per configuration

The rotation between the scan and the detector, the column flip, the disk centre and the angular
sampling depend on the camera length, the binning and the scan rotation, not on the specimen.
Measure them once per configuration:
- **Scan size:** the size you will use.
- **Defocus:** a few hundred Å, so each bright-field pixel's image moves by a few scan pixels at
  the disk edge.
- **Area:** an **aperiodic** one, such as an amorphous support, particles on a film, or a specimen
  edge.

```bash
# record one series from the DCU (start this, then arm and scan), and calibrate it
python -m live4d.parallax.tools.commission --session sessions/2026-12-01 \
  --endpoint tcp://<dcu-ip>:31001 --energy 300000 --semiangle 25 --scan-sampling 1.5 \
  --template pipeline.yaml

# or calibrate a recording made earlier (tools/record_dstream.py, or any .dstream / .npy)
python -m live4d.parallax.tools.calibrate scan.dstream --energy 300000 --semiangle 25 \
  --scan-sampling 1.5 --out sessions/2026-12-01/cal --template pipeline.yaml
```

You can put detector orientation aliases in the template's `parallax:` block. Commissioning
uses them to choose the fit handedness and rotation twin; the same entries are preserved in
`pipeline.yaml` and resolved when the live parallax config loads:

```yaml
parallax:
  ARINA_commercial: true       # true → flip_cols false; false (prototype) → true
  ARINA_direction: left_to_column  # left_to_column → 0° twin; right_to_column → 180° twin
```

The generated `rotation` remains the measured angle on the chosen twin, not necessarily exactly
0° or 180°. Without commissioning, the direction entry selects the equivalent representation
of the configured rotation (including the matching C10/C12 sign change), so the aliases also
affect direct live runs. See the [parallax settings reference](GUIDE.md#arina-orientation-aliases).

**What it measures** (from the frames alone):
- the bright-field disk's centre and radius, and the flagged and hot pixels;
- the angular sampling, if you don't give `--angular-sampling`: the nominal semiangle over the
  fitted radius, so C10 and C12 scale with any error in the nominal semiangle;
- the **descan**: the disk's drift over the scan, which the live reconstruction assumes is
  none (after Lorenzen et al., bioRxiv 2026);
- the shift fit of C10, C12/φ12, the rotation and the column flip, with bootstrap errors and a
  check by the variance loss.

**What it writes:**
- `calibration.yaml`: the `scan:` and `parallax:` blocks;
- `calibration.png`: the diagnostics;
- with `--template`, `pipeline.yaml`: your template with those blocks merged in.

**The verdict.** A fit is valid when:
- its rms residual is below 0.5 scan px;
- the rotation is known to better than 1°;
- the fitted shifts align the images better than no shifts do.

When the fit is not valid, the YAML is written with `enabled: false`. The tool says why, and
what to record instead, and exits with status 2. A periodic crystal near focus, for example SrTiO₃
on zone axis, does not calibrate. Its virtual bright-field images are not rigidly shifted copies
(bend contours, dynamical diffraction). Calibrate on an amorphous area at the same camera length,
keep the rotation, flip and centre, and set the defocus from the live image. Lattice refinement
(`--refine-lattice`) is opt-in: on a busy specimen it can lock onto a narrow spike.

## The live run

```bash
docker build -f docker/Dockerfile.holoscan --target parallax \
  --build-arg CUDA_ARCHITECTURES=86 -t live4d:parallax .         # 86: A40; 90: H100
docker run --rm --gpus all --network host --ulimit memlock=-1:-1 --ulimit stack=33554432 \
  -v "$PWD/pipeline.yaml:/etc/live4d.yaml:ro" -v "$PWD/out:/data" \
  live4d:parallax --config /etc/live4d.yaml
```

With `execute: mode: service` one graph serves every scan until Ctrl-C. The viewer
(`viewer_port`, e.g. 8050; from another computer use `ssh -L 8050:127.0.0.1:8050 host`) shows
the phase-flipped parallax image by default, and OBF on request:

- **Sliders:** C10, C12 (as two Cartesian components, like stigmators) and the rotation. With
  `accumulate: latest` a change re-renders every frame held at once.
- **The power spectrum:** what to watch while tuning. Astigmatism shows as streaks or elliptical
  rings, a wrong defocus as rings out of place. In focus at the target the rings are round and
  continuous.
- **OBF:** choose it in the channel list (with `accumulate: latest`). Tick **OBF weights** to
  build its weights in advance.
- **Autotune:**
  - **fit aberrations** fits C10, C12 and the rotation to the frames held every
    `autotune_every` seconds, and shows the fit ± its error beside each slider.
  - **apply fit** also moves the sliders to a valid fit that moved past its threshold (a
    quarter depth of field in C10, 0.1° in rotation, 2 Å in C12, or 2σ).
  - Moving a slider by hand turns **apply fit** off again.

![Autotune following the microscope's focus](images/autotune_walk.png)

*Autotune in follow mode on a focus walk: a Gd₂O₃ recording, each pass re-rendered at another
microscope C10, replayed by daqsim at 40 kHz into Live4D on an A40.*
- *(a) The microscope's C10, each fit and the C10 in use.*
- *(b) The rotation.*
- *(c–e) The live image in focus, just after the microscope moved, and after follow.*
- *(f) Their radial power spectra.*

*Manuscript in preparation; the data and the script are described in
[the validation records](VALIDATION.md).*

**Two ways to use autotune:**
- **Measure only.** Turn the microscope until the fit matches the target, as with the image and
  its spectrum, but with a number to aim at.
- **Follow.** The reconstruction keeps up with whatever the microscope does. Each application
  restarts OBF's coverage of the frames held, so tune first, then watch OBF.

**Where it fails:**
- It measures whatever dominates the low spatial frequencies. On particles on a support film
  that is the film, 30–80 Å from the particles.
- It fails near focus and on periodic crystals near focus. Such fits are shown as not valid and
  are never applied.
- With `autotune_rows` it fits only the newest rows. It then follows faster, but each fit sees
  a different part of the field and its local defocus.

```yaml
parallax:
  accumulate: latest
  autotune: measure          # off | measure | follow; the viewer's switches change it
  autotune_params: [c10, c12, rotation]   # what follow may apply
  autotune_every: 2.0        # s between fits
  autotune_rows: 0           # 0: the whole field; N: the N newest rows
  autotune_share: 0.25       # share of the branch's time, like obf_share
```

## For shadow-montage users

The shadow montage (Seifer et al.) is parallax at a particular synchronization: each detector
pixel's shift is exactly one output pixel. Its conventions map onto parallax settings:

| Shadow montage | Live4D `parallax:` |
| --- | --- |
| synchronization Ns (may be fractional) | `sync: Ns`. It sets `upsampling: Ns` should be around 4-8 and \|C10\| = `scan_sampling` / (Ns · `angular_sampling`·10⁻³), keeping the sign of `defocus`. |
| count-averaged tiles, no mean removal | `normalize: true`, `dc_correct: false` |
| tiles at rounded centres | fractional upsampling rounds each position to its pixel, as the montage rounds its tile centres |
| scatterers dark, both defocus signs | `phase_flip_polarity: bright_field` (OBF is shown with the same sign) |
| overfocus low-q crossover | `phase_flip_keep_amplitude: auto` (q_c = 1/√(4λ\|C10\|)) or a q_c in 1/Å. The montage's own q_bf is its bf diameter over the canvas size |
| the four orientation cases | the sign of C10 and `flip_cols` (plus any `rotation`) |
| the bilinear resize of the output | `render_bin: B` averages B×B blocks to improve contrast and fit the display resolution |

```yaml
parallax:
  sync: 6                    # Ns
  render_bin: 3
  defocus: -1                  # only its sign is used with sync
  normalize: true
  dc_correct: false
  phase_flip_polarity: bright_field
  phase_flip_keep_amplitude: auto
  ARINA_commercial: true   
  ARINA_direction: left_to_column #or right_to_column according to installed position
```

On the Gd₂O₃ recording at Ns = 700/127 (fractional), Live4D's image equals a port of the
montage's own code to 2×10⁻⁷ in the interior, offline and live through daqsim (validation
records). The montage pads its canvas while Live4D wraps on the scan torus, so the two differ only
within one shift of the edges.

## Troubleshooting

- **`batch has no matching START` / nothing appears:** Live4D started after the detector was
  armed, so it missed START. Disarm, start Live4D, wait for `[holoscan] ready`, then arm again.
- **Stale frames from an earlier series:** a series left armed, or aborted without disarming,
  can leave frames on the DCU. Disarm before stopping anything; if in doubt, disarm and arm again.
- **Stop Live4D only after disarming.** A finite run waits for END. Ctrl-C saves partial results
  and reports them incomplete.
- **Fewer frames than positions:** another program reads the stream (one reader at a time), or
  one ZMQ connection can't carry the rate. One connection carried about 55,000 real binned frames
  a second from daqsim, so faster scans need RDMA.
- **A blurred or doubled image whatever the defocus:** the rotation, the flip or the centre is
  wrong. Calibrate (above) and check `calibration.png`.
- **The image sharpens at the wrong sign of defocus:** C10 is negative for underfocus here, as
  in abTEM. quantem's `defocus` keyword is −C10.
- **`render_bin B must divide the … output grid`:** pick a B that divides round(N·upsampling).

## Contributing

- **Layout:** numerics in `live4d/algorithms/` (no Holoscan imports, testable on a laptop);
  scheduling and GPU buffers in the operators (`live4d/processing.py`); lifecycle, viewer, tuning
  and tools in `live4d/parallax/`. [AGENTS.md](../../AGENTS.md) has the rules.
- **The rules that matter most:**
  - Tune and step only inside the parallax callbacks, on the runtime stream. OBF and autotune
    are stepped trackers without threads.
  - Support both image sizes (96² and 192²) and size changes between series.
  - Reject frames that disagree with START.
  - Handle empty and partial batches.
- **Tests:** `python -m pytest holoscan_pipeline/tests/parallax` on any machine. The whole of
  `holoscan_pipeline/tests` needs the image and a GPU. After a CLI change, regenerate the
  reference with `python -m live4d.parallax.scripts.gen_cli_reference`.
- **Performance:** a change to the live path ends with the stress test in AGENTS.md: 120,000
  frames a second, 96² binned, for 30 s. The [validation records](VALIDATION.md) show how it
  was run with daqsim and a paced single-socket sender, and what to report.
