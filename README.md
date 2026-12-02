# Mx-OPM frequency-noise model

An interactive noise model of the frequency readings of a self-oscillating Mx optically pumped magnetometer (⁸⁷Rb, oscillating at 14.57 kHz), and a laser-current modulation test that measures the laser's coupling ∂f/∂I directly.

**Viewer:** https://npiro.github.io/mx-opm-noise-model/

The viewer follows noise from the laser driver, through the VCSEL and the atoms, around the self-oscillating loop, into the comparator and the timer, and compares the result with a 5-minute frequency log. Its tabs are: noise budget, how noise converts, comparator and timer, laser-current test, measured data, and mathematics.

## Files

| Path | What it is |
| --- | --- |
| `index.html`, `model.js`, `data.json` | The viewer. A static page with no build step. `model.js` holds the model's pure functions and also runs in Node. |
| `laser_current_test/laser_current_modulation_test.py` | Analysis script for the current-modulation test: finds the square wave in a frequency log and fits K = ∂f/∂I. Needs Python 3 with numpy and matplotlib. |
| `laser_current_test/README.md` | Run guide for the test. |

The firmware side of the test is the `ENABLE_CURRENT_MOD` option of the ATtiny temperature and laser controller (`PID_MCU_PP1.X`), which is not in this repository.

## Running locally

The page loads `data.json`, so it has to be served rather than opened as a file:

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000.

To try the test script without hardware:

```bash
cd laser_current_test
python3 laser_current_modulation_test.py simulate sim.csv --K 5.3
python3 laser_current_modulation_test.py analyze sim.csv
```
