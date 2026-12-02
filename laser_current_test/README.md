# Laser-current modulation test

Measures **K = ∂f/∂I**, how many hertz the Mx oscillation moves per microampere of laser current. It is the single number that decides whether laser current noise causes the 1/f rise in the frequency readings:

| K (Hz/µA) | What it means |
| --- | --- |
| about 0.05 | Only the amplitude (power) paths act. Laser current noise is not the cause. |
| about 5 | Best estimate of the noise model: the wavelength moves the light shift. Laser current is then about 4 % of the measured noise power at 1 Hz and a third of it at 10 Hz. |
| 20–26 or more | Laser current noise explains most of the 1/f rise (for driver noise as measured on 19 Nov, voltage taken as proportional to current). |

The ATtiny's UART is not wired out on this board, so the PC cannot step the current. Instead the ATtiny firmware switches it itself (`ENABLE_CURRENT_MOD`), and the script finds that square wave in the frequency log. No connection between the two is needed.

## 1. Build the test firmware

In `MICROCHIP MCU FIRMWARE/PID_MCU_PP1.X/config.h`:

```c
#define ENABLE_LASER_RAMP   0
#define ENABLE_LASER_SCAN   0
#define ENABLE_CURRENT_MOD  1
#define LOOP_DELAY_MS       300   /* optional: keeps the PI integral gain per second close to the ramp-on build */
```

Leave `ENABLE_HOST` and `ENABLE_HEATER_TEST` at 0. Build and flash as usual (`./build-flash.sh`). The default schedule is a 0.8 s square wave, ±0, ±4, ±8 and ±16 codes for 60 s each, repeating (±0.18, ±0.37 and ±0.73 µA; about ±25, ±49 and ±98 MHz of laser frequency). The firmware README section "Laser-current modulation test" lists the settings.

## 2. Check the modulation is on

With the board warm and the Mx oscillating, look at V_PD2 (laser monitor) AC-coupled on a scope. In the ±16-code block it shows a ±0.13 % square wave at 1.25 Hz (±2.6 mV if V_PD2 sits at 2 V). A log with no modulation in it gives a meaningless "not found", so do this first.

## 3. Record the frequency

Either source works:

- **Bench counter**, as for `DataLogA_20261005_114543.csv`: one reading per line. Give the reading rate with `--fs`, or let the script take it from the 50 Hz line (`--fs auto`, the default).
- **STM32 stream** with time stamps: two columns, `Time_s,Frequency_Hz`.

Record at least 10 minutes (two and a half passes of the schedule). Start recording at least 20 s after the ATtiny resets (`MOD_LEAD_S`). Periods from before that, or with lost lock, are found and dropped, but a clean start is better.

## 4. Analyse

```bash
python3 laser_current_modulation_test.py analyze run.csv
```

The script writes `run_currentmod.png` and `run_currentmod.json` beside the log and prints:

- the modulation it found (period and the ATtiny clock error), or the smallest K the record could have revealed;
- K with its error and sign: positive means the frequency rises with current;
- the response for each step size, to check linearity;
- the equivalent peak light shift, and how much of the 5 Oct noise at 1 Hz and 10 Hz that K accounts for, under both readings of the driver measurement.

If you changed the firmware schedule, pass the same values: `--period 0.8 --block-cycles 75 --amps 0,4,8,16`.

## 5. Optional: map K against laser temperature

The light shift is dispersive in the laser detuning, so K changes size, and sign, as the laser moves across the line, while the amplitude paths barely change. Repeat the run at three or four laser temperature set points around `TARGET_LASER` (for example 20–40 counts apart), then analyse them together:

```bash
python3 laser_current_modulation_test.py analyze sl4680.csv sl4700.csv sl4720.csv \
    --label "SL 4680" --label "SL 4700" --label "SL 4720" --out k_vs_temperature
```

K follows the slope of the dispersion curve: it is largest where the light shift crosses zero, and changes sign one optical half-width either side, where the light shift itself peaks. The set point with the largest |K| therefore marks the light-shift zero, and that |K| gives the peak light shift, A_LS = |K|·Γ_opt / (2|dν/dI|). Those are the two numbers the noise model has to assume.

## Dry run

```bash
python3 laser_current_modulation_test.py plan
python3 laser_current_modulation_test.py simulate sim.csv --K 5.3
python3 laser_current_modulation_test.py analyze sim.csv
```

`plan` prints the expected step and its significance for each scenario. With the 5 Oct noise, one period scatters by 0.25 Hz, so a 10 min run gives σ(K) ≈ 0.02 Hz/µA. `simulate` writes a log with that noise, the 50 Hz line, an ATtiny clock error and an arbitrary start. These were checked:

| Simulated K (Hz/µA) | Log | Recovered |
| --- | --- | --- |
| +5.3 | counter, 10 min | +5.314 ± 0.031 |
| −26 | 2 kS/s stream, 400 s, starts inside the hold | −25.92 ± 0.04 |
| +12 | counter, starts inside the hold | +12.005 ± 0.056 |
| −3 | counter | −2.956 ± 0.026 |
| 0.054 | counter, 20 min | not found, K < 0.14 |

`example_simulated_report.png` is the report for the first, second and last of these, analysed together.

## Limits

- K is measured at the operating point of the run. A different laser temperature, current or field moves it (section 5).
- Converting K into a share of the 1/f noise uses the driver spectrum measured on 19 Nov, which also carries the open question of what that voltage represents. Measuring δI directly (or V_PD2's noise for RIN) would close it.
- Amplitude and wavelength paths are not separated by one run; K is their sum. At 0.05 Hz/µA the amplitude paths are below what one run resolves.
- Needs numpy and matplotlib only.
