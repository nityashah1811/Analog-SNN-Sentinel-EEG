# Analog SNN Sentinel for EEG Seizure Detection

Trains a very small spiking neural network meant to be built as an analog circuit. It watches the EEG all the time and wakes an FPGA when it sees a possible seizure.

**Signal path:** 18-channel EEG → adaptive delta spikes → resistor crossbar → LIF neurons → resistor crossbar → one leaky capacitor → comparator (Vref) → wake the FPGA

## Setup

```
git clone https://github.com/nityashah1811/Analog-SNN-Sentinel-EEG
cd Analog-SNN-Sentinel-EEG
pip install -r requirements.txt
```

Download [CHB-MIT](https://physionet.org/content/chbmit/1.0.0/) (about 46 GB), including the `chbXX-summary.txt` files. The encoded data takes about 16 GB more.

A first trained model is in [`models/sentinel_v1_fold0`](models/sentinel_v1_fold0).

## Run

Replace the `--data` path with your CHB-MIT folder.

1. Encode the EEG (once):

   ```
   python sentinel_snn.py prep --data "C:\path\to\chbmit"
   ```

2. Train one fold as a check:

   ```
   python sentinel_snn.py train --fold-list 0
   ```

3. Train all 5 folds (fold 0 is reused):

   ```
   python sentinel_snn.py train
   ```

4. Find the smallest network that still works (up to 30 models, so run it overnight):

   ```
   python sentinel_snn.py sweep
   ```

5. Compare every finished network:

   ```
   python sentinel_snn.py table
   ```

Progress is saved after every epoch. If a run stops, run the same command again. If you change a training setting, use a new folder, such as `--out runs2`.

To reuse existing folds, add `--folds folds.json`, where the file is a list of patient lists. Keep chb01 and chb21 in the same fold because they are the same person. Run `python sentinel_snn.py --help` for all options.

## Results

Each fold is saved in `runs/c<channels>_h<neurons>/fold<k>/`:

| File | Contents |
|---|---|
| `result.json` | Validation and test results |
| `resistors.csv` | Every resistor value, for LTspice or hardware |
| `circuit.json` | Vref options and circuit values |
| `best.pt` | Trained weights |

In the results table, each row is one Vref setting, chosen on validation patients only. The main setting is `20%`, which allows the FPGA to be woken falsely about 20% of the time, and `catch_all` is set to catch every validation seizure. **False wake time** is the share of non-seizure windows that wake the FPGA.
