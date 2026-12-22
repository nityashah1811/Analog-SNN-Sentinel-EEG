# Sentinel v1 (fold 0)

18 channels, 16 LIF neurons, 1 leaky output, 592 weights (537 nonzero). Encoder averaging time: 10 minutes.

Main setting: **Vref = 1.076 V**, chosen on validation patients (chb05, chb07, chb15, chb20) for 20% false wake time.

Test patients: chb02, chb12, chb18, chb22 (39 seizures, 122.6 hours), never used for training or for choosing Vref.

| Result at the main setting | Value |
|---|---|
| Seizures caught | 35 of 39 (89.7%) |
| Same amount of random alarms would catch | about 30 of 39 |
| False wake time | 11.2% |
| False alarms per hour | 11.5 |
| Median delay | 9 s |
| With simulated circuit errors (5 chips) | 90.3% on average, 79.5% worst chip |

This is one fold of five, so it is an early result.
