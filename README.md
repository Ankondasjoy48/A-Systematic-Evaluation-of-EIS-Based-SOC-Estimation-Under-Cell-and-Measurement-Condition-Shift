# A-Systematic-Evaluation-of-EIS-Based-SOC-Estimation-Under-Cell-and-Measurement-Condition-Shift
Code for "Beyond Random Splits": tests how well EIS-based battery state-of-charge estimation generalizes to unseen cells and measurement conditions, comparing raw spectra, circuit-model and physics-inspired features across five validation protocols.
# Beyond Random Splits: EIS-Based SOC Estimation Under Cell and Measurement-Condition Shift

Machine-learning models that estimate battery state of charge (SOC) from electrochemical impedance spectroscopy (EIS) are often tested on random data splits. This project measures how much accuracy they lose on unseen cells, excitation amplitudes and rest times.

**Data:** 240 spectra from four Molicel INR-21700-P42A cells, at 4 SOC levels, 5 amplitudes and 3 rest times ([Balasubramanian et al., Mendeley Data](https://doi.org/10.17632/dcbrc4zmc5.2)).

**Features:** raw spectra (RAW), equivalent-circuit parameters (ECM) and physics-inspired descriptors (PHYS).

## Main results

| Protocol | Macro-F1 (RAW+LogReg) | MAE, % SOC (RAW+GPR) |
|---|---|---|
| Random 5-fold (×3) | 0.993 | 2.84 |
| Leave-one-cell-out | 0.901 | 5.22 |
| Leave-one-amplitude-out | 0.979 | 2.96 |
| Leave-one-rest-time-out | 0.924 | 4.97 |
| Unseen cell × amplitude | 0.877 | 5.72 |

- RAW and PHYS outperform ECM on unseen cells.
- Dropping frequencies below 0.03 Hz makes the estimated sweep about 3× faster. It costs 0.003 macro-F1 under random splits, but 0.071–0.097 under shift.

## Limitations

- With only four cells, the 95% intervals for the drops from random splits to leave-one-cell-out and to unseen cell × amplitude include zero.
- All cells were rested. Open-circuit voltage alone reaches macro-F1 = 1.00 here, so EIS adds no classification accuracy for rested cells. Unrested and under-load use is untested.

## Authors

Ankon Das Joy, Arindam Kar, Md Hossam-E-Haider
Department of EECE, Military Institute of Science and Technology, Dhaka
