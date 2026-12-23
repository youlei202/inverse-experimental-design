# Predictions for the B200 power study

This English summary describes the GPU comparison in section S6. The original acquisition manifests identify the historical files. A new measurement series uses its own calibration and local manifests.

Select two cuts on 210 calibration windows from card A. Each new validation series has 20 blocks of 35 windows. Within each block, shuffle 25 controls, five light targets and five heavy targets. The controls include one light, 23 routine and one heavy window. Retain all windows, including late slots.

For both targets the allowable false alarm rate is 5%, the required power is 90% and the maximum power loss from the eight-bin optimum is ten percentage points. Check the joint conditions in the pooled validation table and at least 16 blocks on each device.

The original calibration selected 275 and 405 W. The dedicated bit and the shared three-label rule predict 100% power at 4% false alarms. The common flag for either extreme, with rejection probability 0.55 on a flag, predicts 55% power at 4.4% false alarms. The bound for any randomized common bit predicts a worst loss of at least 37.5 percentage points. Using the full allowance gives the comparison rule with rejection probability 0.625 on a flag.

For a separate control analysis, retain only routine windows in the background. The same combined flag should then detect either target without false alarms.
