# Training check: evaluating the micrograd engine on a training expression

Generated 2026-12-09 by `scripts/training_report.py`.

## What this does

This runs the model training over a given number of steps and learning rate

## Environment

- Python 3.12.13 on Darwin arm64

## Configuration

- Steps: 10, 50, 100
- Learning Rates: 0.01, 0.05, 1.0
- Seeds: random.Random(0), so every case is reproducible


## Conclusion

- Minimum loss calculated: **0.0053**
- Learning rate for minimum loss: **0.05**
- Step at minimum loss: **100**
- Best run producing minimum loss: **100** steps

## Anomalies

- these runs ended above their minimum loss.

| learning_rate | min_loss | min_steps | final_loss | total_steps |
| ------------- | -------- | --------- | ---------- | ----------- |
| 1.0000        | 5.9261   | 1         | 8.0000     | 10          |
| 1.0000        | 5.9261   | 1         | 8.0000     | 50          |
| 1.0000        | 5.9261   | 1         | 8.0000     | 100         |

## Full Report

Total Steps = 10

| step_count | loss   | learning_rate |
| ---------- | ------ | ------------- |
| 0          | 7.7298 | 0.01          |
| 10         | 3.9580 | 0.01          |
| 0          | 7.7298 | 0.05          |
| 10         | 0.1978 | 0.05          |
| 0          | 7.7298 | 1.0           |
| 10         | 8.0000 | 1.0           |

Total Steps = 50

| step_count | loss   | learning_rate |
| ---------- | ------ | ------------- |
| 0          | 7.7298 | 0.01          |
| 10         | 3.9580 | 0.01          |
| 20         | 1.1492 | 0.01          |
| 30         | 0.5212 | 0.01          |
| 40         | 0.2803 | 0.01          |
| 50         | 0.1752 | 0.01          |
| 0          | 7.7298 | 0.05          |
| 10         | 0.1978 | 0.05          |
| 20         | 0.0508 | 0.05          |
| 30         | 0.0266 | 0.05          |
| 40         | 0.0175 | 0.05          |
| 50         | 0.0129 | 0.05          |
| 0          | 7.7298 | 1.0           |
| 10         | 8.0000 | 1.0           |
| 20         | 8.0000 | 1.0           |
| 30         | 8.0000 | 1.0           |
| 40         | 8.0000 | 1.0           |
| 50         | 8.0000 | 1.0           |

Total Steps = 100

| step_count | loss   | learning_rate |
| ---------- | ------ | ------------- |
| 0          | 7.7298 | 0.01          |
| 10         | 3.9580 | 0.01          |
| 20         | 1.1492 | 0.01          |
| 30         | 0.5212 | 0.01          |
| 40         | 0.2803 | 0.01          |
| 50         | 0.1752 | 0.01          |
| 60         | 0.1217 | 0.01          |
| 70         | 0.0908 | 0.01          |
| 80         | 0.0714 | 0.01          |
| 90         | 0.0582 | 0.01          |
| 100        | 0.0487 | 0.01          |
| 0          | 7.7298 | 0.05          |
| 10         | 0.1978 | 0.05          |
| 20         | 0.0508 | 0.05          |
| 30         | 0.0266 | 0.05          |
| 40         | 0.0175 | 0.05          |
| 50         | 0.0129 | 0.05          |
| 60         | 0.0101 | 0.05          |
| 70         | 0.0083 | 0.05          |
| 80         | 0.0070 | 0.05          |
| 90         | 0.0060 | 0.05          |
| 100        | 0.0053 | 0.05          |
| 0          | 7.7298 | 1.0           |
| 10         | 8.0000 | 1.0           |
| 20         | 8.0000 | 1.0           |
| 30         | 8.0000 | 1.0           |
| 40         | 8.0000 | 1.0           |
| 50         | 8.0000 | 1.0           |
| 60         | 8.0000 | 1.0           |
| 70         | 8.0000 | 1.0           |
| 80         | 8.0000 | 1.0           |
| 90         | 8.0000 | 1.0           |
| 100        | 8.0000 | 1.0           |