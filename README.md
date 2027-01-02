
# CEREBRA-CONNECT – ENIGMA

## Project Overview

CEREBRA-CONNECT explores EEG-based brain signal analysis using deep learning techniques. This repository contains the ENIGMA implementation for associating EEG signals with visual image representations.

## Experiment Details

- **Dataset:** Alljoined-1.6M
- **Subject:** sub-02
- **Model:** ENIGMA
- **Task:** EEG-based image retrieval
- **Framework:** PyTorch
- **Evaluation:** Top-K retrieval accuracy

## Experimental Results

Evaluation performed using 200 test candidates.

| Metric | Accuracy |
|---|---:|
| Top-1 | 1.0% |
| Top-5 | 4.5% |
| Top-10 | 7.5% |
| Top-20 | 14.5% |
| Top-50 | 35% |
| Top-100 | 55.5% |

These results represent the current experimental checkpoint.

## Installation

```bash
conda env create -f environment.yml
conda activate enigma
```

## Running the Experiment

```bash
python evaluate_retrieval.py
```

To generate the retrieval demonstration:

```bash
python demo_retrieval.py
```

## Configuration

The current experiment uses:

`configs/alljoined_sub02.json`

## Project Outputs

- `ENIGMA_Retrieval_Accuracy.png`
- `ENIGMA_Sample_31.png`
- `ENIGMA_Sample_89.png`
- `ENIGMA_Combined_Demo.png`
- `ENIGMA_RESULTS.txt`

## License

See the LICENSE file for details.
