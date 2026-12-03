# Predicting-and-controlling-network-resilience-through-local-dynamics
This is the complementary repository of the paper "Predicting and controlling network resilience through local dynamics"


## Installation 

### Environment

- Tested OS: Linux
- Python >= 3.8

To install the required packages, run:

```bash
pip install -r requirements.txt
```

### Data availability

You can access the data from [Google Drive link]([https://drive.google.com/drive/folders/1kKmsI84EWjDOBRXv_e5xaXhE0552LhoG?usp=drive_link](https://drive.google.com/drive/folders/1kKmsI84EWjDOBRXv_e5xaXhE0552LhoG?usp=drive_link)). 

Download the data and put it into the `data` folder.

## Training
To train a model for mutualistic networks, run:

```bash
python run_synthesis.py --mech 1
```

while gene regulatory dynamic and neuronal dynamic correspond to 2 and 3, respectively.

## Testing
We provide a test case for mutualistic dynamic. First, navigate to the `demo` folder. The experiments are divided into two parts:

(1) Functional recovery experiment: First, run `real_test.py` to obtain `mech1_model_guided_simulation_results.pkl`, and then navigate to the `plot` subfolder to generate the Figure 3(d)-(f) of the main text of our manuscript.

(2) Resilience inference experiment: First, run `run_multiple_evals.sh` to obtain `summary_table.xlsx`, and then navigate to the `plot` subfolder to generate the Figure 6 of the main text of our manuscript.


