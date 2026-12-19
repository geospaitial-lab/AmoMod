This repository contains the code for the experiments performed in AmoMod: An Amodal, Modifiable Dataset for Land Cover
Segmentation.

# Installation
Clone this repository:
```
git clone https://github.com/geospaitial-lab/AmoMod.git
```
Install the requirements:
```
pip install -r requirements.txt
```

# Usage
This repository uses [Hydra](https://hydra.cc/docs/intro) to configure training. The folder [/config](config) contains
the configurations for all components and the predefined experiments.

## Downloading the dataset
The AmoMod dataset must be downloaded from [Huggingface](https://huggingface.co/datasets/geospaitial-lab/AmoMod/) before using this repository.

## Training
To train the baseline model on AmoMod, execute the following command from this repositories base directory:
```
python src/train.py \
save_dir='<Path to save models to>' \
experiment=<Name of the experiment without .yaml> \
+dataset.path='<Path to the downloaded dataset>'
```
Experiments can be selected from [config/experiment](config/experiment).
With [Hydra Multi-Run](https://hydra.cc/docs/tutorials/basic/running_your_app/multi-run/#--multirun--m-from-the-command-line) syntax, multiple experiments can be started at once.

Optionally, the following can be added to the command to log to [Weights & Biases](https://wandb.ai/site/) during training.
```
+settings.logger.name=wandb \
+settings.logger.project=<Project name>
```
In this case, the environment variable 'WANDB_API_KEY' must be set and contain the API key.
Environment variables from a file named '.env' and located in the project directory will be automatically loaded.

### Output
The trained models are saved with the following structure:
```
<save_dir>
└── smp_model
    └── amomod
        └── <Timestamp>
            ├── <specified options (experiment=<experiment_name>, maybe more)>
            │   ├── .hydra
            │   │   ├── config.yaml
            │   │   ├── hydra.yaml
            │   │   └── overrides.yaml
            │   ├── models
            │   │   └── epoch=<Epoch>-step=<Step>-<Metric>=<Value>.ckpt
            │   └── train.log
            └── multirun.yaml
```

## Evaluation

Trained models can be evaluated with the following command:
```
python src/evaluate.py \
save_dir='<Path to save evaluation results to>' \
ckpt='<Path to the .ckpt-file to evaluate>' \
+dataset.path='<Path to the downloaded dataset>'
```
With [Hydra Multi-Run](https://hydra.cc/docs/tutorials/basic/running_your_app/multi-run/#--multirun--m-from-the-command-line) syntax, multiple models can be evaluated at once.

### Output
Evaluation results are saved with the following structure:
```
<save_dir>
└── smp_model
    └── amomod
        └── <Timestamp>
            └── <specified options (experiment=<experiment_name>, maybe more>
                └── <Name of the .ckpt-file>
                    └── <amomod>  
                        ├── .hydra
                        │   ├── config.yaml
                        │   ├── hydra.yaml
                        │   └── overrides.yaml
                        ├── confusion_matrix.png
                        ├── evaluate.log
                        ├── multirun.yaml
                        └── results.json 
                    ...
```
The file `results.json` contains the evaluation results.
