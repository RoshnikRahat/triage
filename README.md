## Running Things 

The codebase uses [Hydra](https://github.com/facebookresearch/hydra) for experiment management. Below is an example of how to train a model with the hydra syntax. You can easily swap-in any config / model / dataset as needed. 

```
python src/run_training.py --multirun \
    training=sft_pairwise \
    model=base/qwen3_4b \
    training_dataset=sft/reddit/reddit
```

For evalaution, we call different script, but its simialarly built on Hydra and you can easily swap in different models and datasets for eval. 
What's nice is you can just list models as shown below and it will run them in a loop! 

```
python src/run_inference.py --multirun \
    mode=rerank/reward \
    model=base/reward_qwen3_4b,base/reward_qwen3_8b \
    dataset@mode.dataset=$DATASET
```
