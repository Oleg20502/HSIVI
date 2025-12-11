#!/bin/bash

export CUDA_VISIBLE_DEVICES=4,5,6,7

python main.py \
    -cc configs/default_colored_mnist.txt \
    --root './' \
    --mode train \
    --n_gpus_per_node 4 \
    --training_batch_size 64 \
    --testing_batch_size 32 \
    --sampling_batch_size 64 \
    --independent_log_gamma dis \
    --f_learning_times 20 \
    --image_gamma use \
    --eta 0.2 \
    --skip_type quad \
    --phi_learning_rate 0.000016 \
    --f_learning_rate 0.000064 \
    --n_discrete_steps 11 \
    --n_train_iters 100000 \
    --pretrained_model ./pretrained_model/model-5-unet.pt \
    --workdir ./work_dir/colored_mnist_11steps \
    --master_address 127.0.0.1 \
    --master_port 6987


# Training with 5 steps (use the 10-step checkpoint as pretrained model)
# Uncomment the following after training the 10-step model:
# python main.py \
#     -cc configs/default_colored_mnist.txt \
#     --root './' \
#     --mode train \
#     --n_gpus_per_node 1 \
#     --training_batch_size 64 \
#     --testing_batch_size 32 \
#     --sampling_batch_size 64 \
#     --independent_log_gamma dis \
#     --f_learning_times 20 \
#     --image_gamma use \
#     --eta 0.2 \
#     --skip_type quad \
#     --phi_learning_rate 0.0000016 \
#     --f_learning_rate 0.0000008 \
#     --n_discrete_steps 6 \
#     --pretrained_model ./work_dir/colored_mnist_10steps/checkpoints/checkpoint_50000.pth \
#     --n_train_iters 100000 \
#     --workdir ./work_dir/colored_mnist_5steps \
#     --master_address 127.0.0.1 \
#     --master_port 6987

