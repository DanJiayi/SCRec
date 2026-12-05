
CUDA_VISIBLE_DEVICES=0 python main.py \
    --model=CSA \
    --category=Beauty \
    --lr=0.01 \
    --temperature=0.03 \
    --n_codebook=32

CUDA_VISIBLE_DEVICES=0 python main.py \
    --model=CSA \
    --category=Sports_and_Outdoors \
    --lr=0.01 \
    --temperature=0.03 \
    --n_codebook=16 \
    --code_weight_tau=2.0

CUDA_VISIBLE_DEVICES=0 python main.py \
    --model=CSA \
    --category=Toys_and_Games \
    --lr=0.01 \
    --temperature=0.03 \
    --n_codebook=16 \
    --code_weight_tau=2.0



# Deprecated: --contrastive_alpha / --manifold_beta / --manifold_c were removed
# together with the two alignment losses.
# CUDA_VISIBLE_DEVICES=0 python main.py \
#     --model=CSA \
#     --category=Toys_and_Games \
#     --lr=0.01 \
#     --temperature=0.03 \
#     --n_codebook=16 \
#     --code_weight_tau=2.0