# NOTE: method.csa_contrastive_alpha / csa_manifold_beta / csa_manifold_c were
# removed together with the InfoNCE contrastive and hyperbolic manifold losses.
# `+use_csa=True` is still accepted but is now a no-op: the CSA module is no
# longer instantiated, so `_csa` runs are identical to their plain counterparts.

#--------------------------------liger--------------------------------
python run.py \
    dataset=amazon \
    dataset.name=Beauty \
    +dataset.embedding_suffix="_new" \
    +dataset.embedding_file_model=sentence-t5-base \
    seed=42 \
    device_id=0 \
    method=setting \
    test_method=liger \
    experiment_id="liger_Beauty"

python run.py \
    dataset=amazon \
    dataset.name=Sports_and_Outdoors \
    +dataset.embedding_suffix="_new" \
    +dataset.embedding_file_model=sentence-t5-base \
    seed=42 \
    device_id=0 \
    method=setting \
    test_method=liger \
    experiment_id="liger_Sports_and_Outdoors"

python run.py \
    dataset=amazon \
    dataset.name=Toys_and_Games \
    +dataset.embedding_suffix="_new" \
    +dataset.embedding_file_model=sentence-t5-base \
    seed=42 \
    device_id=0 \
    method=setting \
    test_method=liger \
    experiment_id="liger_Toys_and_Games"

#--------------------------------tiger--------------------------------

python run.py \
    dataset=amazon \
    dataset.name=Beauty \
    +dataset.embedding_suffix="_new" \
    +dataset.embedding_file_model=sentence-t5-base \
    seed=42 \
    device_id=0 \
    method=base \
    test_method=tiger \
    experiment_id="tiger_Beauty"

python run.py \
    dataset=amazon \
    dataset.name=Sports_and_Outdoors \
    +dataset.embedding_suffix="_new" \
    +dataset.embedding_file_model=sentence-t5-base \
    seed=42 \
    device_id=0 \
    method=base \
    test_method=tiger \
    experiment_id="tiger_Sports_and_Outdoors"

python run.py \
    dataset=amazon \
    dataset.name=Toys_and_Games \
    +dataset.embedding_suffix="_new" \
    +dataset.embedding_file_model=sentence-t5-base \
    seed=42 \
    device_id=0 \
    method=base \
    test_method=tiger \
    experiment_id="tiger_Toys_and_Games"