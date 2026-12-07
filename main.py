
import argparse

from genrec.pipeline import Pipeline
from genrec.utils import parse_command_line_args


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='CSA', help='Model name')
    parser.add_argument('--dataset', type=str, default='AmazonReviews2014', help='Dataset name')
    parser.add_argument('--checkpoint', type=str, default=None, help='Checkpoint path')
    # Add support for the cache_dir argument
    parser.add_argument('--cache_dir', type=str, default=None, help='Cache directory path')
    # Add support for the text_embedding_dim argument
    parser.add_argument('--text_embedding_dim', type=int, default=None, help='Text embedding dimension for PCA')
    # MLoRA / User-SID KV switches (override config.yaml when given)
    def str2bool(v):
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() not in ('false', '0', 'no', 'off', 'none')
    parser.add_argument('--use_mlora', type=str2bool, default=None,
                        help='Enable MLoRA crowd-specific adapters (overrides config.yaml)')
    parser.add_argument('--use_user_kv', type=str2bool, default=None,
                        help='Enable user-SID global K/V tokens (overrides config.yaml)')
    # Learnable crowd soft-clustering switch (overrides config.yaml when given)
    parser.add_argument('--use_crowd_cluster', type=str2bool, default=None,
                        help='Enable learnable crowd clustering + gate (overrides config.yaml)')
    # Extra global K/V token switches (override config.yaml when given)
    parser.add_argument('--use_user_vec_global', type=str2bool, default=None,
                        help='Append pre-quantisation user vector as a global K/V token')
    parser.add_argument('--use_group_vec_global', type=str2bool, default=None,
                        help='Append 2048-group mean vector as a global K/V token')
    # Parse epochs explicitly to avoid being missed by parse_command_line_args or affected by override order
    # parser.add_argument('--epochs', type=int, default=None, help='Number of training epochs')
    return parser.parse_known_args()


if __name__ == '__main__':
    args, unparsed_args = parse_args()
    command_line_configs = parse_command_line_args(unparsed_args)
    
    # If cache_dir is specified, add it to the config
    if args.cache_dir:
        command_line_configs['cache_dir'] = args.cache_dir
    
    # If text_embedding_dim is specified, add it to the config
    if args.text_embedding_dim:
        command_line_configs['text_embedding_dim'] = args.text_embedding_dim

    # MLoRA / User-SID KV flags: only override when the user passed them
    # (default None lets config.yaml decide)
    if args.use_mlora is not None:
        command_line_configs['use_mlora'] = args.use_mlora
    if args.use_user_kv is not None:
        command_line_configs['use_user_kv'] = args.use_user_kv
    if args.use_crowd_cluster is not None:
        command_line_configs['use_crowd_cluster'] = args.use_crowd_cluster
    if args.use_user_vec_global is not None:
        command_line_configs['use_user_vec_global'] = args.use_user_vec_global
    if args.use_group_vec_global is not None:
        command_line_configs['use_group_vec_global'] = args.use_group_vec_global

    # # Pass epochs explicitly to guarantee command-line --epochs=N takes effect (highest priority)
    # if args.epochs is not None:
    #     command_line_configs['epochs'] = args.epochs

    pipeline = Pipeline(
        model_name=args.model,
        dataset_name=args.dataset,
        checkpoint_path=args.checkpoint,
        config_dict=command_line_configs
    )
    pipeline.run()
