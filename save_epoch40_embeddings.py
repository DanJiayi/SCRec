import argparse
import os

import torch

from genrec.pipeline import Pipeline
from genrec.utils import parse_command_line_args
from main import parse_args


def main():
    # 复用现有的命令行解析逻辑（与 main.py 一致）
    args, unparsed_args = parse_args()
    command_line_configs = parse_command_line_args(unparsed_args)

    # 与 main.py 保持一致：把 cache_dir / text_embedding_dim 合并进 config
    if getattr(args, "cache_dir", None):
        command_line_configs["cache_dir"] = args.cache_dir
    if getattr(args, "text_embedding_dim", None):
        command_line_configs["text_embedding_dim"] = args.text_embedding_dim

    # 构建原有 Pipeline（不修改任何已有代码）
    pipeline = Pipeline(
        model_name=args.model,
        dataset_name=args.dataset,
        checkpoint_path=args.checkpoint,
        config_dict=command_line_configs,
    )

    model = pipeline.model  # CSA 实例

    # 标记是否已在第 40 个 epoch 的第一个 batch 保存过
    model._saved_epoch40_batch1 = False

    # 保存原始未绑定方法，用于在补丁中调用
    old_fuse_func = model._fuse_text_modality.__func__

    # 定义带 self 的补丁方法
    def patched_fuse(self, id_embeddings, batch):
        # 先调用原始逻辑
        fused_embeddings, e_sem = old_fuse_func(self, id_embeddings, batch)

        # 只在第 40 个 epoch 的第一个 batch 保存一次
        if getattr(self, "current_epoch", 1) == 40 and not getattr(
            self, "_saved_epoch40_batch1", False
        ):
            B, S, D = id_embeddings.shape
            id_flat = id_embeddings.view(-1, D).detach().cpu()
            e_flat = e_sem.view(-1, D).detach().cpu()

            os.makedirs("debug_embeddings", exist_ok=True)
            save_path = os.path.join("debug_embeddings", "epoch40_batch1_abl4.pt")
            torch.save(
                {
                    "epoch": int(getattr(self, "current_epoch", 40)),
                    "id_embeddings": id_flat,  # (B*S, D)
                    "e_sem": e_flat,  # (B*S, D)
                },
                save_path,
            )
            print(
                f"[DEBUG] Saved id_embeddings and e_sem for epoch 40 first batch to: {save_path}"
            )
            self._saved_epoch40_batch1 = True

        return fused_embeddings, e_sem

    # 运行时 monkey-patch：替换模型的 _fuse_text_modality 方法
    model._fuse_text_modality = patched_fuse.__get__(model, type(model))

    # 像 main.py 一样正常跑完整个 pipeline（训练 + 验证 + 测试）
    pipeline.run()


if __name__ == "__main__":
    main()

