import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE

np.random.seed(0)


def load_embeddings(path: str):
    """Load id_embeddings and e_sem from the saved .pt file."""
    data = torch.load(path, map_location="cpu")
    id_emb = data["id_embeddings"]  # (N, D)
    e_sem = data["e_sem"]  # (N, D)
    return id_emb.numpy(), e_sem.numpy()


def compute_tsne(id_emb: np.ndarray, e_sem: np.ndarray, perplexity: float = 30.0, random_state: int = 42):
    """Run t-SNE on the concatenated embeddings and return 2D coordinates for each group."""
    X = np.concatenate([id_emb, e_sem], axis=0)
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=random_state,
    )
    X_2d = tsne.fit_transform(X)
    n_id = id_emb.shape[0]
    id_2d = X_2d[:n_id]
    e_sem_2d = X_2d[n_id:]
    return id_2d, e_sem_2d


def plot_tsne(id_2d: np.ndarray, e_sem_2d: np.ndarray, output_path: str):
    """Plot t-SNE of code and semantic embeddings on the same figure."""
    plt.figure(figsize=(8, 6), dpi=150)

    # Matplotlib style similar to the screenshot: light grid
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    # Colors and labels
    code_color = "#E64B35"  # reddish
    sem_color = "#4DBBD5"  # bluish

    # 1) 去掉四周少量离群点（按 x / y 分布裁掉两端各 0.5%）
    all_x = np.concatenate([id_2d[:, 0], e_sem_2d[:, 0]], axis=0)
    all_y = np.concatenate([id_2d[:, 1], e_sem_2d[:, 1]], axis=0)

    left_threshold = -100 #150 #-999 #-100 #100 #-40 #np.quantile(all_x, 0)
    right_threshold = 100#100 #999 #100 #150 #40 #50 #np.quantile(all_x, 1)
    bottom_threshold = -150#200 #-999 #100 #0 #-60 #np.quantile(all_y, 0)
    top_threshold = 150#120 #999 #200 #70 #20 #np.quantile(all_y, 1)

    id_mask = (
        (id_2d[:, 0] >= left_threshold)
        & (id_2d[:, 0] <= right_threshold)
        & (id_2d[:, 1] >= bottom_threshold)
        & (id_2d[:, 1] <= top_threshold)
    )
    sem_mask = (
        (e_sem_2d[:, 0] >= left_threshold)
        & (e_sem_2d[:, 0] <= right_threshold)
        & (e_sem_2d[:, 1] >= bottom_threshold)
        & (e_sem_2d[:, 1] <= top_threshold)
    )
    id_2d = id_2d[id_mask]
    e_sem_2d = e_sem_2d[sem_mask]

    # 2) 稍微放大点的大小，并把 alpha 调到 1，避免颜色混合
    marker_size = 40

    plt.scatter(
        id_2d[:, 0],
        id_2d[:, 1],
        s=marker_size,
        c=code_color,
        alpha=1.0,
        edgecolors="none",
        label="code",
    )
    plt.scatter(
        e_sem_2d[:, 0],
        e_sem_2d[:, 1],
        s=marker_size,
        c=sem_color,
        alpha=1.0,
        edgecolors="none",
        label="semantic",
    )

    plt.xlabel("First t-SNE Component", fontsize=15)
    plt.ylabel("Second t-SNE Component", fontsize=15)

    legend = plt.legend(frameon=True, fontsize=15)
    legend.get_frame().set_alpha(0.9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize code & semantic embeddings with t-SNE.")
    parser.add_argument(
        "--input",
        type=str,
        default="debug_embeddings/epoch40_batch1_abl3.pt",
        help="Path to the saved embedding file (from save_epoch40_embeddings.py).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="debug_embeddings/tsne_code_semantic_abl3.png",
        help="Path to save the t-SNE plot image.",
    )
    parser.add_argument(
        "--perplexity",
        type=float,
        default=30.0,
        help="Perplexity for t-SNE.",
    )
    parser.add_argument(
        "--max_points",
        type=int,
        default=5000,
        help="Maximum number of points per group to plot (subsample if larger, 0 means no limit).",
    )
    args = parser.parse_args()

    id_emb, e_sem = load_embeddings(args.input)

    # Optionally subsample for faster t-SNE and cleaner plot
    if args.max_points > 0:
        n = min(args.max_points, id_emb.shape[0], e_sem.shape[0])
        idx = np.random.choice(id_emb.shape[0], size=n, replace=False)
        id_emb = id_emb[idx]
        e_sem = e_sem[idx]

    id_2d, e_sem_2d = compute_tsne(id_emb, e_sem, perplexity=args.perplexity)
    plot_tsne(id_2d, e_sem_2d, args.output)
    print(f"t-SNE figure saved to: {args.output}")


if __name__ == "__main__":
    main()

