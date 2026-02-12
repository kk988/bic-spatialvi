# This script will take an h5ad file and
# the clustering name, and sample id column, and will
# generate metrics for cluster coposition and sample contribution
# to each cluster.

import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

def get_args():
    parser = argparse.ArgumentParser(description="Scanpy cluster composition and sample contribution")
    parser.add_argument("--h5ad_file", type=str, required=True, help="Input h5ad file")
    parser.add_argument("--clustering_key", type=str, required=True, help="Clustering key")
    parser.add_argument("--sample_key", type=str, required=True, help="Sample key")
    return parser.parse_args()

def main():
    args = get_args()
    adata = sc.read_h5ad(args.h5ad_file)

    cluster_sample_counts = pd.crosstab(adata.obs[args.clustering_key], adata.obs[args.sample_key], normalize="columns")
    sample_cluster_counts = pd.crosstab(adata.obs[args.clustering_key], adata.obs[args.sample_key], normalize="index")

    print("Plotting cluster composition violin plot")
    fig_plot = cluster_sample_counts.T.plot(kind="bar", stacked=True, figsize=( 6, 10))
    fig_plot.legend(loc='upper left', bbox_to_anchor=(1.0,1.0), title="Clusters")
    plt.tight_layout()
    fig = plt.gcf()
    fig.savefig(f"cluster_composition_{args.clustering_key}_{args.sample_key}.png", dpi=300, bbox_inches='tight')

    print("Plotting sample contribution violin plot")
    fig_plot = sample_cluster_counts.plot(kind="bar", stacked=True, figsize=(10, 6))
    fig_plot.legend(loc='upper left', bbox_to_anchor=(1.0,1.0), title="Samples")
    plt.tight_layout()
    fig = plt.gcf()
    fig.savefig(f"sample_contribution_{args.clustering_key}_{args.sample_key}.png", dpi=300, bbox_inches='tight')

    #print("Plotting cluster composition heatmap")
    #sns.heatmap(cluster_sample_pct, annot=True, fmt=".1f", cmap="viridis")
    #fig = plt.gcf()
    #fig.savefig(f"cluster_composition_heatmap_{args.clustering_key}_{args.sample_key}.png", dpi=300, bbox_inches='tight')
#
    #print("Plotting sample contribution heatmap")
    #sns.heatmap(sample_cluster_pct, annot=True, fmt=".1f", cmap="viridis")
    #fig = plt.gcf()
    #fig.savefig(f"sample_contribution_heatmap_{args.clustering_key}_{args.sample_key}.png", dpi=300, bbox_inches='tight')

if __name__ == "__main__":
    main()