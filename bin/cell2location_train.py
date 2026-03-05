# This script will train the sc data for cell2location and save it as a model.

import sys
import argparse
import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import rcParams
rcParams['pdf.fonttype'] = 42 # enables correct plotting of text for PDFs
import anndata
import pandas as pd
import os
import gc

# I don't think this works, but figured to leave it just in case it does.
num_threads = '6'  # Adjust this to your desired number of cores
os.environ['OMP_NUM_THREADS'] = num_threads
os.environ['MKL_NUM_THREADS'] = num_threads
os.environ['GOTO_NUM_THREADS'] = num_threads

# this line forces theano to use the GPU and should go before importing cell2location
#os.environ["THEANO_FLAGS"] = 'device=cuda0,floatX=float32,force_device=True'
# if using the CPU uncomment this:
os.environ["THEANO_FLAGS"] = 'device=cpu,floatX=float32,openmp=True,force_device=True'
import cell2location
import seaborn as sns

# silence scanpy that prints a lot of warnings
import warnings
warnings.filterwarnings('ignore')

def get_args():
    """Get arguments from the command line"""
    """ 
    To manually set this do this:
cmd="--sc_h5ad_file /data1/core001/work/bic/kazmierk/spatial/Proj_17259/orig_cell2location/scData/7b34508e-c302-489a-bba8-9e963e350daf.h5ad --raw_key raw.X --batch_key sample_id --cell_type_key cell_type --model_name default_test2".split()
    args= parser.parse_args(cmd)
    """
    parser = argparse.ArgumentParser(description="Train the sc data for cell2location and save it as a model")
    parser.add_argument("--sc_h5ad_file", type=str, help="The sc h5ad file to train the model on")
    parser.add_argument("--raw_key", type=str, help="The key of the raw count matrix in the sc h5ad file", default="X")
    parser.add_argument("--cell_type_key", type=str, help="The key of the cell type annotation in the sc h5ad file", default="cell_type")
    parser.add_argument("--batch_key", type=str, help="The key of the batch annotation in the sc h5ad file", default="batch")
    parser.add_argument("--gene_symbol_key", type=str, help="The key of the gene symbol annotation in the sc h5ad file", default="index")
    parser.add_argument("--cell_count", type=int, help="The minimum number of cells per gene", default=5)
    parser.add_argument("--cell_pct_2", type=float, help="The minimum percentage of cells per gene", default=0.03)
    parser.add_argument("--nonz_mean", type=float, help="The minimum non-zero mean of the gene", default=1.12)
    parser.add_argument("--model_name", type=str, help="The name of the model (for output file name)")
    return parser.parse_args()

def load_sc_data(sc_h5ad_file, raw_key, gene_symbol_key):
    """Load the sc data from the h5ad file"""
    adata = sc.read_h5ad(sc_h5ad_file)
    if gene_symbol_key == 'index':
        adata.var['SYMBOL'] = adata.var.index
    else:
        adata.var['SYMBOL'] = adata.var[gene_symbol_key]
    if raw_key != 'X':
        if raw_key in adata.layers.keys():
            adata.X = adata.layers[raw_key]
        elif raw_key == 'raw.X' or raw_key == 'raw':
            adata.X = adata.raw.X.copy()
            del adata.raw
        else:   
            raise ValueError(f"Raw key {raw_key} not found in adata.layers")
    return adata

def filter_sc_data(adata_sc, cell_count, cell_pct_2, nonz_mean):
    # filter the object
    from cell2location.utils.filtering import filter_genes
    selected = filter_genes(adata_sc, cell_count_cutoff=cell_count, cell_percentage_cutoff2=cell_pct_2, nonz_mean_cutoff=nonz_mean)
    return adata_sc[:, selected].copy()

def train_model(adata_sc, batch_key, cell_type_key):
    cell2location.models.RegressionModel.setup_anndata(adata=adata_sc, batch_key=args.batch_key, labels_key=args.cell_type_key)
    from cell2location.models import RegressionModel
    mod = cell2location.models.RegressionModel(adata_sc)
    mod.train()
    return mod

def generate_posterior(mod, adata_sc):
    adata_sc = mod.export_posterior(adata_sc)
    # creates two figures, but its interactive, and overlaps each ohter, so
    # I have to do some funny stuff to save them both.
    plt.ioff()
    mod.plot_QC()
    print("plot is interactive: ", plt.isinteractive())
    figs = plt.get_fignums()
    fig, axes = plt.subplots(1, len(figs), figsize=(10, 5))
    for i, tmp_fig in enumerate(figs):
        plt.figure(tmp_fig)
        plt.savefig(f"{args.model_name}_posterior_image_{i}.png", dpi=300, bbox_inches='tight')
    fig.clf()
    return adata_sc

def generate_inf_aver(adata_sc):
    inf_aver = pd.DataFrame()
    if 'means_per_cluster_mu_fg' in adata_sc.varm.keys():
        inf_aver = adata_sc.varm['means_per_cluster_mu_fg'][[f'means_per_cluster_mu_fg_{i}'
                                        for i in adata_sc.uns['mod']['factor_names']]].copy()
    else:
        inf_aver = adata_sc.var[[f'means_per_cluster_mu_fg_{i}'
                                        for i in adata_sc.uns['mod']['factor_names']]].copy()
    inf_aver.columns = adata_sc.uns['mod']['factor_names']
    inf_aver.iloc[0:5, 0:5]
    return inf_aver

if __name__ == "__main__":
    args = get_args()

    adata_sc = load_sc_data(args.sc_h5ad_file, args.raw_key, args.gene_symbol_key)
    adata_sc = filter_sc_data(adata_sc, args.cell_count, args.cell_pct_2, args.nonz_mean)
    fig = plt.gcf()
    fig.savefig(f"{args.model_name}_filtered_sc_data.png", dpi=300, bbox_inches='tight')
    fig.clf()

    mod = train_model(adata_sc, args.batch_key, args.cell_type_key)
    plt.figure()
    mod.plot_history()
    fig = plt.gcf()
    fig.savefig(f"{args.model_name}_ELBO_loss_in_training.png", dpi=300, bbox_inches='tight')
    fig.clf()

    mod.save(f"{args.model_name}", overwrite=True)
    adata_sc.write(f"{args.model_name}_adata_sc.h5ad")
    
    adata_sc = generate_posterior(mod, adata_sc)

    inf_aver = generate_inf_aver(adata_sc)

    inf_aver.to_csv(f"{args.model_name}_inf_aver.csv")


