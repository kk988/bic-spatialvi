from random import sample
import sys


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
    parser = argparse.ArgumentParser(description="Run the cell2location model")
    parser.add_argument("--sample_name", type=str, help="The name of the sample")
    parser.add_argument("--sample_path", type=str, help="The path to the sample")
    parser.add_argument("--model_name", type=str, help="The name of the model")
    parser.add_argument("--inf_aver_file", type=str, help="The file containing the inf_aver dataframe")
    parser.add_argument("--batch_key", type=str, help="The key of the batch annotation in the sc h5ad file", default="batch")
    return parser.parse_args()

def read_and_qc(sample_name, sample_path):
    r""" This function reads the data for one 10X spatial experiment into the anndata object.
    It also calculates QC metrics. Modify this function if required by your workflow.

    :param sample_name: Name of the sample
    :param path: path to data
    """
    adata = sc.read_visium(sample_path,
                           count_file='filtered_feature_bc_matrix.h5', load_images=True)
    adata.obs['sample'] = sample_name
    adata.var['SYMBOL'] = adata.var_names
    adata.var.rename(columns={'gene_ids': 'ENSEMBL'}, inplace=True)
    adata.var_names = adata.var['ENSEMBL']
    adata.var.drop(columns='ENSEMBL', inplace=True)
    # Calculate QC metrics
    from scipy.sparse import csr_matrix
    adata.X = adata.X.toarray()
    sc.pp.calculate_qc_metrics(adata, inplace=True)
    adata.X = csr_matrix(adata.X)
    adata.var['mt'] = [gene.startswith('mt-') for gene in adata.var['SYMBOL']]
    adata.obs['mt_frac'] = adata[:, adata.var['mt'].tolist()].X.sum(1).A.squeeze()/adata.obs['total_counts']
    adata.obsm['MT'] = adata[:, adata.var['mt'].values].X.toarray()
    adata = adata[:, ~adata.var['mt'].values]
    # add sample name to obs names
    adata.obs["sample"] = [str(i) for i in adata.obs['sample']]
    adata.obs_names = adata.obs["sample"] \
                            + '_' + adata.obs_names
    adata.obs.index.name = 'spot_id'
    return adata

def run_model(adata, cell_stat_dif, output_prefix):
    cell2location.models.Cell2location.setup_anndata(adata=adata, batch_key=args.batch_key)
    mod2 = cell2location.models.Cell2location(
        adata, cell_state_df=cell_stat_dif,
        # the expected average cell abundance: tissue-dependent
        # hyper-prior which can be estimated from paired histology:
        N_cells_per_location=30,
        # hyperparameter controlling normalisation of
        # within-experiment variation in RNA detection:
        detection_alpha=20
    )
    mod2.view_anndata_setup()
    mod2.train(max_epochs=30000,
            # train using full data (batch_size=None)
            batch_size=None,
            # use all data points in training because
            # we need to estimate cell abundance at all locations
            train_size=1
            )
    mod2.plot_history(1000)
    fig = plt.gcf()
    fig.savefig(f"{output_prefix}_ELBO_loss_in_predicting.png", dpi=300, bbox_inches='tight')
    fig.clf()
    adata = mod2.export_posterior(adata)
    mod2.save(f"{output_prefix}", overwrite=True)
    adata.write(f"{output_prefix}_adata.h5ad")
    return adata

if __name__ == "__main__":
    args = get_args()

    inf_aver = pd.read_csv(args.inf_aver_file, index_col=0)
    adata_vis = read_and_qc(args.sample_name, args.sample_path)


    # find shared genes and subset both anndata and reference signatures
    intersect = np.intersect1d(adata_vis.var_names, inf_aver.index)
    adata_vis = adata_vis[:, intersect].copy()
    inf_aver = inf_aver.loc[intersect, :].copy()

    # prepare anndata for cell2location model (our example uses "sample")
    cell2location.models.Cell2location.setup_anndata(adata=adata_vis, batch_key=args.batch_key)

    #NOTE - You need to set N_cells_per_location and detection_alpha based on YOUR data.

    adata_vis = run_model(adata_vis, inf_aver, f"{args.model_name}_{args.sample_name}")


