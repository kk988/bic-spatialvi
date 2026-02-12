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
        adata, cell_state_df=inf_aver,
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


# add 5% quantile, representing confident cell abundance, 'at least this amount is present',
# to adata.obs with nice names for plotting
adata_vis.obs[adata_vis.uns['mod']['factor_names']] = adata_vis.obsm['q05_cell_abundance_w_sf']

# select one slide
from cell2location.utils import select_slide
slide = select_slide(adata_vis, sample_name)

# plot in spatial coordinates
with mpl.rc_context({'axes.facecolor':  'black',
                     'figure.figsize': [4.5, 5]}):
    sc.pl.spatial(
        slide,
        cmap='magma',
        color=[
            # ---- B cells / plasma cells ----
            'naive B cell',
            'unswitched memory B cell',
            'class switched memory B cell',
            'IgG plasma cell',
            'IgA plasma cell',
            # ---- T cells ----
            'T cell',
            'CD4-positive helper T cell',
            'CD4-positive, alpha-beta T cell',
            'activated CD4-positive, alpha-beta T cell',
            'effector memory CD4-positive, alpha-beta T cell',
            'regulatory T cell',
            'gamma-delta T cell',
            'activated CD8-positive, alpha-beta T cell',
            'CD8-positive, alpha-beta memory T cell',
            'effector memory CD8-positive, alpha-beta T cell',
            # ---- NK / NKT ----
            'natural killer cell',
            'mature NK T cell',
            # ---- Myeloid lineage ----
            'myeloid cell',
            'classical monocyte',
            'non-classical monocyte',
            'macrophage',
            'inflammatory macrophage',
            'alternatively activated macrophage',
            'neutrophil',
            # ---- Dendritic cells ----
            'myeloid dendritic cell',
            'plasmacytoid dendritic cell',
            'conventional dendritic cell',
            # ---- Other immune ----
            'mast cell',
            'lymphocyte',
        ],
        ncols=4,
        size=1.3,
        img_key='hires',
        vmin=0,
        vmax='p99.2'
    )
    fig = plt.gcf()
    fig.savefig(f"{run_name}_{sample_name}_spatial_immune_plots.png", dpi=300, bbox_inches='tight')
    fig.clf()

# Now we use cell2location plotter that allows showing multiple cell types in one panel
from cell2location.plt import plot_spatial
 # select up to 6 clusters
clust_labels = ['unswitched memory B cell','T cell', 'natural killer cell', 'myeloid cell', 'macrophage', 'conventional dendritic cell']
clust_col = ['' + str(i) for i in clust_labels] # in case column names differ from labels
slide = select_slide(adata_vis, sample_name)
with mpl.rc_context({'figure.figsize': (15, 15)}):
    fig = plot_spatial(
        adata=slide,
        # labels to show on a plot
        color=clust_col, labels=clust_labels,
        show_img=True,
        # 'fast' (white background) or 'dark_background'
        style='fast',
        # limit color scale at 99.2% quantile of cell abundance
        max_color_quantile=0.992,
        # size of locations (adjust depending on figure size)
        circle_diameter=6,
        colorbar_position='right'
    )
    fig = plt.gcf()
    fig.savefig(f"{run_name}_{sample_name}_spatial_immune_plots_multi.png", dpi=300, bbox_inches='tight')
    fig.clf()


# compute KNN using the cell2location output stored in adata.obsm
sc.pp.neighbors(adata_vis, use_rep='q05_cell_abundance_w_sf',
                n_neighbors = 15)

# Cluster spots into regions using scanpy
sc.tl.leiden(adata_vis, resolution=1.1)

# add region as categorical variable
adata_vis.obs["region_cluster"] = adata_vis.obs["leiden"].astype("category")

# compute UMAP using KNN graph based on the cell2location output
sc.tl.umap(adata_vis, min_dist = 0.3, spread = 1)

# show regions in UMAP coordinates
with mpl.rc_context({'axes.facecolor':  'white',
                     'figure.figsize': [8, 8]}):
    sc.pl.umap(adata_vis, color=['region_cluster'], size=30,
               color_map = 'RdPu', ncols = 2, legend_loc='on data',
               legend_fontsize=20)
    fig = plt.gcf()
    fig.savefig(f"{run_name}_{sample_name}_umap_region_cluster.png", dpi=300, bbox_inches='tight')
    fig.clf()
    sc.pl.umap(adata_vis, color=['sample'], size=30,
               color_map = 'RdPu', ncols = 2,
               legend_fontsize=20)
    fig = plt.gcf()
    fig.savefig(f"{run_name}_{sample_name}_umap_sample.png", dpi=300, bbox_inches='tight')
    fig.clf()

# plot in spatial coordinates
with mpl.rc_context({'axes.facecolor':  'black',
                     'figure.figsize': [4.5, 5]}):
    sc.pl.spatial(adata_vis, color=['region_cluster'],
                  size=1.3, img_key='hires', alpha=0.5)
    fig = plt.gcf()
    fig.savefig(f"{run_name}_{sample_name}_spatial_region_cluster.png", dpi=300, bbox_inches='tight')
    fig.clf()


from cell2location import run_colocation
res_dict, adata_vis = run_colocation(
    adata_vis,
    model_name='CoLocatedGroupsSklearnNMF',
    train_args={
      'n_fact': np.arange(8, 20), # IMPORTANT: use a wider range of the number of factors (5-30)
      'sample_name_col': 'sample', # columns in adata_vis.obs that identifies sample
      'n_restarts': 3 # number of training restarts
    },
    # the hyperparameters of NMF can be also adjusted:
    model_kwargs={'alpha': 0.01, 'init': 'random', "nmf_kwd_args": {"tol": 0.000001}},
    export_args={'path': f'{run_name}/CoLocatedComb/'}
)




"""
sbatch -J "train_breast_cell2location" -p bic_devs --nodes=1 -n 8 --mem=75G --time=72:00:00 \
--wrap="singularity exec -B /data1 \
/data1/core001/work/bic/kazmierk/spatial/Proj_17259/cell2location/cell2location-v0.06-alpha.sif \
python /data1/core001/work/bic/kazmierk/git/bic-spatialvi/bin/cell2location.py"


 /usersoftware/core001/common/bic/internal/.singularity/cache/community.wave.seqera.io-library-harmonypy_scanorama_gcc_gxx_pruned-95f731fde0b9ddef.img
"""


