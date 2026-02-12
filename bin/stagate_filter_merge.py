
import warnings
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, scanpy as sc, matplotlib.pyplot as plt, os, sys
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
try:
    from importlib import metadata  # Python 3.8+
except ImportError:
    import importlib_metadata as metadata
from sklearn.metrics.cluster import adjusted_rand_score
import STAGATE


import argparse

def get_args():
    parser = argparse.ArgumentParser(description="Run STAGATE on a sample")
    parser.add_argument("--input_file", type=str, required=True, help="Input directory (cellranger outs directory)")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory (STAGATE output directory)")
    return parser.parse_args()

def read_data(input_dir):
    adata = sc.read_visium(path=input_dir, count_file='filtered_feature_bc_matrix.h5')
    return adata

def create_QC_plots(adata, samp, cutoffs):
    # we want plots with thresholds for each QC metric.
    fig, axs = plt.subplots(5, 1, figsize=(10, 12))
    
    # Plot 1: Total counts
    axs[0].hist(adata.obs['total_counts'], bins=100)
    n_filtered_counts = (adata.obs['total_counts'] < cutoffs['min_counts']).sum()
    axs[0].axvline(cutoffs['min_counts'], color='r', linestyle='--', linewidth=2, 
                   label=f"Threshold: {cutoffs['min_counts']} (filters {n_filtered_counts} spots)")
    axs[0].set_title(f'Total counts (filters {n_filtered_counts}/{len(adata.obs)} spots)')
    axs[0].legend()
    
    # Plot 2: Number of genes by counts
    axs[1].hist(adata.obs['n_genes_by_counts'], bins=100)
    n_filtered_genes = (adata.obs['n_genes_by_counts'] < cutoffs['min_genes']).sum()
    axs[1].axvline(cutoffs['min_genes'], color='r', linestyle='--', linewidth=2,
                   label=f"Threshold: {cutoffs['min_genes']} (filters {n_filtered_genes} spots)")
    axs[1].set_title(f'Number of genes by counts (filters {n_filtered_genes}/{len(adata.obs)} spots)')
    axs[1].legend()
    
    # Plot 3: Percentage of counts from mitochondrial genes
    axs[2].hist(adata.obs['pct_counts_mt'], bins=100)
    n_filtered_mito = (adata.obs['pct_counts_mt'] > cutoffs['mito_threshold']).sum()
    axs[2].axvline(cutoffs['mito_threshold'], color='r', linestyle='--', linewidth=2,
                   label=f"Threshold: {cutoffs['mito_threshold']}% (filters {n_filtered_mito} spots)")
    axs[2].set_title(f'Percentage of counts from mitochondrial genes (filters {n_filtered_mito}/{len(adata.obs)} spots)')
    axs[2].legend()
    
    # Plot 4: Percentage of counts from ribosomal genes
    axs[3].hist(adata.obs['pct_counts_ribo'], bins=100)
    n_filtered_ribo = (adata.obs['pct_counts_ribo'] < cutoffs['ribo_threshold']).sum()
    axs[3].axvline(cutoffs['ribo_threshold'], color='r', linestyle='--', linewidth=2,
                   label=f"Threshold: {cutoffs['ribo_threshold']}% (filters {n_filtered_ribo} spots)")
    axs[3].set_title(f'Percentage of counts from ribosomal genes (filters {n_filtered_ribo}/{len(adata.obs)} spots)')
    axs[3].legend()
    
    # Plot 5: Percentage of counts from hemoglobin genes
    axs[4].hist(adata.obs['pct_counts_hb'], bins=100)
    n_filtered_hb = (adata.obs['pct_counts_hb'] > cutoffs['hb_threshold']).sum()
    axs[4].axvline(cutoffs['hb_threshold'], color='r', linestyle='--', linewidth=2,
                   label=f"Threshold: {cutoffs['hb_threshold']}% (filters {n_filtered_hb} spots)")
    axs[4].set_title(f'Percentage of counts from hemoglobin genes (filters {n_filtered_hb}/{len(adata.obs)} spots)')
    axs[4].legend()
    
    plt.tight_layout()
    fig.savefig(os.path.join(args.output_dir, f'{samp}_qc.png'), dpi=300, bbox_inches='tight')
    fig.clf()

def filter_samples(samp_dict):
    cutoffs = {
            'min_counts': 500,
            'min_genes': 250,
            'mito_threshold': 20,
            'ribo_threshold': 0,
            'hb_threshold': 100
        }
    adatas = {}

    for samp in samp_dict.keys():
        adata = read_data(samp_dict[samp])

        adata.var['mt'] = adata.var_names.str.startswith('MT-')
        adata.var['ribo'] = adata.var_names.str.contains(("^RP[LS]"))
        adata.var['hb'] = adata.var_names.str.contains(("^HB[AB]"))
        sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo", "hb"],
            inplace=True, log1p=False)

        adata.var_names_make_unique()

        # create QC plots.

        create_QC_plots(adata, samp, cutoffs)

        adata = adata[adata.obs["in_tissue"] == "1"]
        sc.pp.filter_cells(adata, min_counts=cutoffs['min_counts'])
        sc.pp.filter_cells(adata, min_genes=cutoffs['min_genes'])
        sc.pp.filter_genes(adata, min_cells=min_spots)
        adata = adata[adata.obs["pct_counts_mt"] <= cutoffs['mito_threshold']]
        adata = adata[adata.obs["pct_counts_ribo"] >= cutoffs['ribo_threshold']]
        adata = adata[adata.obs["pct_counts_hb"] <= cutoffs['hb_threshold']]
        adata.obs_names = [x + "_" + samp for x in adata.obs_names]
        adatas[samp] = adata.copy()
    return adatas
    
def calculate_spatial_network(adatas):
    for samp in adatas.keys():
        print(f"Calculating spatial network for {samp}")
        STAGATE.Cal_Spatial_Net(adatas[samp], rad_cutoff=150)
        STAGATE.Stats_Spatial_Net(adatas[samp])
        print(f"Spatial network calculated for {samp}")
    return adatas

def merge_samples(adatas):
    adata = sc.concat(adatas.values(), keys=None)
    adata.uns['Spatial_Net'] = pd.concat([adatas[x].uns['Spatial_Net'] for x in adatas.keys()])
    return adata

def individual_figures(adatas, adata, output_dir, plot_color, suffix):
    for samp in adatas.keys():
        adatas[samp].obs["plot_color"] = adata.obs.loc[adatas[samp].obs_names, plot_color]

        adatas[samp].obsm["spatial"] = np.asarray(
            adatas[samp].obsm["spatial"], dtype=float
        )

        plt.rcParams["figure.figsize"] = (3, 3)
        sc.pl.spatial(adatas[samp], img_key="hires", color="plot_color", title=samp)
        fig = plt.gcf()
        fig.savefig(os.path.join(output_dir, f'{samp}_{suffix}.png'), dpi=300, bbox_inches='tight')


def harmony(adata):
    import harmonypy as hm
    data_mat = adata.obsm['STAGATE'].copy()
    meta_data = adata.obs.copy()
    ho = hm.run_harmony(data_mat, meta_data, ['Sample'])
    res = pd.DataFrame(ho.Z_corr)
    res.columns = adata.obs_names
    adata_Harmony = sc.AnnData(res.T)
    adata_Harmony.obsm['spatial'] = pd.DataFrame(adata.obsm['spatial'], index=adata.obs_names).loc[adata_Harmony.obs_names,].values
    adata_Harmony.obs['Sample'] = adata.obs.loc[adata_Harmony.obs_names, 'Sample']
    sc.pp.neighbors(adata_Harmony)
    sc.tl.umap(adata_Harmony)
    sc.tl.louvain(adata_Harmony, resolution=0.2, key_added='louvain_2')
    sc.tl.louvain(adata_Harmony, resolution=0.5, key_added='louvain_5')
    sc.tl.louvain(adata_Harmony, resolution=0.8, key_added='louvain_8')
    plt.rcParams["figure.figsize"] = (3, 3)
    sc.pl.umap(adata_Harmony, color='Sample', title='STAGATE + Harmony')
    fig = plt.gcf()
    fig.savefig(os.path.join(args.output_dir, 'umap_harmony.png'), dpi=300, bbox_inches='tight')

    sc.pl.umap(adata_Harmony, color='louvain_2', title='Harmony, louvain_2')
    fig = plt.gcf()
    fig.savefig(os.path.join(args.output_dir, 'umap_harmony_louvain2.png'), dpi=300, bbox_inches='tight')

    sc.pl.umap(adata_Harmony, color='louvain_5', title='Harmony, louvain_5')
    fig = plt.gcf()
    fig.savefig(os.path.join(args.output_dir, 'umap_harmony_louvain5.png'), dpi=300, bbox_inches='tight')

    sc.pl.umap(adata_Harmony, color='louvain_8', title='Harmony, louvain_8')
    fig = plt.gcf()
    fig.savefig(os.path.join(args.output_dir, 'umap_harmony_louvain8.png'), dpi=300, bbox_inches='tight')

    
    return adata_Harmony
    
if __name__ == "__main__":
    samp_dict = {}
    args = get_args()
    samps = pd.read_csv(args.input_file)
    for _, row in samps.iterrows():
        samp_dict[row["sample"]] = row["spaceranger_dir"]

    adatas = filter_samples(samp_dict)
    adatas = calculate_spatial_network(adatas)
    adata = merge_samples(adatas)

    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    adata = STAGATE.train_STAGATE(adata, alpha=0)
    sc.pp.neighbors(adata, use_rep='STAGATE')
    sc.tl.umap(adata)
    
    adata = STAGATE.mclust_R(adata, used_obsm='STAGATE', num_cluster=13)
    adata.obs['Sample'] = [x.split('_', maxsplit=1)[-1] for x in adata.obs_names]
    hadata = harmony(adata)

    plt.rcParams["figure.figsize"] = (3, 3)
    sc.pl.umap(adata, color='Sample')
    fig = plt.gcf()
    fig.savefig(os.path.join(args.output_dir, 'umap_sample.png'), dpi=300, bbox_inches='tight')

    plt.rcParams["figure.figsize"] = (3, 3)
    sc.pl.umap(adata, color='mclust')
    fig = plt.gcf()
    fig.savefig(os.path.join(args.output_dir, 'umap_mclust.png'), dpi=300, bbox_inches='tight')

    individual_figures(adatas, adata, args.output_dir, 'mclust', "stagate")
    individual_figures(adatas, hadata, args.output_dir, 'louvain_2', "harmony_2")
    individual_figures(adatas, hadata, args.output_dir, 'louvain_5', "harmony_5")
    individual_figures(adatas, hadata, args.output_dir, 'louvain_8', "harmony_8")

    adata.write(os.path.join(args.output_dir, 'adata_stagate.h5ad'))
    hadata.write(os.path.join(args.output_dir, 'adata_harmony.h5ad'))



#import sys
#sys.path.insert(0, "/data1/core001/work/bic/kazmierk/git/bic-spatialvi/bin")
#import stagate_filter_merge as sfm

def hello:
    # PLOT QC FOR EACH SAMPLE
    fig, axs = plt.subplots(len(slides), 4, figsize=(15, 4*len(slides)-4))
    for i, s in enumerate(adata.obs['sample'].unique()):
        #fig.suptitle('Covariates for filtering')

        slide = select_slide(adata, s)
        sns.distplot(slide.obs['total_counts'],
                    kde=False, ax = axs[i, 0])
        axs[i, 0].set_xlim(0, adata.obs['total_counts'].max())
        axs[i, 0].set_xlabel(f'total_counts | {s}')

        sns.distplot(slide.obs['total_counts']\
                    [slide.obs['total_counts']<20000],
                    kde=False, bins=40, ax = axs[i, 1])
        axs[i, 1].set_xlim(0, 20000)
        axs[i, 1].set_xlabel(f'total_counts | {s}')

        sns.distplot(slide.obs['n_genes_by_counts'],
                    kde=False, bins=60, ax = axs[i, 2])
        axs[i, 2].set_xlim(0, adata.obs['n_genes_by_counts'].max())
        axs[i, 2].set_xlabel(f'n_genes_by_counts | {s}')

        sns.distplot(slide.obs['n_genes_by_counts']\
                    [slide.obs['n_genes_by_counts']<6000],
                    kde=False, bins=60, ax = axs[i, 3])
        axs[i, 3].set_xlim(0, 6000)
        axs[i, 3].set_xlabel(f'n_genes_by_counts | {s}')

    plt.tight_layout()