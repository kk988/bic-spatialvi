#! /usr/bin/env python

import argparse
from bin.cell2location_run_model import adata_vis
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

def get_args():
    parser = argparse.ArgumentParser(description="Generate cell type figures for cell2location")
    parser.add_argument("--model_name", type=str, help="The name of the model")
    parser.add_argument("--sample_name", type=str, help="The name of the sample")
    return parser.parse_args()

def main():
    args = get_args()
    adata_vis = sc.read_h5ad(f"{args.model_name}_{args.sample_name}_adata.h5ad")

    