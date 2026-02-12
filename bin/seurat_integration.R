############################################################
# Multi-sample Seurat integration using SCTransform
# - UMAP before batch correction
# - UMAP after batch correction
############################################################

library(Seurat)
library(ggplot2)
library(anndataR)

set.seed(1234)

############################
# 1. Load / create Seurat objects per sample
############################

# Replace this with however you load your data
# Example: a list of h5ad files
h5ad_files <- Sys.glob("../Sample*/data/*h5ad")
# TODO - in nextflow script, name has to come from meta
seurat_list <- lapply(h5ad_files, function(s) {
  obj <- read_h5ad(s, to="Seurat")
  # set prenomalization layer as counts
  obj <- SetAssayData(                                                        
    object = obj,
    assay = "RNA",
    layer = "counts",
    new.data = LayerData(obj[["RNA"]], layer = "prenormalization"))
  # optionally remove old normalized data form data slot
  obj <- SetAssayData(                                                        
    object = obj,
    assay = "RNA",
    layer = "data",
    new.data = NULL)
  # set sample id
  obj$sample_id <- basename(dirname(dirname(s)))
  obj
})

# Gather QC information, filter out spots (cells) with low quality
MIN_FEATURE_RNA=1500
MIN_NCOUNT_RNA=5000
PCT_MITO=10


seurat_list <- lapply(seurat_list, function(obj) {
  obj <- subset(obj, pct_counts_mt <= mt_threshold & pct_counts_ribo >= ribo_threshold & pct_counts_hb <= hb_threshold)
  return(obj)
})

# TODO - in nextflow script, name has to come from meta
names(seurat_list) <- lapply(basename(dirname(dirname(h5ad_files))), function(x) {
  sub("\\.h5ad$", "", x)
})

############################
# 2. SCTransform per sample
############################

seurat_list <- lapply(seurat_list, function(obj) {
  obj <- SCTransform(
    obj,
    assay = "RNA",
    return.only.var.genes = FALSE,
    verbose = FALSE
  )
  DefaultAssay(obj) <- "SCT"
  obj
})



merged_pre <- merge(
  seurat_list[[1]],
  y = seurat_list[-1],
  add.cell.ids = names(seurat_list)
)

DefaultAssay(merged_pre) <- "SCT"

########
# UMAP before harmony
########

features <- SelectIntegrationFeatures(
  object.list = seurat_list,
  nfeatures = 3000
)


merged_pre <- RunPCA(
  merged_pre,
  features = features
)

ggsave(
  "elbow_plot_before_harmony.png",
  plot = ElbowPlot(merged_pre, ndims = 50),
  width = 6,
  height = 5
)

merged_pre <- RunUMAP(merged_pre, dims = 1:30)

ggsave(
  "umap_before_harmony.png",
  DimPlot(merged_pre, reduction="umap", group.by = "sample_id") +
    ggtitle("UMAP before harmony") + theme(legend.position = "bottom"),
  width = 11,
  height = 8.5
)

### Before harmony batch metrics

### Silhouette score - Are cells closer to other cells from the same sample than to cells from other samples?
library(cluster)

# choose embedding
emb <- Embeddings(merged_pre, reduction = "pca")[, 1:30]
# or: reduction = "harmony"

sil <- silhouette(
  as.integer(as.factor(merged_pre$sample_id)),
  dist(emb)
)

summary(sil[, "sil_width"])

#| Mean silhouette | Interpretation      |
#| --------------- | ------------------- |
#| > 0.2           | Strong batch effect |
#| 0.05–0.2        | Mild batch effect   |
#| ~ 0             | Well mixed          |
#| < 0             | Overcorrection      |


# PC r2 score - How much of the structure is explained by sample id
pc_df <- as.data.frame(Embeddings(merged_pre, "pca")[, 1:10])
pc_df$sample_id <- merged_pre$sample_id

batch_r2 <- sapply(1:10, function(i) {
  summary(lm(pc_df[[i]] ~ pc_df$sample_id))$r.squared
})

batch_r2

# Large R² on PC1–PC3 = batch-dominated
# After Harmony: R² should drop substantially

# Run Harmony
library(harmony)
merged_pre <- RunHarmony(merged_pre, "sample_id", assay.use="SCT")
merged_pre <- RunUMAP(merged_pre, reduction = "harmony", dims=1:30, reduction.name="umap_harmony")

ggsave(
  "umap_after_harmony.png",
  DimPlot(merged_pre, reduction="umap_harmony", group.by = "sample_id") +
    ggtitle("UMAP after harmony") + theme(legend.position = "bottom"),
  width = 11,
  height = 8.5
)


## Clustering of Merged, un-harmony-corrected object
merged_pre <- FindNeighbors(merged_pre, reduction="pca", dims = 1:15)
merged_pre <- FindClusters(merged_pre, resolution = c(0.2,0.4, 0.8, 1.2))

for(res in c(0.2,0.4, 0.8, 1.2)) {
    p_clusters <- DimPlot(
    merged_pre,
    reduction="umap",
    label = TRUE,
    group.by=paste0("SCT_snn_res.", res)
    ) + ggtitle(paste0("Clusters no correction, resolution ", res))

    ggsave(
        filename = paste0("clusters_no_correction_", res, ".png"),
        plot = p_clusters,
        width = 6,
        height = 5
    )

    cluster_sample_table <- table(
        merged_pre@meta.data[,paste0("SCT_snn_res.",res)],
        merged_pre$sample_id
    )

    prop_table <- prop.table(cluster_sample_table, margin = 2)
    round(prop_table, 3)

    df_prop <- as.data.frame(prop_table)
    colnames(df_prop) <- c("cluster", "sample", "fraction")

    ggsave(
        filename = paste0("cluster_composition_per_sample_", res, ".png"),
        plot = 
            ggplot(df_prop, aes(x = sample, y = fraction, fill = cluster)) +
            geom_bar(stat = "identity") +
            theme_classic() +
            ylab("Fraction of cells") +
            xlab("Sample") +
            ggtitle("Cluster composition per sample") +
            scale_y_continuous(labels = scales::percent) +
            # turning and shifting x labels
            theme(axis.text.x=element_text(angle = -90, hjust = 0)),
        width = 6,
        height = 5
    )


    prop_by_cluster <- prop.table(cluster_sample_table, margin = 1)

    df2 <- as.data.frame(prop_by_cluster)
    colnames(df2) <- c("cluster", "sample", "fraction")

    ggsave(
        filename = paste0("sample_contribution_per_cluster_", res, ".png"),
        plot = ggplot(df2, aes(x = cluster, y = fraction, fill = sample)) +
            geom_bar(stat = "identity") +
            theme_classic() +
            ylab("Fraction of cells") +
            ggtitle("Sample contribution per cluster"),
        width = 6,
        height = 5
    )
    

    #apply(cluster_sample_table, 1, function(x) max(x / sum(x)))
}

## now after harmony
merged_pre <- FindNeighbors(merged_pre, reduction="harmony", dims = 1:30)
merged_pre <- FindClusters(merged_pre, resolution = c(0.2,0.4, 0.8, 1.2))

for(res in c(0.2,0.4, 0.8, 1.2)) {
    p_clusters <- DimPlot(
    merged_pre,
    reduction="umap_harmony",
    label = TRUE,
    group.by=paste0("SCT_snn_res.", res)
    ) + ggtitle(paste0("Clusters after harmony, resolution ", res))

    ggsave(
        filename = paste0("clusters_after_harmony_", res, ".png"),
        plot = p_clusters,
        width = 6,
        height = 5
    )
}

#pdf(paste0(output_dir,samp_status,"_S6_highlight.pdf"))
#SpatialDimPlot(s6,label = F, cols=my_cols) + labs(title=title)
#dev.off()

############################
# 4. SCT-based integration
############################

seurat_list <- PrepSCTIntegration(
  object.list = seurat_list,
  anchor.features = features
)

anchors <- FindIntegrationAnchors(
  object.list = seurat_list,
  normalization.method = "SCT",
  anchor.features = features
)

integrated <- IntegrateData(
  anchorset = anchors,
  normalization.method = "SCT"
)

############################
# 5. UMAP + clustering AFTER integration
############################

DefaultAssay(integrated) <- "integrated"

integrated <- RunPCA(integrated, pcs = 50)
integrated <- RunUMAP(integrated, dims = 1:50)

p_post <- DimPlot(
  integrated,
  group.by = "sample_id"
) + ggtitle("UMAP after SCT integration")

ggsave(
  filename = "umap_after_integration.png",
  plot = p_post,
  width = 6,
  height = 5
)

############################
# 6. Clustering
############################

integrated <- FindNeighbors(integrated, dims = 1:30)
integrated <- FindClusters(integrated, resolution = 0.5)

p_clusters <- DimPlot(
  integrated,
  label = TRUE
) + ggtitle("Clusters after integration")

ggsave(
  filename = "clusters_after_integration.png",
  plot = p_clusters,
  width = 6,
  height = 5
)

############################
# 7. Save object
############################

saveRDS(integrated, file = "seurat_integrated_sct.rds")



