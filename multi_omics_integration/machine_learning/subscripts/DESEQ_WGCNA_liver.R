
library(DESeq2)
library(GEOquery)
library(tidyverse)
library(CorLevelPlot)
library(gridExtra)
library(lsa)
library(clusterProfiler)
library(WGCNA)
library(gridExtra)


print(getwd())

# load the gene expression counts
transcriptomics_path <- "tmp/"
tax_path <- "../../../data/raw/RNA_Seq/"
out_subfolder <- 'tmp/'

#check if all the paths exist
if (!dir.exists(transcriptomics_path)) {
    stop(paste0("The transcriptomics path ", transcriptomics_path, " does not exist."))
}
if (!dir.exists(tax_path)) {
    stop(paste0("The tax path ", tax_path, " does not exist."))
}

if (!dir.exists(out_subfolder)) {
    dir.create(out_subfolder, recursive = TRUE)
}

# tissues <- c('vfat', 'liver', 'sfat', 'jejunum')

tissue = 'liver'

#load the data with the index as the first column
cts <- rio::import(paste0(transcriptomics_path, "twl_rnaseq_", tissue, ".csv"), header=TRUE)
rownames(cts) <- cts[,1]

#load the tax data
tax_df <- rio::import(paste0(tax_path, "RNASeq.V6.ps.",tissue,".tax - Copy.csv"), setclass = "data.frame", header = TRUE)

# get the rows where transcript_biotype is protein_coding
tax_df <- tax_df[!duplicated(tax_df$external_gene_name),]

rownames(tax_df) <- tax_df$external_gene_name
tax_df <- tax_df[tax_df$transcript_biotype == "protein_coding",]
tax_df <- tax_df[tax_df$external_gene_name %in% rownames(cts),]

# remove ribosomal genes
ribosomal_genes <- grep("^RPS|^RPL", rownames(tax_df), value = TRUE)
tax_df <- tax_df[!rownames(tax_df) %in% ribosomal_genes, ]

#select these from cts
cts <- cts[rownames(tax_df),]

cts <- cts[,2:ncol(cts)] 
cts <- round(cts)

#calculate the cosine similarity
#cast cts to a matrix names cts_ma
cts_mat <- as.matrix(cts)
cor <- cosine(cts_mat)
print("cosine similarity")
print(dim(cor))

#calculate the mean correlation per row
cor_vect <- apply(cor, 1, mean)
# 
#get the mean and standard deviation of the correlation coefficients
cor_mean <- mean(cor_vect)
cor_sd <- sd(cor_vect)

cor_dist = abs(cor_vect - cor_mean)
non_outlier_bool = abs(cor_dist) < 3*cor_sd

#exclude the outlier samples
cts <- cts[,non_outlier_bool]


# load sample metadata
sam_vFAT <- rio::import(paste0(transcriptomics_path, "twl_rnaseq_", tissue, "_sample_data.csv"))
row.names(sam_vFAT) <- sam_vFAT$Subject_ID

#filter sam_vFAT for NAs in the twl_cat column
sam_vFAT <- sam_vFAT[!is.na(sam_vFAT$twl_cat),]

# get the overlapping set of samples that are in both the gene expression data and sample metadata
sam_vFAT <- sam_vFAT[intersect(sam_vFAT$Subject_ID, colnames(cts)),]
cts <- cts[,intersect(sam_vFAT$Subject_ID, colnames(cts))]

sam_vFAT$Batch <- as.factor(sam_vFAT$Batch)
sam_vFAT$sex <- as.factor(sam_vFAT$sex)
sam_vFAT$twl_cat <- as.factor(sam_vFAT$twl_cat)

# #center the twl data
# sam_vFAT$twl <- scale(sam_vFAT$twl)

dds <- DESeqDataSetFromMatrix(countData = cts,
                            colData = sam_vFAT,
                            design = ~ Batch + sex + twl_cat)


dds <- DESeq(dds)
resultsNames(dds)

res <- results(dds, contrast=c("twl_cat", "1", "0"))

n_genes <- sum(res$padj < 0.1, na.rm=TRUE)

print(tissue)
print(n_genes)
# #

resdata <- merge(as.data.frame(res), as.data.frame(counts(dds, normalized=TRUE)), by="row.names", sort=FALSE)

# save the results
out_full_path <- paste0(out_subfolder, "DESEQ2_results_twl_continuous_", tissue, ".csv")
rio::export(resdata, out_full_path)

nrow(dds) #
dds75 <- dds[rowSums(counts(dds) >= 15) >= 0.85 * ncol(cts), ]
nrow(dds75) #

# perform variance stabilization
dds_norm <- vst(dds75)

# get normalized counts
norm.counts <- assay(dds_norm) %>% 
  t()

# 4. Network Construction  ---------------------------------------------------
# Choose a set of soft-thresholding powers
power <- c(c(1:10), seq(from = 12, to = 50, by = 2))

# Call the network topology analysis function
sft <- pickSoftThreshold(norm.counts,
                  powerVector = power,
                  networkType = "signed",
                  verbose = 5)


sft.data <- sft$fitIndices

a1 <- ggplot(sft.data, aes(Power, SFT.R.sq, label = Power)) +
  geom_point() +
  geom_text(nudge_y = 0.1) +
  geom_hline(yintercept = 0.8, color = 'red') +
  labs(x = 'Power', y = 'Scale free topology model fit, signed R^2') +
  theme_classic()


a2 <- ggplot(sft.data, aes(Power, mean.k., label = Power)) +
  geom_point() +
  geom_text(nudge_y = 0.1) +
  labs(x = 'Power', y = 'Mean Connectivity') +
  theme_classic()
  

grid.arrange(a1, a2, nrow = 2)


# visualization to pick power
soft_power <- 18
temp_cor <- cor
cor <- WGCNA::cor


# memory estimate w.r.t blocksize 
bwnet <- blockwiseModules(norm.counts,
                #  maxBlockSize = 18000,
                 TOMType = "signed",
                 power = soft_power,
                 mergeCutHeight = 0.25,
                 numericLabels = FALSE,
                 randomSeed = 42,
                 verbose = 3)


# 5. Module Eigengenes ---------------------------------------------------------
module.eigengenes <- bwnet$MEs
module.eigengenes$Sample_ID <- row.names(module.eigengenes)

module.gene.mapping <- as.data.frame(bwnet$colors)
module.gene.mapping$Gene <- row.names(module.gene.mapping)

out_full_path <- paste0(out_subfolder, "module_eigengenes_", tissue, ".csv")
rio::export(module.eigengenes, out_full_path)

out_full_path <- paste0(out_subfolder, "module_gene_mapping_", tissue, ".csv")
rio::export(module.gene.mapping, out_full_path)



# resultsNames(dds)

# res = results(dds,contrast=c("twl_cat", "1", "0"))

# n_genes <- sum(res$padj < 0.1, na.rm=TRUE)

# print(tissue)
# print(n_genes)
# # #

# resdata <- merge(as.data.frame(res), as.data.frame(counts(dds, normalized=TRUE)), by="row.names", sort=FALSE)

# # save the results
# out_full_path <- paste0(out_subfolder, "DESEQ2_results_twl_continuous_", tissue, ".csv")
# rio::export(resdata, out_full_path)

