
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
transcriptomics_path <- "../../data/interim/transcriptomics/"
tax_path <- "../../data/raw/transcriptomics/"
out_subfolder <- "../../data/interim/transcriptomics/deseq2_output/"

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

tissue = 'sfat'

#load the data with the index as the first column
cts <- rio::import(paste0(transcriptomics_path, "twl_rnaseq_", tissue, ".csv"), header=TRUE)
rownames(cts) <- cts[,1]

#load the tax data
tax_df <- rio::import(paste0(tax_path, "RNASeq.V6.ps.",tissue,".tax.csv"), setclass = "data.frame", header = TRUE)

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

dds <- DESeqDataSetFromMatrix(countData = cts,
                            colData = sam_vFAT,
                            design = ~ Batch + sex + twl_cat)

dds <- DESeq(dds)

resdata <- results(dds, contrast=c("twl_cat", 0, 1))

#print the number of significant genes
print(paste0("Number of significant genes: ", sum(resdata$padj < 0.1, na.rm=TRUE)))

#save the results to a csv file
write.csv(resdata, file=paste0(out_subfolder, "deseq2_results_", tissue, ".csv"), row.names=TRUE)

