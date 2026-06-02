#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(ExomeDepth)
})

parse_cli <- function(args) {
  cfg <- list()
  i <- 1
  while (i <= length(args)) {
    key <- args[[i]]
    if (key %in% c("-h", "--help")) {
      cfg[["help"]] <- TRUE
      i <- i + 1
      next
    }
    if (!startsWith(key, "--")) {
      stop("Unexpected argument: ", key)
    }
    key <- sub("^--", "", key)
    if (grepl("=", key, fixed = TRUE)) {
      parts <- strsplit(key, "=", fixed = TRUE)[[1]]
      cfg[[parts[[1]]]] <- paste(parts[-1], collapse = "=")
      i <- i + 1
      next
    }
    if (i == length(args) || startsWith(args[[i + 1]], "--")) {
      cfg[[key]] <- TRUE
      i <- i + 1
    } else {
      cfg[[key]] <- args[[i + 1]]
      i <- i + 2
    }
  }
  cfg
}

usage <- function() {
  cat(
    "Run ExomeDepth on one benchmark.\n\n",
    "Required:\n",
    "  --benchmark chaisson|hgsvc3\n",
    "  --target_bed PATH\n",
    "  --test_samples PATH\n",
    "  --reference_samples PATH\n",
    "  --bam_dir PATH\n",
    "  --calls_dir PATH\n",
    "  --counts_rds PATH\n\n",
    "Optional:\n",
    "  --reference_fasta PATH          Enables GC covariate if provided.\n",
    "  --formula 'cbind(test, reference) ~ GC' or '~ 1'\n",
    "  --chromosomes autosomes|all|pooled_all\n",
    "                                    Default all uses sex-aware X/Y reference selection.\n",
    "  --sample_sex_metadata PATH        Optional CSV/TSV with sample and sex columns.\n",
    "  --min_mapq 20\n",
    "  --read_width 300\n",
    "  --transition_probability 1e-4\n",
    "  --expected_cnv_length 50000\n",
    "  --subset_for_speed 0            0 means fit on all target rows.\n",
    "  --force_counts 0|1\n",
    "  --force_calls 0|1\n",
    "  --dry_run 0|1\n",
    sep = ""
  )
}

arg <- function(cfg, name, default = NULL) {
  if (!is.null(cfg[[name]])) cfg[[name]] else default
}

as_bool <- function(x) {
  if (is.logical(x)) return(isTRUE(x))
  tolower(as.character(x)) %in% c("1", "true", "t", "yes", "y")
}

read_sample_list <- function(path) {
  if (!file.exists(path)) stop("Sample list not found: ", path)
  samples <- readLines(path, warn = FALSE)
  samples <- trimws(samples)
  samples <- samples[nzchar(samples)]
  samples <- samples[!startsWith(samples, "#")]
  unique(samples)
}

ensure_parent <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
}

ensure_dir <- function(path) {
  dir.create(path, recursive = TRUE, showWarnings = FALSE)
}

bam_path_for_sample <- function(bam_dir, sample) {
  file.path(bam_dir, paste0(sample, ".exome.bam"))
}

check_bams <- function(bam_dir, samples) {
  bams <- vapply(samples, function(sample) bam_path_for_sample(bam_dir, sample), character(1))
  bai <- paste0(bams, ".bai")
  missing_bam <- bams[!file.exists(bams)]
  missing_bai <- bai[!file.exists(bai)]
  if (length(missing_bam) > 0) stop("Missing BAM files:\n", paste(missing_bam, collapse = "\n"))
  if (length(missing_bai) > 0) stop("Missing BAI files:\n", paste(missing_bai, collapse = "\n"))
  list(bams = bams, bai = bai)
}

needs_chr_prefix <- function(target_bed) {
  first_col <- read.table(target_bed, sep = "\t", header = FALSE, nrows = 1, stringsAsFactors = FALSE)[[1]]
  !startsWith(as.character(first_col), "chr")
}

sample_count_col <- function(sample) {
  paste0(sample, ".exome.bam")
}

write_count_manifest <- function(counts, samples, bam_files, path) {
  rows <- data.frame(
    sample = samples,
    bam = unname(bam_files),
    count_column = vapply(samples, sample_count_col, character(1)),
    total_count = NA_real_,
    stringsAsFactors = FALSE
  )
  for (i in seq_len(nrow(rows))) {
    col <- rows$count_column[[i]]
    if (col %in% colnames(counts)) {
      rows$total_count[[i]] <- sum(counts[[col]], na.rm = TRUE)
    }
  }
  ensure_parent(path)
  write.csv(rows, path, row.names = FALSE)
}

load_or_build_counts <- function(cfg, samples, include_chr) {
  target_bed <- arg(cfg, "target_bed")
  bam_dir <- arg(cfg, "bam_dir")
  counts_rds <- arg(cfg, "counts_rds")
  force_counts <- as_bool(arg(cfg, "force_counts", "0"))
  min_mapq <- as.numeric(arg(cfg, "min_mapq", "20"))
  read_width <- as.numeric(arg(cfg, "read_width", "300"))
  reference_fasta <- arg(cfg, "reference_fasta", "")
  if (!nzchar(reference_fasta)) reference_fasta <- NULL

  paths <- check_bams(bam_dir, samples)
  required_cols <- vapply(samples, sample_count_col, character(1))
  if (!force_counts && file.exists(counts_rds)) {
    message("Load cached count matrix: ", counts_rds)
    counts <- readRDS(counts_rds)
    missing_cols <- setdiff(required_cols, colnames(counts))
    if (length(missing_cols) == 0) {
      return(counts)
    }
    message("Cached count matrix is missing columns: ", paste(missing_cols, collapse = ", "))
    message("Rebuilding count matrix.")
  }

  if (!file.exists(target_bed)) stop("Target BED not found: ", target_bed)
  if (!is.null(reference_fasta) && !file.exists(reference_fasta)) {
    stop("Reference FASTA not found: ", reference_fasta)
  }

  message("Build ExomeDepth count matrix.")
  message("Target BED: ", target_bed)
  message("Samples: ", length(samples))
  counts <- getBamCounts(
    bed.file = target_bed,
    bam.files = paths$bams,
    index.files = paths$bai,
    min.mapq = min_mapq,
    read.width = read_width,
    include.chr = include_chr,
    referenceFasta = reference_fasta
  )
  ensure_parent(counts_rds)
  saveRDS(counts, counts_rds)
  write_count_manifest(counts, samples, paths$bams, sub("\\.rds$", "_manifest.csv", counts_rds))
  counts
}

choose_formula <- function(cfg, counts) {
  formula_arg <- arg(cfg, "formula", "")
  if (nzchar(formula_arg)) return(formula_arg)
  "cbind(test, reference) ~ 1"
}

subset_arg <- function(cfg) {
  value <- as.numeric(arg(cfg, "subset_for_speed", "0"))
  if (is.na(value) || value <= 0) NULL else value
}

min_informative_bins <- function(cfg) {
  value <- as.numeric(arg(cfg, "min_informative_bins", "10"))
  if (is.na(value) || value < 0) 10 else value
}

write_empty_calls <- function(path) {
  empty <- data.frame(
    chromosome = character(),
    start = integer(),
    end = integer(),
    type = character(),
    id = character(),
    BF = numeric(),
    reads.expected = integer(),
    reads.observed = integer(),
    reads.ratio = numeric(),
    call_partition = character(),
    stringsAsFactors = FALSE
  )
  ensure_parent(path)
  write.csv(empty, path, row.names = FALSE)
}

normalize_chromosome <- function(chromosome) {
  toupper(sub("^chr", "", as.character(chromosome), ignore.case = TRUE))
}

is_autosome <- function(chromosome) {
  chrom <- normalize_chromosome(chromosome)
  suppressWarnings(!is.na(as.integer(chrom)) & as.integer(chrom) >= 1 & as.integer(chrom) <= 22)
}

is_chr_x <- function(chromosome) {
  normalize_chromosome(chromosome) == "X"
}

is_chr_y <- function(chromosome) {
  normalize_chromosome(chromosome) == "Y"
}

filter_count_rows <- function(cfg, counts) {
  mode <- tolower(as.character(arg(cfg, "chromosomes", "all")))
  if (!mode %in% c("autosomes", "all", "pooled_all")) {
    stop("--chromosomes must be autosomes, all, or pooled_all")
  }
  if (mode %in% c("all", "pooled_all")) {
    return(counts)
  }
  keep <- is_autosome(counts$chromosome)
  message("Autosome-only calling: keeping ", sum(keep), " of ", nrow(counts), " target rows.")
  counts[keep, , drop = FALSE]
}

count_partition <- function(counts, partition) {
  keep <- switch(
    partition,
    autosomes = is_autosome(counts$chromosome),
    chrX = is_chr_x(counts$chromosome),
    chrY = is_chr_y(counts$chromosome),
    stop("Unsupported partition: ", partition)
  )
  counts[keep, , drop = FALSE]
}

normalize_sex <- function(value) {
  token <- tolower(trimws(as.character(value)))
  if (token %in% c("m", "male", "1")) return("male")
  if (token %in% c("f", "female", "2")) return("female")
  NA_character_
}

read_sample_sex_metadata <- function(path) {
  if (is.null(path) || !nzchar(path)) return(character())
  if (!file.exists(path)) stop("Sample sex metadata not found: ", path)
  if (grepl("\\.csv$", path, ignore.case = TRUE)) {
    df <- read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
  } else {
    df <- read.delim(path, stringsAsFactors = FALSE, check.names = FALSE)
  }
  columns <- tolower(gsub("[^a-z0-9]+", "_", colnames(df)))
  sample_idx <- match(TRUE, columns %in% c("sample", "sample_id", "subject_id", "id"))
  sex_idx <- match(TRUE, columns %in% c("sex", "gender"))
  if (is.na(sample_idx) || is.na(sex_idx)) {
    stop("Sample sex metadata must contain sample/sample_id and sex/gender columns: ", path)
  }
  samples <- trimws(as.character(df[[sample_idx]]))
  sex <- vapply(df[[sex_idx]], normalize_sex, character(1))
  keep <- nzchar(samples) & !is.na(sex)
  stats::setNames(sex[keep], samples[keep])
}

infer_sample_sex <- function(cfg, counts, samples) {
  metadata <- read_sample_sex_metadata(arg(cfg, "sample_sex_metadata", ""))
  result <- rep(NA_character_, length(samples))
  names(result) <- samples
  metadata_hits <- intersect(samples, names(metadata))
  result[metadata_hits] <- metadata[metadata_hits]

  auto_rows <- is_autosome(counts$chromosome)
  x_rows <- is_chr_x(counts$chromosome)
  y_rows <- is_chr_y(counts$chromosome)
  male_y_ratio <- as.numeric(arg(cfg, "male_y_ratio", "0.05"))
  female_y_ratio <- as.numeric(arg(cfg, "female_y_ratio", "0.02"))

  for (sample in samples[is.na(result)]) {
    col <- sample_count_col(sample)
    if (!col %in% colnames(counts)) next
    auto_mean <- mean(counts[[col]][auto_rows], na.rm = TRUE)
    if (!is.finite(auto_mean) || auto_mean <= 0) next
    x_ratio <- if (any(x_rows)) mean(counts[[col]][x_rows], na.rm = TRUE) / auto_mean else NA_real_
    y_ratio <- if (any(y_rows)) mean(counts[[col]][y_rows], na.rm = TRUE) / auto_mean else NA_real_

    if (is.finite(y_ratio) && y_ratio >= male_y_ratio) {
      result[[sample]] <- "male"
    } else if (is.finite(y_ratio) && y_ratio <= female_y_ratio) {
      result[[sample]] <- "female"
    } else if (is.finite(x_ratio) && x_ratio < 0.85) {
      result[[sample]] <- "male"
    } else if (is.finite(x_ratio) && x_ratio > 0.95) {
      result[[sample]] <- "female"
    }
  }

  unresolved <- names(result)[is.na(result)]
  if (length(unresolved) > 0) {
    stop("Could not infer sex for sample(s): ", paste(unresolved, collapse = ", "),
         ". Provide --sample_sex_metadata with sample and sex columns.")
  }

  message("Sample sex assignments:")
  for (sample in names(result)) {
    message("  ", sample, ": ", result[[sample]])
  }
  result
}

safe_hmm_type_to_label <- function(type_values) {
  labels <- rep(NA_character_, length(type_values))
  labels[type_values == 1] <- "deletion"
  labels[type_values == 2] <- "duplication"
  labels[type_values == -1] <- "deletion"
  labels[type_values == -2] <- "duplication"
  labels
}

call_cnvs_safe <- function(model, chromosome, start, end, name, transition.probability, expected.CNV.length) {
  if (length(model@phi) == 0) {
    message("The vector phi does not seem initialized; no calling will happen.")
    model@CNV.calls <- data.frame()
    return(model)
  }
  if (length(start) != length(chromosome) || length(end) != length(chromosome) || length(name) != length(chromosome)) {
    stop("Chromosome, name, start, and end vectors must have the same length.")
  }
  if (nrow(model@likelihood) != length(chromosome)) {
    stop("Annotation vectors must have the same length as the ExomeDepth likelihood matrix.")
  }

  chr.names.used <- unique(as.character(chromosome))
  chr.levels <- c(as.character(seq(1, 22)), chr.names.used[!chr.names.used %in% as.character(seq(1, 22))])
  chr.levels <- chr.levels[chr.levels %in% chr.names.used]
  annotations <- data.frame(
    name = name,
    chromosome = factor(chromosome, levels = chr.levels),
    start = start,
    end = end,
    stringsAsFactors = FALSE
  )
  new_order <- order(annotations$chromosome, 0.5 * (annotations$start + annotations$end))
  if (sum(new_order != seq_len(nrow(annotations))) > 0) {
    message("Positions of exons seem non ordered, so ExomeDepth will reorder the data according to chromosome and position")
    model@test <- model@test[new_order]
    model@reference <- model@reference[new_order]
    model@likelihood <- model@likelihood[new_order, ]
    annotations <- annotations[new_order, ]
  }
  model@annotations <- annotations
  model@cor.test.reference <- cor(model@test, model@reference)
  message("Correlation between reference and tests count is ", signif(model@cor.test.reference, 5))
  message("To get meaningful result, this correlation should really be above 0.97. If this is not the case, consider the output of ExomeDepth as less reliable (i.e. most likely a high false positive rate)")

  total <- model@test + model@reference
  transitions <- matrix(
    nrow = 3,
    ncol = 3,
    c(1 - transition.probability, transition.probability / 2, transition.probability / 2,
      0.5, 0.5, 0,
      0.5, 0, 0.5),
    byrow = TRUE
  )

  final <- data.frame()
  shift <- 0
  for (chrom in unique(model@annotations$chromosome)) {
    good.pos <- which(model@annotations$chromosome == chrom)
    loc.annotations <- model@annotations[good.pos, ]
    loc.expected <- model@expected[good.pos]
    loc.test <- model@test[good.pos]
    loc.total <- total[good.pos]
    loc.likelihood <- rbind(c(-Inf, 0, -Inf), model@likelihood[good.pos, c(2, 1, 3)], c(-100, 0, -100))
    my.calls <- viterbi.hmm(
      transitions,
      loglikelihood = loc.likelihood,
      positions = as.integer(c(
        loc.annotations$start[1] - 2 * expected.CNV.length,
        loc.annotations$start,
        loc.annotations$end[length(good.pos)] + 2 * expected.CNV.length
      )),
      expected.CNV.length = expected.CNV.length
    )
    my.calls$calls$start.p <- my.calls$calls$start.p - 1
    my.calls$calls$end.p <- my.calls$calls$end.p - 1
    loc.likelihood <- loc.likelihood[-c(1, nrow(loc.likelihood)), c(2, 1, 3), drop = FALSE]

    if (nrow(my.calls$calls) > 0) {
      labels <- safe_hmm_type_to_label(my.calls$calls$type)
      valid <- !is.na(labels) & my.calls$calls$start.p >= 1 & my.calls$calls$end.p >= my.calls$calls$start.p &
        my.calls$calls$end.p <= nrow(loc.annotations)
      if (sum(!valid) > 0) {
        message("Dropped ", sum(!valid), " invalid HMM calls for chromosome ", chrom, ".")
      }
      if (!any(valid)) {
        shift <- shift + length(good.pos)
        next
      }
      calls <- my.calls$calls[valid, , drop = FALSE]
      labels <- labels[valid]
      calls$start <- loc.annotations$start[calls$start.p]
      calls$end <- loc.annotations$end[calls$end.p]
      calls$chromosome <- as.character(loc.annotations$chromosome[calls$start.p])
      calls$id <- paste("chr", calls$chromosome, ":", calls$start, "-", calls$end, sep = "")
      calls$id <- gsub(pattern = "chrchr", replacement = "chr", calls$id)
      calls$type <- labels
      calls$BF <- NA
      calls$reads.expected <- NA
      calls$reads.observed <- NA
      for (ir in seq_len(nrow(calls))) {
        state_col <- if (calls$type[ir] == "deletion") 1 else 3
        calls$BF[ir] <- sum(loc.likelihood[calls$start.p[ir]:calls$end.p[ir], state_col] -
          loc.likelihood[calls$start.p[ir]:calls$end.p[ir], 2])
        calls$reads.expected[ir] <- sum(loc.total[calls$start.p[ir]:calls$end.p[ir]] *
          loc.expected[calls$start.p[ir]:calls$end.p[ir]])
        calls$reads.observed[ir] <- sum(loc.test[calls$start.p[ir]:calls$end.p[ir]])
      }
      calls$reads.expected <- as.integer(calls$reads.expected)
      calls$reads.ratio <- signif(calls$reads.observed / calls$reads.expected, 3)
      calls$BF <- signif(log10(exp(1)) * calls$BF, 3)
      calls$start.p <- calls$start.p + shift
      calls$end.p <- calls$end.p + shift
      final <- rbind.data.frame(final, calls)
      message("Number of calls for chromosome ", chrom, " : ", nrow(calls))
    }
    shift <- shift + length(good.pos)
  }
  model@CNV.calls <- final
  model
}

run_one_sample <- function(cfg, counts, test_sample, reference_samples, formula_text, out_csv = NULL, call_partition = "pooled") {
  calls_dir <- arg(cfg, "calls_dir")
  ensure_dir(calls_dir)
  if (is.null(out_csv)) out_csv <- file.path(calls_dir, paste0(test_sample, "_exomedepth_calls.csv"))
  force_calls <- as_bool(arg(cfg, "force_calls", "0"))
  if (!force_calls && file.exists(out_csv)) {
    message("[", test_sample, "] Existing calls found, skip: ", out_csv)
    existing <- tryCatch(read.csv(out_csv, stringsAsFactors = FALSE), error = function(e) data.frame())
    return(data.frame(
      sample = test_sample,
      status = "skipped_existing",
      selected_references = NA_character_,
      calls = nrow(existing),
      output_csv = out_csv,
      call_partition = call_partition,
      stringsAsFactors = FALSE
    ))
  }

  if (nrow(counts) == 0) {
    message("[", test_sample, "] No target rows for ", call_partition, "; writing empty call file.")
    write_empty_calls(out_csv)
    return(data.frame(
      sample = test_sample,
      status = "no_targets",
      selected_references = "",
      calls = 0,
      output_csv = out_csv,
      call_partition = call_partition,
      stringsAsFactors = FALSE
    ))
  }

  test_col <- sample_count_col(test_sample)
  ref_cols <- vapply(reference_samples, sample_count_col, character(1))
  missing_cols <- setdiff(c(test_col, ref_cols), colnames(counts))
  if (length(missing_cols) > 0) {
    stop("[", test_sample, "] Missing count columns: ", paste(missing_cols, collapse = ", "))
  }

  informative_bins <- sum(counts[[test_col]] > 5, na.rm = TRUE)
  min_bins <- min_informative_bins(cfg)
  if (informative_bins < min_bins) {
    message("[", test_sample, "] Only ", informative_bins, " bins with >5 reads for ", call_partition,
            "; writing empty call file.")
    write_empty_calls(out_csv)
    return(data.frame(
      sample = test_sample,
      status = "low_coverage_partition",
      selected_references = "",
      calls = 0,
      output_csv = out_csv,
      call_partition = call_partition,
      stringsAsFactors = FALSE
    ))
  }

  bin_length <- counts$end - counts$start + 1
  ref_matrix <- as.matrix(counts[, ref_cols, drop = FALSE])
  colnames(ref_matrix) <- reference_samples

  message("[", test_sample, "] Select ExomeDepth reference set.")
  ref_choice <- tryCatch(
    select.reference.set(
      test.counts = counts[[test_col]],
      reference.counts = ref_matrix,
      bin.length = bin_length,
      data = counts,
      formula = formula_text
    ),
    error = function(e) {
      message("[", test_sample, "] Reference selection failed for ", call_partition, ": ", conditionMessage(e))
      NULL
    }
  )
  if (is.null(ref_choice)) {
    write_empty_calls(out_csv)
    return(data.frame(
      sample = test_sample,
      status = "reference_selection_failed",
      selected_references = "",
      calls = 0,
      output_csv = out_csv,
      call_partition = call_partition,
      stringsAsFactors = FALSE
    ))
  }
  selected_refs <- ref_choice$reference.choice
  if (length(selected_refs) == 0 || all(is.na(selected_refs))) {
    message("[", test_sample, "] No reference set selected; writing empty call file.")
    write_empty_calls(out_csv)
    return(data.frame(
      sample = test_sample,
      status = "no_reference",
      selected_references = "",
      calls = 0,
      output_csv = out_csv,
      call_partition = call_partition,
      stringsAsFactors = FALSE
    ))
  }

  ref_counts <- rowSums(ref_matrix[, selected_refs, drop = FALSE])
  message("[", test_sample, "] Fit ExomeDepth model with references: ", paste(selected_refs, collapse = ", "))
  model <- new(
    "ExomeDepth",
    test = counts[[test_col]],
    reference = ref_counts,
    formula = formula_text,
    data = counts,
    subset.for.speed = subset_arg(cfg),
    verbose = TRUE
  )

  target_names <- paste(counts$chromosome, counts$start, counts$end, sep = ":")
  model <- call_cnvs_safe(
    model,
    chromosome = counts$chromosome,
    start = counts$start,
    end = counts$end,
    name = target_names,
    transition.probability = as.numeric(arg(cfg, "transition_probability", "1e-4")),
    expected.CNV.length = as.numeric(arg(cfg, "expected_cnv_length", "50000"))
  )

  calls <- model@CNV.calls
  ensure_parent(out_csv)
  if (nrow(calls) == 0) {
    write_empty_calls(out_csv)
  } else {
    calls$call_partition <- call_partition
    write.csv(calls, out_csv, row.names = FALSE)
  }

  data.frame(
    sample = test_sample,
    status = "called",
    selected_references = paste(selected_refs, collapse = ";"),
    calls = nrow(calls),
    output_csv = out_csv,
    call_partition = call_partition,
    stringsAsFactors = FALSE
  )
}

read_calls_or_empty <- function(path) {
  if (!file.exists(path) || file.info(path)$size == 0) return(data.frame())
  df <- read.csv(path, stringsAsFactors = FALSE)
  if (nrow(df) == 0) return(data.frame())
  df
}

bind_call_tables <- function(tables) {
  tables <- tables[vapply(tables, nrow, integer(1)) > 0]
  if (length(tables) == 0) return(data.frame())
  columns <- unique(unlist(lapply(tables, colnames)))
  aligned <- lapply(tables, function(df) {
    missing <- setdiff(columns, colnames(df))
    for (col in missing) df[[col]] <- NA
    df[, columns, drop = FALSE]
  })
  do.call(rbind, aligned)
}

run_one_sample_sex_aware <- function(cfg, counts, test_sample, reference_samples, formula_text, sex_by_sample) {
  calls_dir <- arg(cfg, "calls_dir")
  ensure_dir(calls_dir)
  final_csv <- file.path(calls_dir, paste0(test_sample, "_exomedepth_calls.csv"))
  force_calls <- as_bool(arg(cfg, "force_calls", "0"))
  if (!force_calls && file.exists(final_csv)) {
    message("[", test_sample, "] Existing merged calls found, skip: ", final_csv)
    existing <- tryCatch(read.csv(final_csv, stringsAsFactors = FALSE), error = function(e) data.frame())
    return(data.frame(
      sample = test_sample,
      status = "skipped_existing",
      selected_references = NA_character_,
      calls = nrow(existing),
      output_csv = final_csv,
      call_partition = "sex_aware_all",
      stringsAsFactors = FALSE
    ))
  }

  part_dir <- file.path(calls_dir, "_sex_aware_parts")
  ensure_dir(part_dir)
  test_sex <- sex_by_sample[[test_sample]]
  male_refs <- reference_samples[sex_by_sample[reference_samples] == "male"]
  female_refs <- reference_samples[sex_by_sample[reference_samples] == "female"]
  same_sex_refs <- reference_samples[sex_by_sample[reference_samples] == test_sex]
  summaries <- list()
  part_paths <- character()

  add_partition <- function(partition, part_counts, part_refs) {
    if (length(part_refs) == 0) {
      message("[", test_sample, "] No ", partition, " reference samples; no calls will be emitted for this partition.")
      return(data.frame(
        sample = test_sample,
        status = "no_reference",
        selected_references = "",
        calls = 0,
        output_csv = "",
        call_partition = partition,
        stringsAsFactors = FALSE
      ))
    }
    part_csv <- file.path(part_dir, paste0(test_sample, "_", partition, "_exomedepth_calls.csv"))
    part_paths <<- c(part_paths, part_csv)
    run_one_sample(cfg, part_counts, test_sample, part_refs, formula_text, part_csv, partition)
  }

  summaries[["autosomes"]] <- add_partition("autosomes", count_partition(counts, "autosomes"), reference_samples)
  if (any(is_chr_x(counts$chromosome))) {
    summaries[["chrX"]] <- add_partition("chrX", count_partition(counts, "chrX"), same_sex_refs)
  }
  if (any(is_chr_y(counts$chromosome))) {
    if (test_sex == "male") {
      summaries[["chrY"]] <- add_partition("chrY", count_partition(counts, "chrY"), male_refs)
    } else {
      message("[", test_sample, "] Female sample; no chrY ExomeDepth calls emitted.")
      summaries[["chrY"]] <- data.frame(
        sample = test_sample,
        status = "female_no_chrY_calling",
        selected_references = "",
        calls = 0,
        output_csv = "",
        call_partition = "chrY",
        stringsAsFactors = FALSE
      )
    }
  }

  merged_calls <- bind_call_tables(lapply(part_paths, read_calls_or_empty))
  if (nrow(merged_calls) == 0) {
    write_empty_calls(final_csv)
  } else {
    write.csv(merged_calls, final_csv, row.names = FALSE)
  }

  part_summary <- do.call(rbind, summaries)
  selected_summary <- paste(
    paste(part_summary$call_partition, part_summary$selected_references, sep = ":"),
    collapse = "|"
  )
  data.frame(
    sample = test_sample,
    status = "called_sex_aware",
    selected_references = selected_summary,
    calls = nrow(merged_calls),
    output_csv = final_csv,
    call_partition = "sex_aware_all",
    stringsAsFactors = FALSE
  )
}

main <- function() {
  cfg <- parse_cli(commandArgs(trailingOnly = TRUE))
  if (as_bool(arg(cfg, "help", FALSE))) {
    usage()
    quit(status = 0)
  }

  benchmark <- arg(cfg, "benchmark", "")
  if (!benchmark %in% c("chaisson", "hgsvc3")) {
    stop("--benchmark must be chaisson or hgsvc3")
  }

  required <- c("target_bed", "test_samples", "reference_samples", "bam_dir", "calls_dir", "counts_rds")
  missing <- required[vapply(required, function(x) is.null(arg(cfg, x)), logical(1))]
  if (length(missing) > 0) stop("Missing required arguments: ", paste(missing, collapse = ", "))

  test_samples <- read_sample_list(arg(cfg, "test_samples"))
  reference_samples <- read_sample_list(arg(cfg, "reference_samples"))
  all_samples <- unique(c(test_samples, reference_samples))
  overlap <- intersect(test_samples, reference_samples)
  if (length(overlap) > 0) stop("Test samples cannot also be references: ", paste(overlap, collapse = ", "))

  include_chr <- needs_chr_prefix(arg(cfg, "target_bed"))
  message("ExomeDepth benchmark: ", benchmark)
  message("Test samples: ", paste(test_samples, collapse = ", "))
  message("Reference samples: ", paste(reference_samples, collapse = ", "))
  message("include.chr for getBamCounts: ", include_chr)

  check_bams(arg(cfg, "bam_dir"), all_samples)
  if (as_bool(arg(cfg, "dry_run", "0"))) {
    message("Dry run completed; no count/call files written.")
    quit(status = 0)
  }

  counts <- load_or_build_counts(cfg, all_samples, include_chr)
  mode <- tolower(as.character(arg(cfg, "chromosomes", "all")))
  counts <- filter_count_rows(cfg, counts)
  formula_text <- choose_formula(cfg, counts)
  message("Model formula: ", formula_text)

  if (mode == "all") {
    sex_by_sample <- infer_sample_sex(cfg, counts, all_samples)
    summary_rows <- lapply(test_samples, function(sample) {
      run_one_sample_sex_aware(cfg, counts, sample, reference_samples, formula_text, sex_by_sample)
    })
  } else {
    summary_rows <- lapply(test_samples, function(sample) {
      partition <- if (mode == "autosomes") "autosomes" else "pooled_all"
      run_one_sample(cfg, counts, sample, reference_samples, formula_text, call_partition = partition)
    })
  }
  summary <- do.call(rbind, summary_rows)
  summary_csv <- file.path(dirname(arg(cfg, "calls_dir")), "exomedepth_call_summary.csv")
  write.csv(summary, summary_csv, row.names = FALSE)
  message("Saved call summary: ", summary_csv)
  message("Saved ExomeDepth calls: ", arg(cfg, "calls_dir"))
}

main()
