#!/usr/bin/env python3
"""Export RData/Robj Seurat objects into Python-friendly files."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path


R_EXPORTER = r'''
args <- commandArgs(trailingOnly = TRUE)
input_path <- normalizePath(args[[1]], mustWork = TRUE)
output_dir <- args[[2]]
dense_csv <- identical(args[[3]], "TRUE")

suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(jsonlite)
})

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

safe_name <- function(x) {
  x <- gsub("[^A-Za-z0-9._-]+", "_", x)
  ifelse(nchar(x) == 0, "object", x)
}

write_csv <- function(x, path, row_label = NULL) {
  x <- as.data.frame(x, check.names = FALSE)
  if (!is.null(row_label)) {
    ids <- data.frame(rownames(x), check.names = FALSE)
    names(ids) <- row_label
    x <- cbind(ids, x)
  }
  write.csv(x, path, row.names = FALSE, na = "")
}

write_tsv_gz <- function(x, path) {
  con <- gzfile(path, "wt")
  on.exit(close(con), add = TRUE)
  write.table(x, con, sep = "\t", quote = FALSE,
              row.names = FALSE, col.names = FALSE)
}

write_mtx_gz <- function(x, path) {
  if (!inherits(x, "sparseMatrix")) {
    x <- Matrix(x, sparse = TRUE)
  }
  temporary <- tempfile(fileext = ".mtx")
  on.exit(unlink(temporary), add = TRUE)
  writeMM(x, temporary)

  input <- file(temporary, "rb")
  output <- gzfile(path, "wb")
  tryCatch(
    repeat {
      chunk <- readBin(input, what = "raw", n = 1024 * 1024)
      if (length(chunk) == 0) break
      writeBin(chunk, output)
    },
    finally = {
      close(input)
      close(output)
    }
  )
}

get_layer <- function(object, assay, layer) {
  tryCatch(
    LayerData(object = object, assay = assay, layer = layer),
    error = function(e) GetAssayData(object, assay = assay, slot = layer)
  )
}

write_dense_csv_gz <- function(x, path) {
  con <- gzfile(path, "wt")
  on.exit(close(con), add = TRUE)
  write.table(as.matrix(x), con, sep = ",", quote = TRUE,
              row.names = TRUE, col.names = NA)
}

export_seurat <- function(object, object_name) {
  object_dir <- file.path(output_dir, safe_name(object_name))
  dir.create(object_dir, recursive = TRUE, showWarnings = FALSE)

  metadata <- object[[]]
  write_csv(metadata, file.path(object_dir, "cell_metadata.csv"), "cell_id")
  identities <- data.frame(
    cell_id = Cells(object),
    active_ident = as.character(Idents(object)),
    check.names = FALSE
  )
  write.csv(identities, file.path(object_dir, "cell_identities.csv"),
            row.names = FALSE)

  assay_info <- list()
  for (assay_name in Assays(object)) {
    assay <- object[[assay_name]]
    assay_dir <- file.path(object_dir, "assays", safe_name(assay_name))
    dir.create(assay_dir, recursive = TRUE, showWarnings = FALSE)

    feature_metadata <- assay[[]]
    if (nrow(feature_metadata) > 0) {
      write_csv(feature_metadata,
                file.path(assay_dir, "feature_metadata.csv"), "feature_id")
    }
    writeLines(VariableFeatures(object, assay = assay_name),
               file.path(assay_dir, "variable_features.txt"))

    layer_info <- list()
    for (layer_name in Layers(assay)) {
      matrix <- get_layer(object, assay_name, layer_name)
      if (is.null(matrix) || length(dim(matrix)) != 2) next

      layer_dir <- file.path(assay_dir, "layers", safe_name(layer_name))
      dir.create(layer_dir, recursive = TRUE, showWarnings = FALSE)
      write_mtx_gz(matrix, file.path(layer_dir, "matrix.mtx.gz"))
      write_tsv_gz(data.frame(rownames(matrix)),
                   file.path(layer_dir, "features.tsv.gz"))
      write_tsv_gz(data.frame(colnames(matrix)),
                   file.path(layer_dir, "cells.tsv.gz"))
      export_csv <- dense_csv || prod(dim(matrix)) <= 1000000
      if (export_csv) {
        write_dense_csv_gz(matrix, file.path(layer_dir, "matrix.csv.gz"))
      }

      layer_record <- list(
        rows = nrow(matrix),
        columns = ncol(matrix),
        storage_class = class(matrix)[[1]],
        matrix_market = file.path("assays", safe_name(assay_name), "layers",
                                  safe_name(layer_name), "matrix.mtx.gz")
      )
      if (export_csv) {
        layer_record$dense_csv <- file.path(
          "assays", safe_name(assay_name), "layers", safe_name(layer_name),
          "matrix.csv.gz"
        )
      }
      layer_info[[layer_name]] <- layer_record
    }
    assay_info[[assay_name]] <- list(
      features = nrow(assay),
      cells = ncol(assay),
      layers = layer_info
    )
  }

  reduction_info <- list()
  for (reduction_name in Reductions(object)) {
    reduction_dir <- file.path(object_dir, "reductions", safe_name(reduction_name))
    dir.create(reduction_dir, recursive = TRUE, showWarnings = FALSE)

    embeddings <- Embeddings(object, reduction = reduction_name)
    write_csv(embeddings, file.path(reduction_dir, "cell_embeddings.csv"),
              "cell_id")
    loadings <- tryCatch(Loadings(object, reduction = reduction_name),
                         error = function(e) NULL)
    if (!is.null(loadings) && length(loadings) > 0) {
      write_csv(loadings, file.path(reduction_dir, "feature_loadings.csv"),
                "feature_id")
    }
    reduction_info[[reduction_name]] <- list(
      cells = nrow(embeddings),
      dimensions = ncol(embeddings)
    )
  }

  graph_info <- list()
  for (graph_name in names(object@graphs)) {
    graph_dir <- file.path(object_dir, "graphs", safe_name(graph_name))
    dir.create(graph_dir, recursive = TRUE, showWarnings = FALSE)
    graph <- object@graphs[[graph_name]]
    write_mtx_gz(graph, file.path(graph_dir, "matrix.mtx.gz"))
    write_tsv_gz(data.frame(rownames(graph)), file.path(graph_dir, "cells.tsv.gz"))
    graph_info[[graph_name]] <- list(rows = nrow(graph), columns = ncol(graph))
  }

  if (length(object@commands) > 0) {
    writeLines(capture.output(print(object@commands)),
               file.path(object_dir, "command_log.txt"))
  }
  if (length(object@misc) > 0) {
    try(write_json(object@misc, file.path(object_dir, "misc.json"),
                   auto_unbox = TRUE, pretty = TRUE, null = "null"), silent = TRUE)
  }

  manifest <- list(
    object_name = object_name,
    object_class = class(object),
    project = Project(object),
    cells = length(Cells(object)),
    default_assay = DefaultAssay(object),
    assays = assay_info,
    reductions = reduction_info,
    graphs = graph_info
  )
  write_json(manifest, file.path(object_dir, "manifest.json"),
             auto_unbox = TRUE, pretty = TRUE, null = "null")
  manifest
}

export_generic <- function(object, object_name) {
  stem <- file.path(output_dir, safe_name(object_name))
  if (is.data.frame(object)) {
    write_csv(object, paste0(stem, ".csv"), "row_id")
    return(list(object_name = object_name, object_class = class(object),
                output = paste0(safe_name(object_name), ".csv")))
  }
  if (is.matrix(object) || inherits(object, "Matrix")) {
    dir.create(stem, recursive = TRUE, showWarnings = FALSE)
    write_mtx_gz(object, file.path(stem, "matrix.mtx.gz"))
    write_tsv_gz(data.frame(rownames(object)), file.path(stem, "rows.tsv.gz"))
    write_tsv_gz(data.frame(colnames(object)), file.path(stem, "columns.tsv.gz"))
    return(list(object_name = object_name, object_class = class(object),
                rows = nrow(object), columns = ncol(object)))
  }
  json_path <- paste0(stem, ".json")
  wrote_json <- !inherits(
    try(write_json(object, json_path, auto_unbox = TRUE, pretty = TRUE,
                   null = "null"), silent = TRUE),
    "try-error"
  )
  if (!wrote_json) {
    writeLines(capture.output(str(object, max.level = 4)), paste0(stem, "_structure.txt"))
  }
  list(object_name = object_name, object_class = class(object),
       output = if (wrote_json) basename(json_path) else paste0(safe_name(object_name), "_structure.txt"))
}

extension <- tolower(tools::file_ext(input_path))
loaded <- new.env(parent = emptyenv())
if (extension == "rds") {
  loaded[[tools::file_path_sans_ext(basename(input_path))]] <- readRDS(input_path)
} else {
  load(input_path, envir = loaded)
}

object_names <- ls(loaded, all.names = TRUE)
exports <- list()
for (object_name in object_names) {
  object <- loaded[[object_name]]
  exports[[object_name]] <- if (inherits(object, "Seurat")) {
    export_seurat(object, object_name)
  } else {
    export_generic(object, object_name)
  }
}

run_manifest <- list(
  input_file = basename(input_path),
  objects = exports,
  r_version = R.version.string,
  seurat_version = as.character(packageVersion("Seurat")),
  dense_csv = dense_csv
)
write_json(run_manifest, file.path(output_dir, "manifest.json"),
           auto_unbox = TRUE, pretty = TRUE, null = "null")
'''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Seurat assays, metadata, and reductions from an Robj/RData/RDS file."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path("data/binary_seurat_exn.Robj"),
        help="Input .Robj, .RData, or .rds file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/extracted"),
        help="Output directory (default: data/extracted)",
    )
    parser.add_argument(
        "--dense-csv",
        action="store_true",
        help="Also export every matrix layer as a large compressed CSV",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()

    if not input_path.is_file():
        raise SystemExit(f"Input file not found: {input_path}")
    rscript = shutil.which("Rscript")
    if not rscript:
        raise SystemExit("Rscript is required and was not found on PATH.")

    output_path.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".R", delete=False) as script:
        script.write(R_EXPORTER)
        script_path = Path(script.name)

    try:
        subprocess.run(
            [
                rscript,
                str(script_path),
                str(input_path),
                str(output_path),
                "TRUE" if args.dense_csv else "FALSE",
            ],
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"R conversion failed with exit code {exc.returncode}.") from exc
    finally:
        script_path.unlink(missing_ok=True)

    print(f"Exported {input_path.name} to {output_path}")


if __name__ == "__main__":
    main()
