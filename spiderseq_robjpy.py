#!/usr/bin/env python3
"""Export SPIDER-seq Seurat RDS objects to Python-friendly files."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path


R_EXPORTER = r'''
args <- commandArgs(trailingOnly = TRUE)
input_path <- normalizePath(args[[1]], mustWork = TRUE)
output_dir <- args[[2]]

suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(jsonlite)
})

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

relative_path <- function(...) {
  paste(..., sep = "/")
}

write_csv_gz <- function(x, path, row_label = NULL) {
  x <- as.data.frame(x, check.names = FALSE)
  if (!is.null(row_label)) {
    ids <- data.frame(rownames(x), check.names = FALSE)
    names(ids) <- row_label
    x <- cbind(ids, x)
  }
  con <- gzfile(path, "wt")
  on.exit(close(con), add = TRUE)
  write.csv(x, con, row.names = FALSE, na = "")
}

write_tsv_gz <- function(x, path) {
  con <- gzfile(path, "wt")
  on.exit(close(con), add = TRUE)
  write.table(x, con, sep = "\t", quote = FALSE,
              row.names = FALSE, col.names = FALSE, na = "")
}

write_mtx_gz <- function(x, path) {
  temporary <- tempfile(fileext = ".mtx")
  on.exit(unlink(temporary), add = TRUE)
  writeMM(x, temporary)

  input <- file(temporary, "rb")
  output <- gzfile(path, "wb", compression = 6)
  tryCatch(
    repeat {
      chunk <- readBin(input, what = "raw", n = 8 * 1024 * 1024)
      if (length(chunk) == 0) break
      writeBin(chunk, output)
    },
    finally = {
      close(input)
      close(output)
    }
  )
}

write_npy <- function(x, path) {
  dimensions <- dim(x)
  if (is.null(dimensions) || length(dimensions) != 2) {
    stop("NumPy export requires a two-dimensional matrix")
  }

  header <- sprintf(
    "{'descr': '<f8', 'fortran_order': True, 'shape': (%d, %d), }",
    dimensions[[1]], dimensions[[2]]
  )
  padding <- (64 - ((10 + nchar(header, type = "bytes") + 1) %% 64)) %% 64
  header <- paste0(header, strrep(" ", padding), "\n")

  con <- file(path, "wb")
  on.exit(close(con), add = TRUE)
  writeBin(as.raw(c(147, 78, 85, 77, 80, 89, 1, 0)), con)
  writeBin(nchar(header, type = "bytes"), con, size = 2, endian = "little")
  writeChar(header, con, eos = NULL, useBytes = TRUE)
  writeBin(as.double(x), con, size = 8, endian = "little")
}

get_layer <- function(object, assay, layer) {
  tryCatch(
    LayerData(object = object, assay = assay, layer = layer),
    error = function(e) GetAssayData(object, assay = assay, slot = layer)
  )
}

matrix_nnz <- function(x) {
  if (inherits(x, "sparseMatrix")) length(x@x) else sum(x != 0, na.rm = TRUE)
}

export_assay <- function(object, assay_name) {
  assay <- object[[assay_name]]
  assay_safe <- gsub("[^A-Za-z0-9._-]+", "_", assay_name)
  assay_dir <- file.path(output_dir, "assays", assay_safe)
  dir.create(assay_dir, recursive = TRUE, showWarnings = FALSE)

  feature_metadata <- assay[[]]
  feature_metadata_path <- NULL
  if (ncol(feature_metadata) > 0) {
    feature_metadata_path <- relative_path(
      "assays", assay_safe, "feature_metadata.csv.gz"
    )
    write_csv_gz(
      feature_metadata,
      file.path(output_dir, feature_metadata_path),
      "feature_id"
    )
  }

  variable_features_path <- relative_path(
    "assays", assay_safe, "variable_features.txt"
  )
  writeLines(
    VariableFeatures(object, assay = assay_name),
    file.path(output_dir, variable_features_path)
  )

  layer_info <- list()
  for (layer_name in Layers(assay)) {
    matrix <- get_layer(object, assay_name, layer_name)
    if (is.null(matrix) || length(dim(matrix)) != 2) next

    layer_safe <- gsub("[^A-Za-z0-9._-]+", "_", layer_name)
    layer_dir <- file.path(assay_dir, "layers", layer_safe)
    dir.create(layer_dir, recursive = TRUE, showWarnings = FALSE)
    features_path <- relative_path(
      "assays", assay_safe, "layers", layer_safe, "features.tsv.gz"
    )
    cells_path <- relative_path(
      "assays", assay_safe, "layers", layer_safe, "cells.tsv.gz"
    )
    write_tsv_gz(data.frame(rownames(matrix)), file.path(output_dir, features_path))
    write_tsv_gz(data.frame(colnames(matrix)), file.path(output_dir, cells_path))

    if (inherits(matrix, "sparseMatrix")) {
      matrix_path <- relative_path(
        "assays", assay_safe, "layers", layer_safe, "matrix.mtx.gz"
      )
      matrix_format <- "matrix_market_gzip"
      write_mtx_gz(matrix, file.path(output_dir, matrix_path))
    } else {
      matrix_path <- relative_path(
        "assays", assay_safe, "layers", layer_safe, "matrix.npy"
      )
      matrix_format <- "numpy_npy_float64_fortran"
      write_npy(matrix, file.path(output_dir, matrix_path))
    }

    layer_info[[layer_name]] <- list(
      rows = nrow(matrix),
      columns = ncol(matrix),
      nonzero = matrix_nnz(matrix),
      storage_class = class(matrix)[[1]],
      orientation = "features_by_cells",
      matrix_format = matrix_format,
      matrix = matrix_path,
      features = features_path,
      cells = cells_path
    )
    cat(sprintf(
      "  exported %s/%s (%d features x %d cells)\n",
      assay_name, layer_name, nrow(matrix), ncol(matrix)
    ))
    flush.console()
    rm(matrix)
    gc()
  }

  list(
    features = nrow(assay),
    cells = ncol(assay),
    feature_metadata = feature_metadata_path,
    variable_features = variable_features_path,
    layers = layer_info
  )
}

export_reductions <- function(object) {
  reduction_info <- list()
  for (reduction_name in Reductions(object)) {
    reduction_safe <- gsub("[^A-Za-z0-9._-]+", "_", reduction_name)
    reduction_dir <- file.path(output_dir, "reductions", reduction_safe)
    dir.create(reduction_dir, recursive = TRUE, showWarnings = FALSE)

    embeddings <- Embeddings(object, reduction = reduction_name)
    embeddings_path <- relative_path(
      "reductions", reduction_safe, "cell_embeddings.csv.gz"
    )
    write_csv_gz(
      embeddings,
      file.path(output_dir, embeddings_path),
      "cell_id"
    )

    loadings <- tryCatch(
      Loadings(object, reduction = reduction_name),
      error = function(e) NULL
    )
    loadings_path <- NULL
    if (!is.null(loadings) && length(loadings) > 0) {
      loadings_path <- relative_path(
        "reductions", reduction_safe, "feature_loadings.csv.gz"
      )
      write_csv_gz(
        loadings,
        file.path(output_dir, loadings_path),
        "feature_id"
      )
    }
    reduction_info[[reduction_name]] <- list(
      cells = nrow(embeddings),
      dimensions = ncol(embeddings),
      embeddings = embeddings_path,
      loadings = loadings_path
    )
  }
  reduction_info
}

export_graphs <- function(object) {
  graph_info <- list()
  for (graph_name in names(object@graphs)) {
    graph_safe <- gsub("[^A-Za-z0-9._-]+", "_", graph_name)
    graph_dir <- file.path(output_dir, "graphs", graph_safe)
    dir.create(graph_dir, recursive = TRUE, showWarnings = FALSE)
    graph <- object@graphs[[graph_name]]
    matrix_path <- relative_path("graphs", graph_safe, "matrix.mtx.gz")
    cells_path <- relative_path("graphs", graph_safe, "cells.tsv.gz")
    write_mtx_gz(graph, file.path(output_dir, matrix_path))
    write_tsv_gz(data.frame(rownames(graph)), file.path(output_dir, cells_path))
    graph_info[[graph_name]] <- list(
      rows = nrow(graph),
      columns = ncol(graph),
      nonzero = matrix_nnz(graph),
      matrix = matrix_path,
      cells = cells_path
    )
  }
  graph_info
}

export_tools <- function(object) {
  tool_info <- list()
  for (tool_name in names(object@tools)) {
    tool <- object@tools[[tool_name]]
    tool_safe <- gsub("[^A-Za-z0-9._-]+", "_", tool_name)
    tool_dir <- file.path(output_dir, "tools", tool_safe)
    dir.create(tool_dir, recursive = TRUE, showWarnings = FALSE)
    files <- list()

    if (inherits(tool, "IntegrationData")) {
      for (slot_name in slotNames(tool)) {
        value <- slot(tool, slot_name)
        if (is.null(value) || length(value) == 0) next
        safe_slot <- gsub("[^A-Za-z0-9._-]+", "_", slot_name)
        if (is.data.frame(value) || is.matrix(value)) {
          path <- relative_path("tools", tool_safe, paste0(safe_slot, ".csv.gz"))
          write_csv_gz(value, file.path(output_dir, path), "row_id")
          files[[slot_name]] <- path
        } else {
          path <- relative_path("tools", tool_safe, paste0(safe_slot, "_structure.txt"))
          writeLines(
            capture.output(str(value, max.level = 4)),
            file.path(output_dir, path)
          )
          files[[slot_name]] <- path
        }
      }
    } else {
      path <- relative_path("tools", tool_safe, "structure.txt")
      writeLines(
        capture.output(str(tool, max.level = 5)),
        file.path(output_dir, path)
      )
      files$structure <- path
    }
    tool_info[[tool_name]] <- list(class = class(tool), files = files)
  }
  tool_info
}

object <- readRDS(input_path)
if (!inherits(object, "Seurat")) {
  stop(sprintf("Expected a Seurat object, found: %s", paste(class(object), collapse = ", ")))
}

cat(sprintf("Exporting %s\n", basename(input_path)))
flush.console()

metadata_path <- "cell_metadata.csv.gz"
write_csv_gz(object[[]], file.path(output_dir, metadata_path), "cell_id")
metadata_schema <- vapply(object[[]], function(x) paste(class(x), collapse = ","), character(1))
write_json(
  as.list(metadata_schema),
  file.path(output_dir, "cell_metadata_schema.json"),
  auto_unbox = TRUE,
  pretty = TRUE
)

identities_path <- "cell_identities.csv.gz"
identities <- data.frame(
  cell_id = Cells(object),
  active_ident = as.character(Idents(object)),
  check.names = FALSE
)
write_csv_gz(identities, file.path(output_dir, identities_path))

assay_info <- list()
for (assay_name in Assays(object)) {
  assay_info[[assay_name]] <- export_assay(object, assay_name)
}

command_log_path <- NULL
if (length(object@commands) > 0) {
  command_log_path <- "command_log.txt"
  writeLines(
    capture.output(print(object@commands)),
    file.path(output_dir, command_log_path)
  )
}

misc_path <- NULL
if (length(object@misc) > 0) {
  misc_path <- "misc.json"
  wrote_misc <- !inherits(
    try(
      write_json(
        object@misc,
        file.path(output_dir, misc_path),
        auto_unbox = TRUE,
        pretty = TRUE,
        null = "null"
      ),
      silent = TRUE
    ),
    "try-error"
  )
  if (!wrote_misc) {
    misc_path <- "misc_structure.txt"
    writeLines(
      capture.output(str(object@misc, max.level = 5)),
      file.path(output_dir, misc_path)
    )
  }
}

manifest <- list(
  source_file = basename(input_path),
  source_bytes = file.info(input_path)$size,
  object_class = class(object),
  object_version = as.character(object@version),
  project = Project(object),
  cells = length(Cells(object)),
  default_assay = DefaultAssay(object),
  cell_metadata = metadata_path,
  cell_metadata_schema = "cell_metadata_schema.json",
  cell_identities = identities_path,
  assays = assay_info,
  reductions = export_reductions(object),
  graphs = export_graphs(object),
  tools = export_tools(object),
  command_log = command_log_path,
  misc = misc_path,
  r_version = R.version.string,
  seurat_version = as.character(packageVersion("Seurat"))
)
write_json(
  manifest,
  file.path(output_dir, "manifest.json"),
  auto_unbox = TRUE,
  pretty = TRUE,
  null = "null",
  digits = NA
)
'''


README = """# SPIDER-seq extracted data

Each source RDS has its own directory and `manifest.json`. Matrices retain the
Seurat orientation: features by cells. Sparse matrices are compressed Matrix
Market files; dense matrices are NumPy `.npy` files. Feature and cell order is
stored beside every matrix.

```python
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread

root = Path("data/SPIDERseq/extracted/Adult.Ex")
manifest = json.loads((root / "manifest.json").read_text())
layer = manifest["assays"]["RNA"]["layers"]["counts"]

with gzip.open(root / layer["matrix"], "rb") as handle:
    features_by_cells = mmread(handle).tocsr()
cells_by_features = features_by_cells.T.tocsr()

features = pd.read_csv(root / layer["features"], sep="\\t", header=None)[0]
cells = pd.read_csv(root / layer["cells"], sep="\\t", header=None)[0]
metadata = pd.read_csv(root / manifest["cell_metadata"], index_col="cell_id")
```

For a dense layer, replace `mmread(...)` with `np.load(root / layer["matrix"])`;
the same transpose converts it to cells by features.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export SPIDER-seq Seurat RDS objects to Python-friendly files."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Input .rds files (default: every .rds in data/SPIDERseq/raw)",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/SPIDERseq/raw"),
        help="Directory scanned when no input files are given",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/SPIDERseq/extracted"),
        help="Output directory",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing per-object output directory",
    )
    return parser.parse_args()


def discover_inputs(args: argparse.Namespace) -> list[Path]:
    inputs = args.inputs or sorted(args.input_dir.glob("*.rds"))
    if not inputs:
        raise SystemExit(f"No .rds files found in {args.input_dir}")
    resolved = [path.expanduser().resolve() for path in inputs]
    missing = [str(path) for path in resolved if not path.is_file()]
    if missing:
        raise SystemExit(f"Input file not found: {', '.join(missing)}")
    return resolved


def export_one(rscript: str, script_path: Path, source: Path, output: Path) -> dict:
    final_dir = output / source.stem
    temporary_dir = output / f".{source.stem}.tmp-{uuid.uuid4().hex}"
    try:
        subprocess.run(
            [rscript, str(script_path), str(source), str(temporary_dir)],
            check=True,
        )
        temporary_dir.replace(final_dir)
    except subprocess.CalledProcessError as exc:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise SystemExit(
            f"R conversion failed for {source.name} with exit code {exc.returncode}."
        ) from exc
    return json.loads((final_dir / "manifest.json").read_text())


def main() -> None:
    args = parse_args()
    inputs = discover_inputs(args)
    output = args.output.expanduser().resolve()
    rscript = shutil.which("Rscript")
    if not rscript:
        raise SystemExit("Rscript is required and was not found on PATH.")

    output.mkdir(parents=True, exist_ok=True)
    for source in inputs:
        final_dir = output / source.stem
        if final_dir.exists():
            if not args.overwrite:
                raise SystemExit(
                    f"Output already exists: {final_dir}. Use --overwrite to replace it."
                )
            shutil.rmtree(final_dir)

    with tempfile.NamedTemporaryFile("w", suffix=".R", delete=False) as handle:
        handle.write(R_EXPORTER)
        script_path = Path(handle.name)

    manifests = []
    try:
        for source in inputs:
            manifests.append(export_one(rscript, script_path, source, output))
    finally:
        script_path.unlink(missing_ok=True)

    run_manifest = {
        "format_version": 1,
        "objects": {
            source.stem: {
                "directory": source.stem,
                "source_file": source.name,
                "cells": manifest["cells"],
                "assays": list(manifest["assays"]),
            }
            for source, manifest in zip(inputs, manifests, strict=True)
        },
    }
    (output / "manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")
    (output / "README.md").write_text(README)
    print(f"Exported {len(inputs)} SPIDER-seq objects to {output}")


if __name__ == "__main__":
    main()
