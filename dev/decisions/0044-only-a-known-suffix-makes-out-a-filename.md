# 0044 — Only a suffix the converter writes makes `out=` a filename

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 2026-12-27 |
| **Audit** | A38 |

## Context

0035 §5 kept "an `out=` carrying a suffix is still one filename". `Path.suffix` finds one
in any name with a dot, so `out="converted/T_4.2K"` was read as the file `T_4` of type
`.2K`. Every output of the run was sent to that path; with `overwrite=True` each replaced
the one before and the report listed them all as written.

## Decision

`out=` names a file only when it ends in `.tif`, `.tiff`, `.h5`, `.hdf5` or `.he5`, in any
case, and is not an existing folder. Anything else is a folder. One helper,
`converters._names_a_file`, answers it for the per-file, per-folder and tree routes.

## Rejected

- **Refusing a folder name with a dot.** Temperatures and powers are what measurement
  folders get named after.
- **Creating the folder first and testing `is_dir()`.** It makes the answer depend on
  whether a previous run got that far, and a refused run would leave an empty folder.
- **Reporting the collision instead.** The second output would fail where it should have
  been written to its own place.

## Consequences

A filename with a mistyped suffix, `out="all.tfi"`, now makes a folder of that name with
the output inside it.
