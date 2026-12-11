# FEAT + FIX brain input

The initial FEAT + FIX source supports atlas-based Pearson and partial
functional connectivity only. Configure mll.Brain(input_type="feat_fix", ...)
and provide a CSV or TSV manifest with one row per participant and these
required columns:

| Column | Contents |
| --- | --- |
| sample_id | ID matching the participant metadata used by mll.Samples |
| clean_bold_path | Path to FIX-cleaned 4D NIfTI, normally filtered_func_data_clean.nii.gz |
| design_fsf_path | Path to that run's FEAT design.fsf; Mllabiome reads set fmri(tr) from it |

Paths may be absolute or relative to the manifest. The first implementation
requires one cleaned run per participant and rejects duplicate sample IDs.

Also provide a custom labeled atlas NIfTI in Brain.atlas_paths for the
configured parcel count, with both atlas_order_verified=True and
atlas_space_verified=True. The clean BOLD and atlas must already have the
same 3D shape, voxel grid, and affine. The loader checks this and does not
apply FEAT registration transforms. Do not rely on the default Schaefer atlas
unless it has been transformed to the exact FEAT/FIX data space.

Use only the FIX-cleaned filtered_func_data_clean.nii.gz, not the original
filtered_func_data.nii.gz. FEAT temporal filtering and FIX noise-component
regression are already upstream; Mllabiome therefore does not apply its
fMRIPrep confound regression or additional high/low-pass filtering to this
source. It then extracts atlas parcel signals and computes the selected
Pearson and/or regularized partial-correlation features.

The FEAT design file supplies TR. Keep the corresponding .feat directory,
FIX/Melodic outputs, FIX model/version and classification threshold for
quality control and reproducibility, even though Mllabiome's FC calculation
only requires the cleaned BOLD, TR and aligned atlas.
